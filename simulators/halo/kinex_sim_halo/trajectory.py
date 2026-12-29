"""Opt-in 50 Hz full-state recorder for offline cinema replay.

SIMULATION-ONLY OFFLINE RENDERING. Active only when the environment variable
HALO_RECORD_TRAJECTORY names an output `.npz`. It stores privileged simulator
state (every body pose, qpos, qvel) for re-rendering after the episode. No
perception, control or habit loop reads it, and nothing here is exposed
through robot_state or scene_state.
"""
import json
import os
from pathlib import Path

import mujoco
import numpy as np

ENV = "HALO_RECORD_TRAJECTORY"
NOTE = "simulation-only offline cinema replay"


def from_environment(env, task, seed, period):
    path = os.environ.get(ENV)
    return TrajectoryRecorder(path, env, task, seed, period) if path else None


class TrajectoryRecorder:
    def __init__(self, path, env, task, seed, period):
        m = env.m
        self.path, self.env = Path(path).expanduser(), env
        # Kinematics on a private copy: after mj_step the live xpos lag qpos
        # by one substep, and the live data must not be touched.
        self.scratch = mujoco.MjData(m)
        self.meta = dict(body_names=np.array([m.body(i).name for i in range(m.nbody)]),
                         layout_json=np.array(json.dumps(env.layout, default=_plain)),
                         task=np.array(task), seed=np.array(seed), dt=np.array(period), note=np.array(NOTE))
        self.rows = {key: [] for key in ("time_s", "qpos", "qvel", "xpos", "xquat", "phase", "tactile_json")}

    def sample(self, time_s, phase):
        m, d, k = self.env.m, self.env.d, self.scratch
        k.qpos[:], k.mocap_pos[:], k.mocap_quat[:] = d.qpos, d.mocap_pos, d.mocap_quat
        mujoco.mj_kinematics(m, k)
        tactile = getattr(self.env, "tactile", None)
        rows = self.rows
        rows["time_s"].append(time_s)
        rows["qpos"].append(d.qpos.copy())
        rows["qvel"].append(d.qvel.copy())
        rows["xpos"].append(k.xpos.copy())
        rows["xquat"].append(k.xquat.copy())  # MuJoCo w, x, y, z
        rows["phase"].append(str(phase))
        rows["tactile_json"].append(json.dumps(tactile.snapshot(), default=_plain) if tactile is not None else "")

    def flush(self):
        """Write every tick so far; safe to call repeatedly."""
        if not self.rows["time_s"]:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {key: np.asarray(value) for key, value in self.rows.items()}
        partial = self.path.with_name(self.path.name + ".partial.npz")
        np.savez_compressed(partial, **self.meta, **arrays)
        os.replace(partial, self.path)


def _plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)
