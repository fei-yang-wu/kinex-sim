"""Dexmate Vega 1U + two Wuji Hand 2.1 (54 DoF) on NVIDIA Newton (MuJoCo-Warp), rendered with ovrtx RTPT.

``VegaWujiWorker`` is the world node's backend: a worker proxy that runs
``VegaWujiSim`` in ImitationLab's Isaac Lab 3.0 interpreter (Newton 1.8,
MuJoCo-Warp, ovrtx 0.6). This module imports no simulator package at load
time: the ROS side imports it for the worker class alone.

Devices

  vega          54 joints (bank order: L arm, left Wuji, R arm, right Wuji;
                joint_state), execute_skill (JSON action: the task program or a
                primitive of VegaWujiDesktopExecutor), robot_state (joints,
                tactile float32[2, 16] normal force in N per hand link against
                any surface, optical camera poses from forward kinematics, phase),
                stop (/vega/stop: preempts the program at its current tick and
                holds the measured joints)
  camera_head   640x360 RGB-D (ZED left camera), ovrtx RTPT, AgX display
  camera_chest  424x240 RGB-D on the torso
  world         now, wait, stop, reset, judge, scene_eval_metrics

Hardware readiness: robot_state and every executor input are signals the real
robot has (encoders, per-link normal force, RGB-D with calibration). The judge
(world/judge, world/scene_eval_metrics) reads simulator object poses, joint
positions of the desk objects and contact identities: SIMULATION-ONLY, an
offline evaluator no program reads. The V6 PPO checkpoint is isolated in
``expert.py`` behind SIM_ONLY_PRIVILEGED_EXPERT and is not part of this contract.
"""
import hashlib
import json
import os

import numpy as np

from kinex_sim.core import Action, ActionLayout, CommandGroup
from kinex_sim.core.devices import SpectatorView, device_inventory
from kinex_sim.core.worker import WorkerBackend

PRIMITIVES = ("look", "home", "reach_pose", "pre_grasp", "tactile_close", "press_until_click", "hold")


def imitationlab_environment():
    """ImitationLab's interpreter and a clean environment (no Pixi, ament, colcon or ROS variables)."""
    from kinex_sim.provisioning.environment import INHERITED
    from .assets import IMITATIONLAB_PYTHON
    env = {key: value for key, value in os.environ.items()
           if key not in INHERITED and not key.startswith(("PIXI_", "AMENT_", "COLCON_", "CONDA_", "ROS_"))
           and key not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
    for key in ("ROS_HOME", "ROS_LOG_DIR"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PATH"] = os.pathsep.join(part for part in os.environ.get("PATH", "").split(os.pathsep)
                                  if "/.pixi/envs/" not in part)
    env.setdefault("OVRTX_SKIP_USD_CHECK", "1")
    return str(IMITATIONLAB_PYTHON), env


class VegaWujiWorker(WorkerBackend):
    simulator = "vega_wuji"
    target = "kinex_sim_vega_wuji.backend:VegaWujiSim"
    close_timeout_s = 60.

    def __init__(self, *, python=None, env=None, **options):
        if python is None and not os.environ.get("KINEX_SIM_NATIVE_ENVIRONMENT"):
            python, env = imitationlab_environment()
        super().__init__(python=python, env=env, **options)

    def measures(self):
        """The offline judge's verdict (VegaWujiSim.measures; simulation-only)."""
        return self._call("measures")


def _wxyz(q_xyzw):
    x, y, z, w = q_xyzw
    return np.array([w, x, y, z])


def _quat_of(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q            # wxyz


def pose(position, wxyz):
    return {"position_m": [float(v) for v in position],
            "orientation_xyzw": [float(v) for v in np.asarray(wxyz)[[1, 2, 3, 0]]]}


class VegaWujiSim:
    default_task = "vega_wuji/press-button"
    period = 0.02
    spectators = ()
    cameras = ("camera_head", "camera_chest")
    camera_rate_hz = float(os.environ.get("VEGA_WUJI_CAMERA_HZ", 5.))
    actions = (Action("vega", "execute_skill", "custom_interfaces/action/Json"),)
    services = (("vega", "robot_state"), ("world", "judge"), ("world", "scene_eval_metrics"))
    resettable = True

    def __init__(self, *, max_steps=None, early_stop=False, render_enabled=None):
        self.max_steps, self.early_stop = max_steps, early_stop
        self.render_enabled = (os.environ.get("VEGA_WUJI_RENDER", "1") != "0") if render_enabled is None \
            else render_enabled
        self.program = self.renderer = self.episode = None
        self.ik = self.field = None
        self._stage_clip = None
        self._calibration = {}
        self._frames = {}
        self.generation, self.stopped = 0, False
        self.phase = "idle"

    # ------------------------------------------------------------- episode
    def load(self, task, seed):
        return self.reset(task, seed)

    def reset(self, task, seed, randomize=True):
        from greenlet import greenlet  # noqa: F401  (checked here: the program runner needs it)
        from kinex_sim.catalog import resolve
        from . import assets, executor, ik, judge, layout, physics, safety, worlds
        entry = resolve("vega_wuji", task=task)[2]
        native = entry["native_task"]
        self._release_program()
        seed = int(seed)
        clip_guess = worlds.generate(native, seed)["clip"]
        if self.ik is None:
            self.ik, self.field = ik.ArmIK(), safety.ArmField()
        if self.episode is None or self.episode.clip != clip_guess:
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
            self.episode = None
            self.episode = physics.Episode(clip_guess)
        ep = self.episode
        hand_path = self._hand_path(clip_guess)
        world = worlds.generate(native, seed, hand_path=hand_path, static_boxes=worlds.static_boxes(clip_guess))
        self.world, self.task, self.seed, self.skill = world, native, seed, native
        if self.render_enabled and self._stage_clip != world["clip"]:
            self.renderer = self._renderer(world["clip"])
            self._stage_clip = world["clip"]
        self.home = executor.home()
        if world["clip"] not in self._calibration:
            self._calibration[world["clip"]] = self._calibrate(world)
        ep.reset(self.home, *self._placements(world))
        for _ in range(25):            # objects settle on the desk before world time starts
            ep.step(self.home)
        ep.steps = 0
        self.hold_target = self.home.copy()
        self.judge = judge.Judge(ep, world)
        self.layout = ActionLayout(layout.NAMES, (CommandGroup("vega", tuple(range(54)), tuple(ep.lower),
                                                                tuple(ep.upper), targets=False),))
        self.devices = device_inventory(self.layout, {n: n for n in self.cameras}, depth=self.cameras)
        self.description = {"instruction": world["instruction"]}
        self.initialization = {"split": world["split"], "seed": seed, "skill": native, "clip": world["clip"],
                               "skills": [native, *PRIMITIVES]}
        self.goals, self.stop, self.goal = {}, None, None
        self.steps, self.reward = 0, 0.
        self.done = self.success = self.completed = False
        self.metrics, self.history = {}, []
        self.generation, self.stopped = 0, False
        self.phase = "idle"
        self._randomize = randomize
        self._rng = np.random.default_rng(seed)
        self._frames = {}

    def _hand_path(self, clip):
        from . import assets, layout
        pts = []
        for row in assets.clip_reference(clip)["targets"][::10]:
            b = self.ik.fk(row)
            for side in layout.SIDES:
                pts.append(b[self.ik.body["l_midpalm_cover" if side == "left" else "r_midpalm_cover"]][:2])
        return np.array(pts)

    def _placements(self, world):
        """(placements, articulation) of a layout for Episode.reset: the task object's offset, the
        distractors, the articulated object's demonstrated opening."""
        from . import assets, layout, physics, worlds
        ep = self.episode
        scene = assets.scenes()["clips"][world["clip"]]
        body, art = worlds.task_object(world["clip"])
        moved = f"{art}/base" if art else body
        b = ep.slot_body[moved]
        c = ep.free_coord[b]
        p0, q0 = ep.initial_q[c:c + 3], ep.initial_q[c + 3:c + 7]
        placements = {b: (np.asarray(p0) + world["offset"], q0)}
        used = set()
        for k, d in enumerate(world["distractors"]):
            item = ep.pool[k]
            used.add(k)
            placements[item["body"]] = ([d["xy"][0], d["xy"][1], layout.TABLE_TOP_Z + item["half"][2] + 0.002],
                                        physics.quat_xyzw_yaw(d["yaw"]))
        for k, item in enumerate(ep.pool):
            if k not in used:
                placements[item["body"]] = (item["park"], [0., 0., 0., 1.])
        del scene
        return placements, world["articulation"]

    def _calibrate(self, world):
        """The task object's cluster in the nominal layout (no offset, no distractors), robot at home."""
        from . import assets, perception, worlds
        nominal = dict(world, offset=[0., 0., 0.], distractors=[])
        ep = self.episode
        ep.reset(self.home, *self._placements(nominal))
        for _ in range(25):
            ep.step(self.home)
        ref = assets.clip_reference(world["clip"])["object"][0, :2]
        if self.renderer is None:
            return {"xy": ref.tolist(), "source": "demonstration (rendering off)"}
        self.renderer.tabletop = 0
        depth = self.depth_frame("camera_head", fresh=True)
        found = perception.clusters(depth, "camera_head", self.optical("camera_head"), self.robot_points())
        c = perception.nearest(found, ref)
        if c is None or np.linalg.norm(c["xy"] - ref) > 0.12:
            return {"xy": ref.tolist(), "source": "demonstration (no cluster)"}
        del worlds
        return {"xy": c["xy"].tolist(), "source": "head camera, nominal layout"}

    def _renderer(self, clip):
        from pathlib import Path
        from . import assets, render
        here = Path(__file__).resolve().parent
        digest = hashlib.sha256(clip.encode())
        for name in ("render.py", "physics.py"):
            digest.update((here / name).read_bytes())
        base = Path(os.environ.get("VEGA_WUJI_STAGES", assets.runtime() / "stages"))
        folder = base / f"{clip}-{digest.hexdigest()[:12]}"
        if not (folder / "bindings.json").exists():
            render.build_stage(clip, folder, self.episode)
        r = render.Renderer(folder)
        return r

    @property
    def time_s(self):
        return self.steps * self.period

    def state(self):
        q, v = self.episode.joints()
        return q.astype(float), v.astype(float)

    # ------------------------------------------------------------- sensing helpers (robot's own signals)
    def optical(self, camera):
        from . import render
        if camera == "camera_head":
            return render.head_optical(render.pose_matrix(*self.episode.link_pose("zed_left_camera")))
        return render.chest_optical(render.pose_matrix(*self.episode.link_pose("torso_flip_link")))

    def robot_points(self):
        """Points on the robot's arms and hands from forward kinematics (perception's self-filter)."""
        from . import layout, render
        q, _ = self.episode.joints()
        base = render.pose_matrix(np.array(layout.BASE_POS), np.array(layout.BASE_XYZW))
        pts = []
        for side in layout.SIDES:
            frames = self.field.link_frames(side, q[list(layout.ARM_IDX[side])])
            for k in np.unique(self.field.frames[side]):
                sel = self.field.frames[side] == k
                M = base @ frames[k]
                pts.append(self.field.centers[side][sel] @ M[:3, :3].T + M[:3, 3])
        bq = self.episode.body_q()
        pts.append(bq[[i for n, i in self.episode.body.items() if n[:2] in ("l_", "r_")], :3])
        return np.concatenate(pts)

    def depth_frame(self, camera, fresh=False):
        out = self._render(camera, 1, fresh)
        return out[1]

    def _render(self, camera, steps=1, fresh=False):
        from . import render
        key = (camera, self.steps if not fresh else -1, steps)
        if fresh or key not in self._frames:
            if self.renderer is None:
                w, h = render.RESOLUTION[camera]
                return np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.float32)
            self.renderer.tabletop = self.world["tabletop"] if hasattr(self, "world") and not fresh else 0
            self.renderer.pose(self.episode, {c: self.optical(c) for c in self.cameras})
            out = self.renderer.render(camera, steps)
            depth = np.where(np.isfinite(out["depth"]), out["depth"], 0.).astype(np.float32)
            frame = (render.agx_display(out["HdrColor"]), depth)
            if fresh:
                return frame
            self._frames = {k: v for k, v in self._frames.items() if k[1] == self.steps}
            self._frames[key] = frame
        return self._frames[key]

    # ------------------------------------------------------------- services
    def call(self, operation, request):
        if request != {}:
            raise ValueError("expected an empty object")
        if operation == "world/judge":
            return self.measures()
        if operation == "world/scene_eval_metrics":
            return {**_plain(self.judge.measures()), "task": self.task, "seed": self.seed,
                    "split": self.world["split"], "time_s": self.time_s, "world": _plain(self.world),
                    "world_digest": hashlib.sha256(json.dumps(_plain(self.world), sort_keys=True)
                                                   .encode()).hexdigest()[:16]}
        if operation != "vega/robot_state":
            raise ValueError(f"unknown service: {operation}")
        from . import layout
        q, v = self.state()
        cams = {}
        for name in self.cameras:
            T = self.optical(name)
            cams[name] = pose(T[:3, 3], _quat_of(T[:3, :3]))
        return {"time_s": self.time_s, "joints": list(layout.NAMES), "position_rad": q.tolist(),
                "velocity_rad_s": v.tolist(), "targets_rad": np.asarray(self.episode.targets).tolist(),
                "tactile": {"channels": list(layout.HAND_LINKS), "shape": [2, 16], "unit": "N",
                            "quantity": "normal force per hand link, any surface",
                            "normal_N": self.episode.tactile().tolist()},
                "cameras": cams, "phase": self.phase, "generation": self.generation, "stopped": self.stopped}

    # ------------------------------------------------------------- programs
    def command(self, q54):
        """Called by the executor inside the program greenlet: one tick's targets; returns after the step."""
        from greenlet import getcurrent
        self._command = np.asarray(q54, float)
        getcurrent().parent.switch()

    def start(self, operation, goal):
        from greenlet import greenlet
        from . import executor
        if self.program is not None:
            self.end(operation, "replaced")
        self.goal = self.goals[operation] = {"status": None, "feedback": None, "result": None,
                                             "commands": {"vega": self.state()[0]}}
        if self.done:
            self.goal.update(status="aborted", result={"message": "requires a live episode"})
            return
        if not isinstance(goal, dict) or goal.get("skill") not in (self.skill, *PRIMITIVES):
            self.goal.update(status="aborted",
                             result={"message": f"expected skill {self.skill} or one of {list(PRIMITIVES)}"})
            return
        self.stopped = False
        sense = executor.Sense(self)
        ex = executor.VegaWujiDesktopExecutor(self, sense)
        ex.command = np.asarray(self.hold_target, float).copy()
        self._executor = ex
        skill = goal["skill"]
        if skill == self.skill:
            calibration = self._calibration[self.world["clip"]]
            body = lambda: ex.run(self.world, calibration)  # noqa: E731
            self._finish = goal.get("finish", True)
        else:
            body = lambda: self._primitive(ex, goal)  # noqa: E731
            self._finish = bool(goal.get("finish", False))
        self._command = ex.command.copy()

        def guarded():
            try:
                return body()
            except Exception as error:          # a failed program ends its goal, not the episode
                import traceback
                return {"success": False, "error": f"{type(error).__name__}: {error}",
                        "trace": traceback.format_exc()[-1500:]}
        self.program = greenlet(guarded)

    def _primitive(self, ex, goal):
        from . import executor, layout
        skill = goal["skill"]
        if skill == "look":
            shift, cluster, found = ex.locate(self._calibration[self.world["clip"]]["xy"])
            return {"success": True, "clusters": [{"xy": c["xy"].tolist(), "top_z": c["top_z"],
                                                   "extent": c["extent"]} for c in found],
                    "task_object_offset_m": None if shift is None else shift.tolist()}
        if skill == "home":
            r = ex.reach_pose({s: executor.home() for s in layout.SIDES}, seconds=float(goal.get("seconds", 2.)),
                              hands={s: executor.home()[list(layout.HAND_IDX[s])] for s in layout.SIDES})
            return {"success": bool(r["ok"]), **_plain(r)}
        if skill == "reach_pose":
            side = goal["side"]
            r = ex.reach_pose({side: (np.asarray(goal["xyz"], float), np.asarray(goal["xyzw"], float))},
                              seconds=float(goal.get("seconds", 1.5)))
            return {"success": bool(r["ok"]), **_plain(r)}
        if skill == "pre_grasp":
            ex.pre_grasp({goal["side"]: np.asarray(goal["shape"], float)}, float(goal.get("seconds", .5)))
            return {"success": True}
        if skill == "tactile_close":
            extra, done = ex.tactile_close(tuple(goal.get("sides", ("right",))))
            return {"success": all(done.values()), "extra_rad": extra, "contact": done}
        if skill == "press_until_click":
            r = ex.press_until_click(goal["side"], np.asarray(goal.get("direction", [0, 0, -1]), float),
                                     click_N=float(goal.get("click_N", 2.5)),
                                     max_travel=float(goal.get("max_travel", 0.04)))
            return {"success": r["clicked"], **_plain(r)}
        if skill == "hold":
            ex.hold(float(goal.get("seconds", 1.)))
            return {"success": True}
        raise ValueError(skill)

    def end(self, operation, reason):
        """/vega/stop: end the program at its current tick and hold the measured joints."""
        if self.program is None:
            return
        self._release_program()
        q, _ = self.episode.joints()
        self.hold_target = q.astype(float).copy()
        self._command = self.hold_target.copy()
        self.generation += 1
        self.stopped = True
        self.phase = "stopped hold"
        self.goal.update(status="aborted", result={"message": reason, "generation": self.generation})

    def _resolve(self, outcome):
        outcome = outcome or {"success": False}
        self.history.append({k: v for k, v in outcome.items() if k != "log"})
        self.program = None
        self.hold_target = self._command.copy()
        self.phase = "idle"
        self.metrics = {"attempts": _plain(self.history), "log": _plain(self._executor.log[-40:])}
        self.goal.update(status="succeeded" if outcome.get("success") else "aborted",
                         result={**_plain(outcome), "judge": self.measures()})
        if self._finish:
            self._finish_episode()

    def _finish_episode(self):
        measures = self.measures()
        self.success = bool(measures["passed"])
        self.completed = self.success
        self.reward = float(self.success)
        self.done = True
        self.stop = ("success", None) if self.success else ("failure", "judge")

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is done")
        outcome = None
        command = self.hold_target
        if self.program is not None:
            outcome = self.program.switch()
            command = self._command
            if self.goal is not None:
                self.goal.update(feedback={"phase": self.phase, "step": self.steps + 1},
                                 commands={"vega": np.asarray(command, float)})
        self.episode.step(command)
        self.steps += 1
        self.judge.sample()
        if self.program is not None and self.program.dead:
            self._resolve(outcome)
        if self.max_steps and self.steps >= self.max_steps:
            self.done = True

    def measures(self):
        return {**self.judge.measures(), "metrics": _plain(self.metrics), "split": self.world["split"],
                "seed": self.seed, "task": self.task}

    # ------------------------------------------------------------- cameras
    def intrinsics(self, camera):
        from . import render
        return render.intrinsics(camera)

    def camera_pose(self, camera):
        """Optical frame (x right, y down, z forward) of an onboard camera from forward kinematics."""
        T = self.optical(camera)
        return T[:3, 3].copy(), _quat_of(T[:3, :3])

    def sensor_frame(self, camera, steps=1):
        return self._render(camera, steps)

    def render(self, camera):
        return self._render(camera)[0]

    def render_depth(self, camera):
        depth = self._render(camera)[1].copy()
        if self._randomize:
            depth *= self._rng.normal(1., .002, depth.shape).astype(np.float32)
        return depth

    # ------------------------------------------------------------- spectators (simulation-only views)
    def configure_spectators(self, width=1280, height=720, views=None):
        from . import render
        names = ("spectator_main", "overview")
        self.spectators = tuple(SpectatorView(n, n, *render.RESOLUTION[n]) for n in names
                                if views is None or n in views)

    def render_spectators(self):
        from . import render
        if self.renderer is None or not self.spectators:
            return {}
        self.renderer.set_camera("spectator_main", render.look_at([-0.55, 0.55, 1.45], [0.35, -0.2, 0.8]))
        self.renderer.set_camera("overview", render.look_at([-0.9, 1.0, 1.6], [0.45, -0.15, 0.8]))
        self.renderer.tabletop = self.world["tabletop"]
        self.renderer.pose(self.episode, {c: self.optical(c) for c in self.cameras})
        return {v.name: render.agx_display(self.renderer.render(v.name, 1)["HdrColor"]) for v in self.spectators}

    def spectator_intrinsics(self, name):
        from . import render
        _, _, fx, fy, cx, cy = render.intrinsics(name)
        return fx, fy, cx, cy

    # ------------------------------------------------------------- teardown
    def _release_program(self):
        if self.program is not None and not self.program.dead:
            self.program.throw()
        self.program = None

    def close(self):
        self._release_program()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _plain(value):
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
