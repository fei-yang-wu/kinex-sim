"""vega_wuji native backend in ImitationLab's Isaac Lab 3.0 interpreter (Newton MuJoCo-Warp, ovrtx RTPT).

Run: simulators/vega_wuji/native.sh -m pytest -q -p no:cacheprovider simulators/vega_wuji/tests/native

One simulator serves the whole module (one Newton model and one ovrtx renderer on the GPU at a time).
"""
import hashlib
import json
import re
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
import yaml

from kinex_sim_vega_wuji import assets, executor, expert, layout, physics, render, worlds
from kinex_sim_vega_wuji.backend import VegaWujiSim

HERE = Path(__file__).resolve().parents[2]
RIG = HERE.parents[1] / "catalog" / "robots" / "vega_wuji" / "vega" / "devices"
TASK_IDS = ("press-button", "shake-container", "cap-uncap", "push-drawer", "close-laptop", "place-inside",
            "bimanual-rearrange")
FORBIDDEN = ("shear", "tangential", "friction", "ft_", "object", "collider", "geom", "label", "scene_state", "slot")


def _keys(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield f"{path}/{k}"
            yield from _keys(v, f"{path}/{k}")
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v, path)


def _run(sim, goal, limit=800):
    """Run one execute_skill goal to its end; returns (goal record, per-tick tactile, sim-only contacts)."""
    sim.start("vega/execute_skill", goal)
    tactile, contacts = [], []
    robot = set(range(sim.episode.robot_bodies))
    while sim.program is not None and limit:
        sim.step(None)
        limit -= 1
        tactile.append(sim.episode.tactile().copy())
        contacts.append([(a, b, f) for a, b, f in sim.episode.evaluation_contacts() if (a in robot) != (b in robot)])
    return sim.goal, np.array(tactile), contacts


@pytest.fixture(scope="module")
def sim():
    s = VegaWujiSim()
    yield s
    s.close()


def test_seven_tasks_registered_with_dev_and_unseen_seed_splits():
    catalog = tomllib.loads((HERE / "tasks.toml").read_text())["tasks"]
    assert [t["id"] for t in catalog] == [f"vega_wuji/{t}" for t in TASK_IDS]
    assert tuple(worlds.TASKS) == tuple(t.replace("-", "_") for t in TASK_IDS)
    for task in worlds.TASKS:
        for seed, split in ((0, "dev"), (99, "dev"), (1000, "unseen_eval"), (1099, "unseen_eval")):
            world = worlds.generate(task, seed)
            assert world["split"] == split and world["instruction"] and world["clip"] in worlds.TASKS[task]["clips"]
            tops = render.DEV_TABLETOPS if split == "dev" else render.UNSEEN_TABLETOPS
            assert world["tabletop"] in tops


def test_54_dof_name_map_matches_bank_newton_urdf_and_profile(sim):
    sim.reset("vega_wuji/press-button", 0)
    ep = sim.episode
    assert len(layout.NAMES) == 54 and len(set(layout.NAMES)) == 54
    assert list(layout.NAMES) == list(assets.joint_names())               # the reference bank's column order
    labels = [str(label).rsplit("/", 1)[-1] for label in getattr(ep.model, "joint_label", None) or ep.model.joint_key]
    q_start = ep.model.joint_q_start.numpy()
    for i, name in enumerate(layout.NAMES):                               # each name drives its own coordinate
        assert q_start[labels.index(name)] == ep.coord[i], name
    assert [layout.NAMES[i] for i in layout.ARM_IDX["left"]] == [f"L_arm_j{k}" for k in range(1, 8)]
    assert [layout.NAMES[i] for i in layout.ARM_IDX["right"]] == [f"R_arm_j{k}" for k in range(1, 8)]
    assert all(layout.NAMES[i].startswith("l_") for i in layout.HAND_IDX["left"])
    assert all(layout.NAMES[i].startswith("r_") for i in layout.HAND_IDX["right"])
    urdf = (RIG / "vega" / "vega.urdf").read_text()
    revolute = re.findall(r'<joint name="([^"]+)" type="revolute"', urdf)
    assert sorted(revolute) == sorted(layout.NAMES)
    profile = yaml.safe_load((RIG / "vega" / "profile.yaml").read_text())
    assert list(profile["home"]) == list(layout.NAMES)
    assert np.allclose([profile["home"][n] for n in layout.NAMES], executor.home(), atol=1e-9)


def test_gravcomp_holds_both_arms_without_sag(sim):
    """Gravity compensation on every robot body: arms held at home for 3 s drift < 2 mrad."""
    sim.reset("vega_wuji/press-button", 0)
    q0, _ = sim.episode.joints()
    for _ in range(150):
        sim.step(None)
    q1, _ = sim.episode.joints()
    arm = [i for s in layout.SIDES for i in layout.ARM_IDX[s]]
    drift = float(np.abs(q1[arm] - q0[arm]).max())
    print(f"\narm drift over 3 s hold: {drift * 1e3:.3f} mrad")
    assert drift < 2e-3
    gravcomp = sim.episode.model.mujoco.gravcomp.numpy() if hasattr(sim.episode.model, "mujoco") else None
    if gravcomp is not None:
        assert np.allclose(gravcomp[:sim.episode.robot_bodies], 1.)


def test_tactile_is_32_channels_of_normal_force_against_table_and_objects_alike(sim):
    """The [2, 16] packet reacts to the bare table (a static collider) and to the task object, with no
    collider, object or label filter and no shear; robot_state carries no privileged keys."""
    assert not hasattr(physics, "SLOT_RE")
    assert len(layout.HAND_LINKS) == 32
    sim.reset("vega_wuji/press-button", 0)
    state = sim.call("vega/robot_state", {})
    keys = [k.lower() for k in _keys(state)]
    assert not [k for k in keys if any(w in k.rsplit("/", 1)[-1] for w in FORBIDDEN)], keys
    assert state["tactile"]["shape"] == [2, 16] and np.array(state["tactile"]["normal_N"]).shape == (2, 16)
    # (a) bare table: the right fingertips pressed down onto a free spot of the table top.
    ref = assets.clip_reference(sim.world["clip"])
    p, quat = sim.ik.palm(ref["targets"][len(ref["targets"]) // 2], "right")
    spot = [p[0], p[1] + TABLE_DY, layout.TABLE_TOP_Z + 0.08]
    goal, _, _ = _run(sim, {"skill": "reach_pose", "side": "right", "xyz": spot, "xyzw": quat.tolist()})
    assert goal["status"] == "succeeded", goal["result"]
    goal, tactile, contacts = _run(sim, {"skill": "press_until_click", "side": "right", "direction": [0, 0, -1],
                                         "max_travel": 0.12})
    table_N = max((f for tick in contacts for a, b, f in tick if -1 in (a, b)), default=0.)
    print(f"\ntable press: tactile peak {tactile[:, 1].sum(1).max():.2f} N, sim-only table contact {table_N:.2f} N")
    assert table_N > 0.5 and tactile[:, 1].sum(1).max() > 1.0 and (tactile >= 0).all()
    # (b) the task object: the press-button program presses the button with the fingertips.
    sim.reset("vega_wuji/press-button", 0)
    body = sim.judge.body
    goal, tactile, contacts = _run(sim, {"skill": sim.skill}, limit=3000)
    object_N = max((f for tick in contacts for a, b, f in tick if body in (a, b)), default=0.)
    print(f"object press: tactile peak {tactile.sum(2).max():.2f} N, sim-only object contact {object_N:.2f} N")
    assert object_N > 1.0 and tactile.sum(2).max() > 1.0


TABLE_DY = 0.12


def test_rgbd_is_registered_within_1_cm(sim):
    """Depth shares the colour image's render product; back-projected table pixels lie on the table top
    (p95 < 1 cm) for both onboard cameras, and the intrinsics match the device profiles."""
    sim.reset("vega_wuji/press-button", 0)
    for camera in ("camera_head", "camera_chest"):
        rgb, depth = sim.sensor_frame(camera)
        w, h, fx, fy, cx, cy = sim.intrinsics(camera)
        assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8 and depth.shape == (h, w) and depth.dtype == np.float32
        profile = yaml.safe_load((RIG / camera / "profile.yaml").read_text())
        assert profile["color"]["projection"]["fx"] == pytest.approx(fx)
        assert (profile["color"]["width"], profile["color"]["height"]) == (w, h)
        T = sim.optical(camera)
        pts = render.backproject(depth, camera, T)
        (x0, x1), (y0, y1) = render.TABLE_XY
        table = ((pts[..., 0] > x0 + .03) & (pts[..., 0] < x1 - .03) & (pts[..., 1] > y0 + .03) &
                 (pts[..., 1] < y1 - .03) & (np.abs(pts[..., 2] - layout.TABLE_TOP_Z) < 0.03))
        dz = np.abs(pts[..., 2][table] - np.median(pts[..., 2][table]))
        top = float(np.median(pts[..., 2][table]))
        print(f"\n{camera}: {table.sum()} table pixels, median z {top:.4f}, p95 |dz| {np.percentile(dz, 95) * 1e3:.1f} mm")
        assert table.sum() > 0.02 * w * h
        assert abs(top - layout.TABLE_TOP_Z) < 0.01 and np.percentile(dz, 95) < 0.01
        # Round trip: projecting the back-projected points lands on their own pixels.
        v, u = np.nonzero(table)
        uv, _ = render.project(pts[v, u], camera, T)
        assert np.abs(uv - np.stack([u, v], 1)).max() < 0.5


def test_stop_preempts_the_program_within_one_step_and_holds(sim):
    sim.reset("vega_wuji/shake-container", 0)
    sim.start("vega/execute_skill", {"skill": sim.skill})
    while sim.phase in ("idle", "look", "plan", "pre_grasp"):
        sim.step(None)
    for _ in range(20):
        sim.step(None)
    moving = sim.call("vega/robot_state", {})
    assert moving["generation"] == 0 and not moving["stopped"] and sim.program is not None
    t0 = time.perf_counter()
    sim.end("vega/execute_skill", "stopped")
    cancel_s = time.perf_counter() - t0
    steps = sim.steps
    sim.step(None)
    after = sim.call("vega/robot_state", {})
    assert sim.program is None and sim.goal["status"] == "aborted" and sim.steps == steps + 1
    assert after["generation"] == 1 and after["stopped"] and after["phase"] == "stopped hold"
    assert cancel_s < physics.PERIOD, cancel_s
    q0 = np.array(after["position_rad"])
    for _ in range(100):
        sim.step(None)
    q1, _ = sim.episode.joints()
    arm = [i for s in layout.SIDES for i in layout.ARM_IDX[s]]
    print(f"\nstop: cancel {cancel_s * 1e3:.2f} ms, arm drift over 2 s hold {np.abs(q1[arm] - q0[arm]).max() * 1e3:.2f} mrad")
    assert np.abs(q1[arm] - q0[arm]).max() < 5e-3


def test_seed_1000_repeats_and_differs_from_seed_1001(sim):
    """The unseen_eval world of seed 1000 (rng = default_rng(seed)) repeats exactly; resets reproduce the
    initial state and a short program rollout."""
    for task in worlds.TASKS:
        a, b, c = (json.dumps(worlds.generate(task, s), sort_keys=True, default=str) for s in (1000, 1000, 1001))
        assert a == b and a != c, task
    runs = []
    for _ in range(2):
        sim.reset("vega_wuji/place-inside", 1000)
        metrics = sim.call("world/scene_eval_metrics", {})
        assert metrics["split"] == "unseen_eval" and metrics["seed"] == 1000
        start = sim.episode.body_q().copy()
        sim.start("vega/execute_skill", {"skill": sim.skill})
        for _ in range(150):
            sim.step(None)
        runs.append((metrics["world_digest"], start, sim.episode.joints()[0].copy(), sim.episode.body_q().copy()))
    (d0, s0, q0, b0), (d1, s1, q1, b1) = runs
    assert d0 == d1
    print(f"\nseed 1000 repeat: initial |dq| {np.abs(s0 - s1).max():.2e}, after 3 s joints {np.abs(q0 - q1).max():.2e} "
          f"rad, bodies {np.abs(b0[:, :3] - b1[:, :3]).max():.2e} m")
    assert np.abs(s0 - s1).max() < 1e-4      # GPU contact sums are not bit-exact: within 0.1 mm after settling
    assert np.abs(q0 - q1).max() < 1e-3 and np.abs(b0[:, :3] - b1[:, :3]).max() < 1e-3
    sim.reset("vega_wuji/place-inside", 1001)
    assert sim.call("world/scene_eval_metrics", {})["world_digest"] != d0


@pytest.mark.parametrize("task", TASK_IDS)
def test_each_task_loads_and_steps(sim, task):
    t0 = time.perf_counter()
    sim.reset(f"vega_wuji/{task}", 0)
    reset_s = time.perf_counter() - t0
    start = sim.judge.start.copy()
    for _ in range(25):
        sim.step(None)
    m = sim.measures()
    print(f"\n{task}: clip {sim.world['clip']}, reset {reset_s:.1f} s, object drift {m['displacement_m'] * 1e3:.1f} mm")
    assert sim.steps == 25 and not m["fell"] and m["displacement_m"] < 0.01
    assert np.isfinite(sim.episode.joints()[0]).all() and sim.episode.tactile().shape == (2, 16)
    assert sim.initialization["skill"] == task.replace("-", "_")
    del start


def test_privileged_expert_is_gated_and_unused_by_the_executor(monkeypatch):
    monkeypatch.delenv(expert.GATE, raising=False)
    with pytest.raises(expert.PrivilegedExpertDisabled):
        expert.describe()
    for name in ("executor.py", "perception.py", "safety.py", "ik.py", "backend.py"):
        text = (HERE / "kinex_sim_vega_wuji" / name).read_text()
        assert not re.search(r"^\s*(from|import)\b.*\bexpert\b|\bexpert\.\w+\(", text, re.M), name
    digest = hashlib.sha256(assets.expert_checkpoint().name.encode()).hexdigest()
    assert digest and assets.expert_checkpoint().name == "v6_step_23592960.pt"
