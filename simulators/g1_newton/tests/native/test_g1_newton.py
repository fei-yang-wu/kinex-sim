"""g1_newton native backend in ImitationLab's Isaac Lab 3.0 interpreter (Newton, MuJoCo-Warp, ovrtx).

Run: pixi run -e halo g1-newton-smoke  (or the interpreter below with PYTHONPATH set to
kinex-sim/src, simulators/g1_newton and .runtime/g1_newton).
"""
import json
import os
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from kinex_sim_g1_newton import manipulation as M
from kinex_sim_g1_newton import motion, physics, procedural
from kinex_sim_g1_newton.backend import G1NewtonSim

FORBIDDEN = ("shear", "tangential", "friction", "ft_", "scene_state", "object_pose")
FINGERS = ("index", "middle", "ring", "pinky")
TASK_IDS = ("pick-place-local", "locomanip-room-transfer", "locomanip-multi-table", "locomanip-clutter-pick",
            "locomanip-bimanual-box", "locomanip-bimanual-inspire", "locomanip-shelf-height",
            "visnav-obstacle-slalom", "visnav-search-and-fetch", "visnav-doorway-fetch", "async-moving-target",
            "async-dynamic-obstacle", "push-button-then-fetch", "drawer-open-pick")


def _keys(value, path=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield f"{path}/{k}"
            yield from _keys(v, f"{path}/{k}")
    elif isinstance(value, list):
        for v in value:
            yield from _keys(v, path)


def test_all_14_tasks_are_registered_and_generate():
    from kinex_sim.catalog import resolve
    catalog = tomllib.loads((Path(__file__).parents[2] / "tasks.toml").read_text())["tasks"]
    assert [t["id"] for t in catalog] == [f"g1_newton/{t}" for t in TASK_IDS]
    assert procedural.TASKS == tuple(t.replace("-", "_") for t in TASK_IDS)
    for task in TASK_IDS:
        entry = resolve("g1_newton", task=f"g1_newton/{task}")[2]
        assert entry["native_task"] == task.replace("-", "_")
        for seed, split in ((0, "dev"), (99, "dev"), (1000, "eval"), (1099, "eval")):
            world = procedural.generate(entry["native_task"], seed)
            assert world["split"] == split and world["instruction"] and world["goal"]


def test_seed_1000_layouts_repeat_and_seed_1001_differs():
    for task in procedural.TASKS:
        a, b = procedural.generate(task, 1000), procedural.generate(task, 1000)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True), task
        c = procedural.generate(task, 1001)
        assert json.dumps(a, sort_keys=True) != json.dumps(c, sort_keys=True), task
        placement = lambda w: [o["pos"] for o in w["objects"]] + [p["pos"] for p in w.get("props", ())]
        assert placement(a) != placement(c), task


def test_articulated_props_rest_and_report_no_joint_state_to_the_robot():
    """The drawer and the spring button are jointed Newton bodies at rest at zero travel; robot_state
    carries no prop or object state."""
    for task in ("drawer_open_pick", "push_button_then_fetch"):
        world = procedural.generate(task, 0)
        ep = physics.Episode(world)
        ctx = motion.context(ep, world["start"]["xy"], world["start"]["yaw"])
        ctx.hold(.6)
        for prop in world["props"]:
            assert abs(ep.prop_position(prop["name"])) < 2e-3, (task, prop["name"], ep.prop_position(prop["name"]))
    sim = G1NewtonSim(render_enabled=False)
    sim.reset("g1_newton/drawer-open-pick", 0)
    state = sim.call("g1/robot_state", {})
    keys = list(_keys(state))
    assert not [k for k in keys if any(word in k.lower() for word in FORBIDDEN + ("drawer", "prop", "button", "_mat", "event"))]
    assert state["tactile"]["side"] == "right" and state["tactile_left"]["side"] == "left"
    sim.close()


def test_stop_mid_motion_cancels_within_one_step_holds_and_bumps_generation():
    sim = G1NewtonSim(render_enabled=False)
    sim.reset("g1_newton/async-dynamic-obstacle", 0)
    p = sim.episode.pose()
    sim.start("g1/execute_skill", {"skill": "walk_to", "xy": (p[:2] + 1.5 * np.array([np.cos(p[3]), np.sin(p[3])])).tolist()})
    for _ in range(60):
        sim.step(None)
    assert sim.ctx.phase == "walk_to" and sim.program is not None
    before = sim.call("g1/robot_state", {})
    assert before["generation"] == 0 and not before["stopped"]
    t0 = time.perf_counter()
    sim.end("g1/execute_skill", "stopped")
    cancel_s = time.perf_counter() - t0
    steps = sim.steps
    sim.step(None)                         # the very next control step runs no program
    after = sim.call("g1/robot_state", {})
    assert sim.program is None and sim.goal["status"] == "aborted" and sim.steps == steps + 1
    assert after["generation"] == 1 and after["stopped"] and after["phase"] == "stand hold"
    assert cancel_s < physics.PERIOD, cancel_s
    for _ in range(100):
        sim.step(None)
    end = sim.episode.pose()
    assert end[2] > .70 and sim.episode.tilt_deg() < 10. and not sim.judge.fall
    metrics = sim.call("world/scene_eval_metrics", {})
    assert metrics["sim_only"] and metrics["seed"] == 0 and metrics["falls"] == 0
    sim.close()


def test_newton_steps_the_converted_model():
    import newton
    world = procedural.generate("pick_place_local", 0)
    ep = physics.Episode(world)
    assert isinstance(ep.solver, newton.solvers.SolverMuJoCo)
    ctx = motion.context(ep, world["start"]["xy"], world["start"]["yaw"])
    q0 = ep.state.joint_q.numpy().copy()
    ctx.hold(.5)
    q1 = ep.state.joint_q.numpy()
    assert ep.steps == 25 and np.isfinite(q1).all() and not np.array_equal(q0, q1)
    # 29 body joints driven by final_rate03's position targets, 12 Inspire servos by MJCF actuators.
    assert len(ep.body_coord) == 29 and len(ep.hand_ctrl) == 12


def test_stand_and_walk_without_falling():
    world = procedural.generate("pick_place_local", 0)
    ep = physics.Episode(world)
    ctx = motion.context(ep, world["start"]["xy"], world["start"]["yaw"])
    ctx.hold(2.)
    start = ep.pose()
    assert start[2] > .74 and ep.tilt_deg() < 6.
    goal = start[:2] + .6 * np.array([np.cos(start[3]), np.sin(start[3])])
    M.walk_to(ctx, goal, start[3])
    end = ep.pose()
    assert np.linalg.norm(end[:2] - goal) < .12
    assert min(p[2] for p in ctx.log["pose"]) > .70 and max(ctx.log["tilt"]) < 20.


def test_seed_1000_world_and_cpu_physics_repeat_bit_for_bit(monkeypatch):
    a, b = procedural.generate("locomanip_room_transfer", 1000), procedural.generate("locomanip_room_transfer", 1000)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["split"] == "eval" and a["mannequins"] and procedural.generate("pick_place_local", 0)["split"] == "dev"
    monkeypatch.setenv("G1_NEWTON_SOLVER", "cpu")
    runs = []
    for _ in range(2):
        ep = physics.Episode(a)
        ctx = motion.context(ep, a["start"]["xy"], a["start"]["yaw"])
        ctx.hold(.6)
        p = ep.pose()
        M.walk_to(ctx, p[:2] + .4 * np.array([np.cos(p[3]), np.sin(p[3])]), p[3], max_ticks=200)
        runs.append(ep.state.joint_q.numpy().copy())
    np.testing.assert_array_equal(runs[0], runs[1])


@pytest.fixture(scope="module")
def starter():
    """The starter task end to end through the backend: perception-driven pick and place, local seed 0.
    Hand joints and tactile are recorded at the first lift tick (the confirmed grasp)."""
    sim = G1NewtonSim()
    sim.reset("g1_newton/pick-place-local", 0)
    state = sim.call("g1/robot_state", {})
    sim.start("g1/execute_skill", {"skill": sim.skill})
    grasp = None
    while not sim.done and sim.steps < 15000:
        sim.step(None)
        if grasp is None and sim.ctx.phase == "lift":
            ep = sim.episode
            starts = ep.model.joint_q_start.numpy()
            angle = {f"{f}_{k}": float(np.degrees(ep._q[starts[ep.joint_index[f"R_{f}_{k}_joint"]]]))
                     for f in FINGERS for k in ("proximal", "intermediate")}
            grasp = {"angles_deg": angle, "tactile": ep.tactile()}
    result = {"robot_state": state, "grasp": grasp, "goal": sim.goal, "measures": sim.measures(),
              "done": sim.done, "success": sim.success}
    sim.close()
    return result


def test_tactile_and_robot_state_carry_no_shear_or_privileged_state(starter):
    keys = list(_keys(starter["robot_state"])) + list(_keys(starter["grasp"]["tactile"]))
    assert not [k for k in keys if any(word in k.lower() for word in FORBIDDEN)]
    zones = starter["grasp"]["tactile"]["zones"]
    assert set(zones) == set(physics.ZONES)
    for zone in zones.values():
        assert set(zone) == {"normal_N", "cop_wrist_m", "active"}
    # Non-zero normal force on the thumb and at least one finger; no tangential (shear) channel exists.
    assert zones["thumb"]["normal_N"] > .4 and max(zones[f]["normal_N"] for f in FINGERS) > .4
    assert not any("shear" in json.dumps(z).lower() for z in zones.values())


def test_enveloping_grasp_curls_each_finger_at_least_45_degrees(starter):
    angles = starter["grasp"]["angles_deg"]
    for f in FINGERS:
        assert angles[f"{f}_proximal"] + angles[f"{f}_intermediate"] >= 45., angles
    tactile = starter["grasp"]["tactile"]
    assert tactile["opposed_contact"]
    assert sum(tactile["zones"][f]["active"] for f in FINGERS) >= 2


def test_starter_task_passes_from_onboard_perception(starter):
    assert starter["done"] and starter["success"], json.dumps(starter["measures"])
    m = starter["measures"]
    assert m["passed"] and m["lifted"] and m["placed_on_target"] and m["falls"] == 0
    assert m["upright_cos"] > .95 and m["target_error_m"] < .16
