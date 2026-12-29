"""HALO physics and exported model parity in the halo environment."""
import json

import numpy as np
import pytest

from kinex_sim.catalog import tasks
from kinex_sim_halo import assets
from kinex_sim_halo.backend import HaloSim
from kinex_sim_halo.tracker import Tracker

OP = "g1/execute_skill"


def test_stance_height_from_encoders_ignores_world_translation():
    from types import SimpleNamespace
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(assets.root() / assets.SCENE))
    addresses = [model.joint(f"{side}_{joint}_joint").qposadr[0] for side in ("left", "right")
                 for joint in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    sim = SimpleNamespace(env=SimpleNamespace(m=model), qadr=addresses, _leg_fk=None)
    reference = mujoco.MjData(model)
    reference.qpos[:3] = [2., -1., 4.]
    heights = []
    for bend in (0., .5, 1.6):
        angles = np.tile([-bend / 2, 0., 0., bend, -bend / 2, 0.], 2)
        reference.qpos[addresses] = angles
        mujoco.mj_forward(model, reference)
        height = HaloSim._support_height(sim, angles, reference.qpos[3:7])
        _, soles = sim._leg_fk
        assert len(soles) == 8
        expected = reference.qpos[2] - np.min(reference.geom_xpos[soles, 2] - model.geom_size[soles, 0])
        assert height == pytest.approx(expected)
        heights.append(height)
    assert heights[0] > heights[1] > heights[2]


def test_frozen_models_match_golden_trace():
    bundle = assets.root() / assets.BUNDLE
    tracker = Tracker(bundle)
    models = json.loads((bundle / "manifest.json").read_text())["models"]
    with np.load(bundle / "golden_trace.npz") as trace:
        for model, source, output in [("encoder", "encoder_in", "encoder_out"), ("policy", "obs", "action")]:
            predictions = np.stack([tracker.infer(model, row) for row in trace[source]])
            np.testing.assert_allclose(predictions, trace[output], rtol=0, atol=models[model + "_onnx"]["parity_atol"])


@pytest.mark.parametrize("task", tasks(name="halo"))
def test_all_tasks_initialize_and_advance_one_tick(task):
    sim = HaloSim()
    try:
        sim.reset(task, 0)
        scene = sim.call("g1/scene_state", {})
        assert set(scene["layout"]) == set(scene["objects"])
        for name, obj in scene["objects"].items():
            body = sim.env.d.body({"door": "door_leaf", "box": "box_object"}.get(name, name))
            np.testing.assert_allclose(obj["orientation_xyzw"], body.xquat[[1, 2, 3, 0]])
        state = sim.call("g1/robot_state", {})
        np.testing.assert_allclose(state["pelvis"]["orientation_xyzw"], sim.env.d.qpos[[4, 5, 6, 3]])
        assert len(state["joints"]) == 29
        initial = sim.env.d.time
        sim.start(OP, {"skill": scene["skill"]})
        assert sim.time_s == 0 and sim.env.d.time == initial
        sim.step(None)
        assert sim.env.d.time - initial == pytest.approx(sim.period)
        assert not sim.measures()["passed"]
    finally:
        sim.close()


def test_door_episode_and_reset():
    sim = HaloSim()
    sim.reset("door", 0)
    start = sim.env.pose()
    sim.start(OP, {"skill": "sit"})
    assert sim.goals[OP]["status"] == "aborted" and not sim.done
    sim.start(OP, {"skill": "door"})
    for _ in range(2000):
        sim.step(None)
        if sim.done:
            break
    result = sim.measures()
    assert sim.done and result["passed"] and sim.success and sim.reward == 1.
    assert result["falls"] == 0 and result["door_or_wall_contact_max_N"] < 1.
    assert start[0] < 4.6 and sim.env.pose()[0] > 5.2 and sim.env.tilt_deg() < 30
    assert sim.steps == sim.ctx.t and sim.env.d.time == pytest.approx(.6 + sim.time_s)
    with pytest.raises(ValueError):
        sim.reset("unknown", 1)
    assert sim.measures() == result
    sim.reset("door", 0)
    np.testing.assert_allclose(sim.env.pose(), start)
    assert not sim.success and not sim.done and sim.steps == 0
    sim.close()


def test_doorway_contact_overrides_completed_chain(monkeypatch):
    sim = HaloSim()
    sim.reset("door-goto", 0)
    contacts = sim.env.contacts

    def sample():
        values = contacts()
        if sim.env.pose()[0] > 5.2:
            values["wall"] = 1.
        return values

    monkeypatch.setattr(sim.env, "contacts", sample)
    sim.start(OP, {"skill": sim.skill})
    for _ in range(2000):
        sim.step(None)
        if sim.done:
            break
    result = sim.measures()
    assert sim.done and result["metrics"]["steps_done"] == 2
    assert result["door_or_wall_contact_max_N"] == 1. and not result["passed"]
    assert not sim.success and sim.goals[OP]["status"] == "aborted"
    sim.close()


def test_spectator_views_and_reset():
    sim = HaloSim()
    sim.configure_spectators(width=640, height=360)
    try:
        for seed in (0, 1):
            sim.reset("door", seed)
            groups = sim.env.m.geom_group.copy()
            initial = sim.env.d.qpos.copy()
            frames = sim.render_spectators()
            assert set(frames) == {"third_person", "overview"}
            for name, frame in frames.items():
                assert frame.shape == (360, 640, 3) and frame.dtype == np.uint8
                assert frame.flags.c_contiguous and frame.std() > 1
                fx, fy, cx, cy = sim.spectator_intrinsics(name)
                assert fx == fy == pytest.approx(180 / np.tan(np.deg2rad(sim.env.m.vis.global_.fovy) / 2))
                assert (cx, cy) == (319.5, 179.5)
            assert not np.array_equal(frames["third_person"], frames["overview"])
            np.testing.assert_array_equal(sim.env.m.geom_group, groups)
            np.testing.assert_array_equal(sim.env.d.qpos, initial)
            assert sim.time_s == 0
    finally:
        sim.close()


def stage(sim, name, **kwargs):
    sim.start(OP, {"subtask": name, **kwargs})
    for _ in range(2000):
        if sim.goals[OP]["status"] is not None:
            break
        sim.step(None)
    assert sim.goals[OP]["status"] == "succeeded", sim.goals[OP]["result"]
    return sim.goals[OP]["result"]


def test_composable_door_goto():
    sim = HaloSim()
    try:
        sim.reset("halo/door-goto", 0)
        door = stage(sim, "sidewalk")
        assert door["success"] and door["door_or_wall_contact_max_N"] < 1. and door["end_x_m"] > 5.2
        assert sim.chain_done == 1 and not sim.done and not door["judge"]["passed"]
        for _ in range(60):
            sim.step(None)
            assert sim.env.pose()[2] > .62 and sim.env.tilt_deg() < 30
        scene = sim.call("g1/scene_state", {})
        assert scene["phase"] == "idle" and scene["pelvis"] == sim.call("g1/robot_state", {})["pelvis"]
        assert [s["subtask"] for s in scene["stage_history"]] == ["sidewalk"]
        assert sim.steps == sim.ctx.t == len(sim.ctx.log["pose"]) == len(sim.ctx.contact["door"])
        person = stage(sim, "go_to_human", finish=True)
        assert sim.done and sim.success and sim.reward == 1.
        assert person["judge"] == sim.measures() and sim.measures()["passed"] is True
        assert sim.chain_done == 2 and sim.measures()["falls"] == 0
        assert [s["subtask"] for s in sim.stage_history] == ["sidewalk", "go_to_human"]
    finally:
        sim.close()


def test_idle_stop_and_explicit_finish():
    sim = HaloSim()
    try:
        sim.reset("door", 0)
        for goal in ({"subtask": "unknown"}, {"subtask": "stand", "extra": 1}, {"skill": "door", "finish": True}):
            sim.start(OP, goal)
            assert sim.goals[OP]["status"] == "aborted" and not sim.started
        for _ in range(75):
            sim.step(None)
        assert sim.ctx.t == len(sim.ctx.log["pose"]) == len(sim.ctx.contact["door"]) == 50
        sim.start(OP, {"subtask": "stand"})
        sim.step(None)
        sim.end(OP, "stopped")
        assert sim.goals[OP]["status"] == "aborted" and not sim.done and not sim.stage_history
        assert sim.ctx.phase == "idle" and sim.program is None
        sim.start(OP, {"subtask": "go_to_box"})
        assert sim.goals[OP]["status"] == "aborted" and not sim.done
        assert not sim.stage_history[-1]["success"]
        result = stage(sim, "finish")
        assert sim.done and not sim.success and not result["judge"]["passed"]
        assert sim.ctx.t == 76 and sim.steps == 101
    finally:
        sim.close()
