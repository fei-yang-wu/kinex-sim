"""Physical HALO stages, grip history and calibrated onboard observations."""
import numpy as np
import pytest

from kinex_sim_halo import assets
from kinex_sim_halo.backend import HaloSim

OP = "g1/execute_skill"


def test_fixtures_preserve_g1_inertia_and_legacy_dofs():
    import mujoco

    base = mujoco.MjModel.from_xml_path(str(assets.root() / assets.SCENE))
    sim = HaloSim()
    try:
        sim.reset("push", 0)
        assert sim.env.m.nv == base.nv
        sim.reset("pick-place-local", 0)
        model = sim.env.m
        assert model.nv == base.nv + 6 and model.neq == base.neq
        assert model.joint("carry_box_free").type[0] == mujoco.mjtJoint.mjJNT_FREE
        assert model.body_gravcomp[model.body("carry_box").id] == 0
        for i in np.flatnonzero(base.body_rootid == base.body("pelvis").id):
            original = base.body(i)
            current = model.body(original.name)
            for field in ("mass", "inertia", "ipos", "iquat"):
                np.testing.assert_array_equal(getattr(original, field), getattr(current, field))
    finally:
        sim.close()


def test_onboard_rgbd():
    sim = HaloSim()
    try:
        sim.reset("pick-place-local", 0, randomize=False)
        poses = sim.call("g1/robot_state", {})["cameras"]
        assert set(poses) == set(sim.cameras) and not sim._renderers
        for camera, w, h in (("camera_head", 640, 400), ("camera_chest", 424, 240)):
            assert sim.intrinsics(camera)[:2] == (w, h)
            pos, q = sim.camera_pose(camera)
            np.testing.assert_allclose(poses[camera]["position_m"], pos)
            np.testing.assert_allclose(poses[camera]["orientation_xyzw"], q[[1, 2, 3, 0]])
            rgb, depth = sim.render(camera), sim.render_depth(camera)
            assert rgb.shape == (h, w, 3) and rgb.dtype == np.uint8
            assert depth.shape == (h, w) and np.isfinite(depth).all()
            r, g, b = rgb.transpose(2, 0, 1)
            for mask in ((r > 180) & (g < 150) & (b < 80), (r < 70) & (g > 150) & (b > 150)):
                assert np.count_nonzero(mask) >= 50
                assert .4 < np.median(depth[mask]) < 1.5
            np.testing.assert_array_equal(sim.render_depth(camera), depth)
        assert sim.steps == 0
        sim.reset("pick-place-local", 0)
        assert not sim._renderers
        noisy = sim.render_depth("camera_chest")
        assert .009 < np.std(noisy[depth > 0]/depth[depth > 0]) < .011
    finally:
        sim.close()


def stage(sim, name, **kwargs):
    sim.start(OP, {"subtask": name, **kwargs})
    for _ in range(2500):
        if sim.goals[OP]["status"] is not None:
            break
        sim.step(None)
    assert sim.goals[OP]["status"] == "succeeded", sim.goals[OP]["result"]


@pytest.mark.parametrize("task,seed", [("pick-place-local", 0), ("pick-place-local", 1),
                                       ("pick-place-box", 0), ("door-pick-place", 0)])
def test_bimanual_stages(task, seed):
    sim = HaloSim()
    try:
        sim.reset("halo/" + task, seed)
        if task == "door-pick-place":
            assert sim.env.pose()[0] < 4.6
            stage(sim, "sidewalk")
            assert sim.env.pose()[0] > 5.2
        objects = sim.call("g1/scene_state", {})["objects"]
        stage(sim, "pick_box", box_xyz=objects["carry_box"]["position_m"])
        assert not sim.done and sim.measures()["lifted"] and not sim.measures()["passed"]
        assert sim.ctx.phase == "idle" and sim.ctx.player.s.over is not None
        contact = sim.call("g1/robot_state", {})["box_contacts_N"]
        assert min(contact["left_palm_box_N"], contact["right_palm_box_N"]) > 1
        assert contact["box_source_N"] == 0
        local = task == "pick-place-local"
        stage(sim, "place_box", target_xyz=objects["target_pad"]["position_m"], local=local, finish=True)
        result = sim.measures()
        assert sim.done and sim.success and result["passed"] and result["falls"] == 0
        assert result["airborne_bilateral_s"] >= .20 and not result["dropped"]
        assert result["placed_on_target"] and result["target_error_m"] <= (.12 if local else .16)
        assert result["left_palm_box_N"] == result["right_palm_box_N"] == 0
        assert result["box_target_N"] > 1. and result["box_speed_mps"] < .08
        assert result["door_or_wall_contact_max_N"] < 1.
        assert not sim._renderers
    finally:
        sim.close()


def test_bounded_visual_turn():
    sim = HaloSim()
    try:
        sim.reset("pick-place-box", 0)
        for yaw in (True, float("nan"), 4.):
            sim.start(OP, {"subtask": "turn_to", "yaw_rad": yaw})
            assert sim.goals[OP]["status"] == "aborted" and sim.steps == 0
        stage(sim, "turn_to", yaw_rad=.5)
        assert abs(sim.env.pose()[3] - .5) < .15
        assert 0 < sim.steps <= 425 and not sim.done
        assert not sim.measures()["lifted"] and not sim.measures()["passed"]
    finally:
        sim.close()
