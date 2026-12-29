"""Check Kinex's exported G1 tree in the moving pelvis frame."""
import mujoco
import numpy as np

from kinex_sim_halo.backend import HaloSim
from tests.kinex.geometry import Rig, compose, requires_kinex, rt, xyzq

pytestmark = requires_kinex


def test_g1_joint_order_and_link_poses(tmp_path):
    from kinex.common.joints import JointModel

    rig = Rig("halo/door", tmp_path)
    joint = JointModel(rig.profiles["g1"], rig.directory / "g1")
    sim = HaloSim()
    try:
        sim.reset("door", 0)
        sim.start("g1/execute_skill", {"skill": "door"})
        for _ in range(100):
            sim.step(None)
        state = sim.call("g1/robot_state", {})
        assert list(state["joints"]) == joint.names
        root = state["pelvis"]
        base = xyzq(root["position_m"] + root["orientation_xyzw"])
        # Recompute forward kinematics at the integrated qpos on scratch data.
        data = mujoco.MjData(sim.env.m)
        data.qpos[:] = sim.env.d.qpos
        mujoco.mj_kinematics(sim.env.m, data)
        for link in ("torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
                     "left_ankle_roll_link", "right_ankle_roll_link"):
            expected = compose(base, rig.link("g1", state["position_rad"], link))
            measured = rt(data.body(link).xpos, data.body(link).xquat)
            for actual, target in zip(measured, expected):
                np.testing.assert_allclose(actual, target, atol=1e-8)
    finally:
        sim.close()
