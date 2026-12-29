"""Inspire hands on HALO's G1: the graft, onboard views and strict five-finger stages."""
import numpy as np
import pytest

from kinex_sim_halo import assets, dexterous
from kinex_sim_halo.backend import HaloSim

OP = "g1/execute_skill"


def test_graft_keeps_the_g1_and_adds_two_inspire_hands():
    import mujoco

    base = mujoco.MjModel.from_xml_path(str(assets.root() / assets.SCENE))
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", 0)
        m = sim.env.m
        # 12 actuated + 12 mimic finger joints, and the object's free joint.
        assert m.nv == base.nv + 24 + 6 and m.nu == base.nu + 12
        assert m.neq == base.neq + 12
        assert np.all(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)
        assert not np.any(m.eq_type == mujoco.mjtEq.mjEQ_WELD)
        ratios = sorted(round(float(m.eq_data[i, 1]), 3) for i in range(m.neq))
        assert ratios == [1.] * 8 + [1.6] * 2 + [2.4] * 2
        np.testing.assert_array_equal(m.eq_solref, [[.02, 1.]] * 12)
        assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC and m.opt.impratio == 100

        names = dexterous.hand_actuators()
        assert names[0].startswith("R_") and names[-1].startswith("L_") and len(names) == 12
        assert [m.actuator(i).name for i in sim.env.hand_actuators] == names
        for name in names:
            act, joint = m.actuator(name), m.joint(name)
            assert act.gainprm[0] == 3. and act.biasprm[1] == -3. and act.biasprm[2] == -.05
            np.testing.assert_array_equal(act.forcerange, [-1., 1.])
            dof = name[2:-6]
            np.testing.assert_allclose(act.ctrlrange, dexterous.DOF_RANGE[dof])
            assert joint.armature[0] == .002 and joint.damping[0] == .1

        for prefix in ("L", "R"):
            hand = m.body(f"{prefix}_hand_base_link").id
            assert m.body_parentid[hand] == m.body(f"{'left' if prefix == 'L' else 'right'}_wrist_yaw_link").id
            geoms = [g for g in range(m.ngeom) if m.geom_contype[g] and
                     m.body_rootid[m.geom_bodyid[g]] == m.body("pelvis").id and
                     mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]).startswith(prefix + "_")]
            assert len(geoms) >= 12
            for g in geoms:
                assert m.geom_condim[g] == 4
                np.testing.assert_allclose(m.geom_friction[g], dexterous.HAND_FRICTION)
        # The legacy body keeps its inertia; only the weightless hand base is new mass.
        for i in np.flatnonzero(base.body_rootid == base.body("pelvis").id):
            original, current = base.body(i), m.body(base.body(i).name)
            for field in ("mass", "inertia", "ipos", "iquat"):
                np.testing.assert_array_equal(getattr(original, field), getattr(current, field))
        assert not [n for n in ("left_hand_palm_link", "right_hand_palm_link")
                    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) >= 0]

        # Other HALO tasks never see the hands.
        sim.reset("halo/pick-place-local", 0)
        assert sim.env.m.nv == base.nv + 6 and sim.env.m.nu == base.nu and sim.env.m.neq == base.neq
    finally:
        sim.close()


@pytest.mark.parametrize("seed,shape", [(0, "cylinder"), (1, "block")])
def test_fixtures_and_onboard_views(seed, shape):
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", seed, randomize=False)
        layout = sim.env.layout
        obj, pad = layout["dex_object"], layout["target_pad"]
        assert obj["shape"] == shape
        assert .80 <= layout["source_stand"]["top"] <= .84
        assert .55 <= np.linalg.norm(np.subtract(pad["pos"][:2], obj["pos"][:2])) <= .72
        m = sim.env.m
        geom = m.geom("dex_object")
        assert geom.condim[0] == 4 and m.body("dex_object").mass[0] == pytest.approx(obj["mass"])
        np.testing.assert_allclose(geom.friction, dexterous.OBJECT_FRICTION)
        np.testing.assert_allclose(geom.solref, [.012, 1.])
        state = sim.call("g1/robot_state", {})
        assert set(state["tactile"]["zones"]) == set(dexterous.TOUCH)
        assert set(state["sim_eval"]["finger_contacts_N"]) >= {f"{f}_N" for f in ("thumb", "index", "middle", "ring", "pinky")}
        assert len(state["hand_joints_rad"]) == len(state["hand_joints"]) == 12
        for camera, w, h in (("camera_head", 640, 400), ("camera_chest", 424, 240)):
            assert sim.intrinsics(camera)[:2] == (w, h)
            rgb, depth = sim.render(camera), sim.render_depth(camera)
            r, g, b = rgb.astype(int).transpose(2, 0, 1)
            coral = (r > 160) & (g < 100) & (b < 100)
            cyan = (r < 70) & (g > 150) & (b > 150)
            for mask in (coral, cyan):
                assert np.count_nonzero(mask) >= 30, camera
                assert .4 < np.median(depth[mask]) < 2.
    finally:
        sim.close()


def stage(sim, name, **kwargs):
    sim.start(OP, {"subtask": name, **kwargs})
    for _ in range(4000):
        if sim.goals[OP]["status"] is not None:
            break
        sim.step(None)
    assert sim.goals[OP]["status"] == "succeeded", sim.goals[OP]["result"]
    return sim.goals[OP]["result"]


def test_goals_are_checked():
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", 0)
        for goal in ({"subtask": "dex_pick", "obj_xyz": [1., 2.]}, {"subtask": "dex_pick", "box_xyz": [1., 2., 3.]},
                     {"subtask": "dex_place", "local": 1}, {"subtask": "dex_place"}):
            sim.start(OP, goal)
            assert sim.goals[OP]["status"] == "aborted"
        assert sim.steps == 0 and not sim.measures()["passed"]
    finally:
        sim.close()


@pytest.mark.parametrize("task,seed", [("dex-pick-place", 0), ("dex-pick-place", 1),
                                       ("dex-locomanip", 0), ("door-dex-pick-place", 0)])
def test_five_finger_stages(task, seed):
    sim = HaloSim()
    try:
        sim.reset("halo/" + task, seed)
        if task.startswith("door"):
            assert sim.env.pose()[0] < 4.6
            stage(sim, "sidewalk")
            assert sim.env.pose()[0] > 5.2
        objects = sim.call("g1/scene_state", {})["objects"]
        picked = stage(sim, "dex_pick", obj_xyz=objects["dex_object"]["position_m"])
        result = sim.measures()
        assert result["lifted"] and not result["passed"] and not sim.done
        assert picked["success"] and picked["grasp_event"] == "GRASP_CONFIRMED"
        assert dexterous.grasp_confirmed(picked["tactile"])
        tactile = sim.call("g1/robot_state", {})["tactile"]
        assert tactile["opposed_contact"] and tactile["zones"]["thumb"]["active"]
        assert sum(tactile["zones"][f]["normal_N"] for f in dexterous.FINGERS) > .4
        local = task == "dex-pick-place"
        placed = stage(sim, "dex_place", target_xyz=objects["target_pad"]["position_m"], local=local, finish=True)
        assert placed["success"] and not placed["tactile"]["opposed_contact"]
        assert placed["tactile"]["reflex"]["slip_arrests"] <= dexterous.SlipMonitor.MAX_ARRESTS
        result = sim.measures()
        assert sim.done and sim.success and result["passed"] and result["falls"] == 0
        assert result["lifted"] and not result["dropped"] and result["placed_on_target"]
        assert result["airborne_opposed_s"] >= .2
        assert result["target_error_m"] <= (.10 if local else .14)
        assert result["max_thumb_N"] > .4 and result["max_fingers_N"] > .4
        assert result["thumb_N"] == result["palm_N"] == 0 and result["obj_target_N"] > .4
        assert result["obj_speed_mps"] < .08 and result["door_or_wall_contact_max_N"] < 1.
    finally:
        sim.close()


FORBIDDEN = ("shear", "tangent", "friction", "scene", "dex_object", "obj_")


def keys(tree):
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield key
            yield from keys(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from keys(value)


def test_tactile_schema_has_only_hardware_signals():
    """RH56DFTP pads report normal force; the hand reports joint angles. No
    shear, friction ratio or object pose reaches the tactile stream."""
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", 0)
        for _ in range(5):
            sim.step(None)
        state = sim.call("g1/robot_state", {})
        tactile = state["tactile"]
        assert set(tactile) == {"time_s", "wrist_pose", "zones", "digits", "opposed_contact", "reflex"}
        assert set(tactile["wrist_pose"]) == {"position_m", "orientation_xyzw"}
        assert np.linalg.norm(tactile["wrist_pose"]["orientation_xyzw"]) == pytest.approx(1.)
        assert list(tactile["zones"]) == ["thumb", "index", "middle", "ring", "pinky", "palm"]
        for zone in tactile["zones"].values():
            assert set(zone) == {"normal_N", "cop_wrist_m", "active"}
            assert zone["normal_N"] >= 0 and zone["active"] == (zone["normal_N"] > dexterous.ACTIVE_N)
            assert (zone["cop_wrist_m"] is None) == (zone["normal_N"] <= 1e-6)
        assert list(tactile["digits"]) == list(dexterous.DIGITS)
        for digit in tactile["digits"].values():
            assert set(digit) == {"q_rad", "target_rad", "stall_error_rad", "status"}
            assert digit["status"] in ("open", "moving", "empty_closed", "stalled_contact")
        assert set(tactile["reflex"]) == {"slip_detected", "slip_arrests", "last_event"}
        assert not tactile["opposed_contact"] and tactile["reflex"]["slip_arrests"] == 0
        for key in keys(tactile):
            assert key != "Ft" and not any(word in key.lower() for word in FORBIDDEN), key
        # Simulator-only judging stays outside the tactile stream, labelled as such.
        assert set(state) >= {"tactile", "sim_eval"}
        assert "tactile" not in state["sim_eval"]
    finally:
        sim.close()


class _Pads:
    """Scripted hardware signals for the slip monitor."""

    def __init__(self):
        import types
        self.grip, self.cop, self.q = 20., [.18, .07, 0.], np.full(4, 1.2)
        self.reflex = {"slip_detected": False, "slip_arrests": 0, "last_event": None}
        self.qadr = np.arange(4)
        self.env = types.SimpleNamespace(d=types.SimpleNamespace(qpos=self.q), hand_targets=np.r_[[1.2] * 4, .4, 1.3, [0.] * 6])

    def zones(self):
        share = self.grip / 2
        zones = {t: {"normal_N": share / 4, "cop_wrist_m": [.21, .06, 0.], "active": True} for t in dexterous.TOUCH[1:5]}
        zones["thumb"] = {"normal_N": share, "cop_wrist_m": list(self.cop), "active": True}
        zones["palm"] = {"normal_N": 0., "cop_wrist_m": None, "active": False}
        return zones


def test_slip_monitor_squeezes_on_fast_slip_only():
    pads = _Pads()
    monitor = dexterous.SlipMonitor(pads)
    for _ in range(60):
        pads.cop[0] += .0003            # slow re-seating: 1.8 cm over 1.2 s
        monitor()
    pads.q[0] += .3                     # the pinky rolls off a curved side
    for _ in range(20):
        monitor()
    assert pads.reflex["slip_arrests"] == 0
    pads.q[:2] += .2                    # two fingers close together: the object leaves
    for _ in range(dexterous.SlipMonitor.PERSIST):
        monitor()
    assert pads.reflex["slip_arrests"] == 1
    for _ in range(dexterous.SlipMonitor.SETTLE + dexterous.SlipMonitor.WINDOW + 1):
        monitor()
    assert pads.reflex["slip_arrests"] == 1
    pads.reflex.update(slip_arrests=0, last_event=None)
    monitor.arrests = 0
    before = pads.env.hand_targets.copy()
    pads.grip = 6.                      # the object slides out: grip falls 70 %
    for _ in range(dexterous.SlipMonitor.PERSIST):
        monitor()
    assert pads.reflex == {"slip_detected": True, "slip_arrests": 1, "last_event": "SLIP_ARRESTED"}
    squeeze = pads.env.hand_targets - before
    np.testing.assert_allclose(squeeze[:6], dexterous.SlipMonitor.SQUEEZE)
    assert not squeeze[6:].any()
    for _ in range(400):                # repeated slips: bounded squeezes, within the servo range
        pads.grip = 20. if pads.grip < 10 else 6.
        for _ in range(30):
            monitor()
    assert pads.reflex["slip_arrests"] == dexterous.SlipMonitor.MAX_ARRESTS
    hi = [dexterous.DOF_RANGE[d][1] for d in dexterous.HAND_DOF]
    assert np.all(pads.env.hand_targets[:6] <= hi)


def run_goal(sim, goal):
    sim.start(OP, goal)
    for _ in range(4000):
        if sim.goals[OP]["status"] is not None:
            break
        sim.step(None)
    return sim.goals[OP]["status"], sim.goals[OP]["result"]


@pytest.mark.parametrize("seed", [0, 1])
def test_offset_grasp_reports_insufficient_contacts_then_aligned_retry(seed):
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", seed)
        objects = sim.call("g1/scene_state", {})["objects"]
        obj = np.array(objects["dex_object"]["position_m"])
        # 5.5 cm toward the approach side: the fingers close on air.
        status, missed = run_goal(sim, {"subtask": "dex_pick", "obj_xyz": (obj - [0., .055, 0.]).tolist()})
        # A failed stage aborts the goal and still reports what the hand felt.
        assert status == "aborted" and not missed["success"]
        assert missed["grasp_event"] == "GRASP_INSUFFICIENT_CONTACTS"
        assert not dexterous.grasp_confirmed(missed["tactile"])
        tactile = sim.call("g1/robot_state", {})["tactile"]
        assert not any(zone["active"] for zone in tactile["zones"].values())
        assert all(digit["status"] in ("open", "moving") for digit in list(tactile["digits"].values())[:4])
        # Retracted without toppling or shifting the object.
        after = np.array(sim.call("g1/scene_state", {})["objects"]["dex_object"]["position_m"])
        assert np.linalg.norm(after - obj) < .005
        assert not sim.measures()["lifted"] and sim.measures()["falls"] == 0
        # A place without a confirmed grasp is refused.
        status, refused = run_goal(sim, {"subtask": "dex_place", "target_xyz": objects["target_pad"]["position_m"],
                                    "local": True})
        assert status == "aborted" and not refused["success"] and refused["note"] == "no opposed five-finger grasp"

        status, picked = run_goal(sim, {"subtask": "dex_pick", "obj_xyz": obj.tolist()})
        assert status == "succeeded" and picked["success"], picked
        assert picked["grasp_event"] == "GRASP_CONFIRMED" and dexterous.grasp_confirmed(picked["tactile"])
        assert sim.measures()["lifted"]
    finally:
        sim.close()


def test_trajectory_recorder_is_opt_in(tmp_path, monkeypatch):
    """HALO_RECORD_TRAJECTORY writes simulation-only 50 Hz body poses for
    offline rendering; without it nothing is recorded or written."""
    import json

    from kinex_sim_halo import trajectory

    monkeypatch.delenv(trajectory.ENV, raising=False)
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", 1)
        sim.step(None)
        assert sim._trajectory is None
    finally:
        sim.close()
    assert not list(tmp_path.iterdir())

    path = tmp_path / "trajectory_50hz.npz"
    monkeypatch.setenv(trajectory.ENV, str(path))
    sim = HaloSim()
    try:
        sim.reset("halo/dex-pick-place", 1)
        for _ in range(25):
            sim.step(None)
        state = sim.call("g1/robot_state", {})
        assert not any("trajectory" in key for key in state)
        import mujoco

        m = sim.env.m
        qpos = sim.env.d.qpos.copy()
        k = mujoco.MjData(m)
        k.qpos[:] = qpos
        mujoco.mj_kinematics(m, k)
        xpos, xquat = k.xpos.copy(), k.xquat.copy()
    finally:
        sim.close()
    data = np.load(path)
    assert str(data["note"]) == trajectory.NOTE
    assert float(data["dt"]) == pytest.approx(.02) and str(data["task"]) == "dex_pick_place" and int(data["seed"]) == 1
    names = list(data["body_names"])
    assert len(names) == m.nbody
    assert {"pelvis", "right_wrist_yaw_link", "R_hand_base_link", "L_hand_base_link", "R_thumb_distal",
            "dex_object", "target_pad", "source_stand", "target_stand"} <= set(names)
    n = len(data["time_s"])
    assert n == 25
    np.testing.assert_allclose(np.diff(data["time_s"]), .02)
    assert data["qpos"].shape == (n, m.nq) and data["qvel"].shape == (n, m.nv)
    assert data["xpos"].shape == (n, m.nbody, 3) and data["xquat"].shape == (n, m.nbody, 4)
    np.testing.assert_array_equal(data["qpos"][-1], qpos)
    np.testing.assert_allclose(data["xpos"][-1], xpos)
    np.testing.assert_allclose(data["xquat"][-1], xquat)
    np.testing.assert_allclose(np.linalg.norm(data["xquat"][-1], axis=1), 1., atol=1e-9)
    tactile = json.loads(str(data["tactile_json"][-1]))
    assert set(tactile["zones"]) == set(dexterous.TOUCH)
    layout = json.loads(str(data["layout_json"]))
    assert layout["dex_object"]["shape"] == "block"
