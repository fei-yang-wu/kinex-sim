"""Contract checks for the asynchronous client. No robot, simulator rollout or model."""
from types import SimpleNamespace
from threading import Event

import numpy as np
import pytest

from kinex_sim_g1_newton import agent_actions as actions


def setup_skills(monkeypatch, ask):
    records = []
    sensor = SimpleNamespace(sim=SimpleNamespace(steps=0))
    pose = np.array([0., 0., .77, 0.])
    ctx = SimpleNamespace(env=SimpleNamespace(pose=lambda: pose, tactile=lambda: {"opposed_contact": True}),
                          set_phase=lambda phase: None)
    client = SimpleNamespace(inference=SimpleNamespace(ask=ask), ask=ask, revision=1, log=lambda event, **kw: records.append(dict(event=event, **kw)))
    skills = actions.Skills(ctx, sensor, "Pick up the red cylinder", client)
    monkeypatch.setattr(actions.T, "_face", lambda ctx, frame, xyz: 0.)
    skills.pad({"centre": [3., 0., .8], "pixels": 45}, None)
    assert records[0]["tick"] == 0
    monkeypatch.setattr(skills, "ground", lambda: dict(base_xy_m=skills.xy().tolist()))
    monkeypatch.setattr(skills.grid, "add", lambda *args: None)
    monkeypatch.setattr(actions.P, "corridor_blocked", lambda *args, **kw: None)
    def hold(ctx, seconds):
        for _ in range(round(seconds * 50)):
            sensor.sim.steps += 1
            if ctx.on_tick:
                ctx.on_tick()

    monkeypatch.setattr(actions.motion, "stand_hold", hold)
    monkeypatch.setattr(actions.M, "walk_to", lambda *args, **kw: pytest.fail("bypassed planner"))
    return skills, pose, records


def response(revision, gait):
    return dict(allowed=True, plan=dict(selected="route", revision=revision, context=dict(scene_revision=revision)),
                command={"gait": gait, "end_xy_m": [.5, 0.]} if gait else None)


@pytest.mark.parametrize("review", ["pending", "hold", "continue"])
def test_track_replans_before_agent_reply(monkeypatch, review):
    started, release, complete = Event(), Event(), Event()
    plans = []

    def ask(stage, **req):
        assert req["graph_revision"] == 1
        if stage == "base_plan":
            plans.append(req["pad_revision"])
            return response(len(plans), "forward" if len(plans) == 1 else "left")
        if stage == "track":
            return dict(status="candidate" if req["tick"] == 10 else "confirmed")
        if stage == "base_cancel":
            return dict(event="cancelled")
        if stage == "publish_track":
            assert req["new_revision"] == 3
            return dict(allowed=True, belief_revision=6)
        assert stage == "base_feedback"
        return dict(allowed=True, feedback=dict(event="reached"))

    def infer(**req):
        assert req["observation"]["walk_in_flight"]
        started.set()
        assert release.wait(3)
        complete.set()
        action = "hold" if review == "hold" else "approach"
        return dict(allowed=True, decision=dict(remaining_subgoals=[action], pad_revision=1))

    skills, pose, log = setup_skills(monkeypatch, ask)
    skills.client.inference.ask = infer
    monkeypatch.setattr(skills, "view", lambda: (dict(centre=[3., .4, .8], pixels=120), None))

    def drive(ctx, command):
        if command["gait"] == "forward":
            for tick in range(1, 26):
                skills.sense.sim.steps = tick
                ctx.on_tick()
            pytest.fail("old prefix continued")
        assert started.wait(1) and not release.is_set()
        assert skills.tick() == 25 and skills.target == 3
        assert any(r["event"] == "local_replan" for r in log)
        if review != "pending":
            release.set()
            assert complete.wait(1)
            for tick in range(26, 30):
                skills.sense.sim.steps = tick
                ctx.on_tick()
                Event().wait(.002)
        pose[:2] = skills.stand_off(3)

    monkeypatch.setattr(actions.motion, "base_prefix", drive)
    try:
        outcome = skills.approach(1)
        assert (outcome == "hold") if review == "hold" else outcome.startswith("stand-off reached")
        assert plans == [1, 3] and skills.target == 3 and skills.client.revision == 1
    finally:
        release.set()
        skills.inference_pool.shutdown()


def test_feedback_replans_without_another_model_call(monkeypatch):
    starts = []

    def ask(stage, **request):
        if stage == "base_feedback":
            assert request["xy_m"] == list(pose[:2])
            return dict(allowed=True, feedback=dict(event="deviated"))
        assert stage == "base_plan"
        starts.append(request["ground"]["base_xy_m"])
        return response(1, "forward") if len(starts) == 1 else dict(allowed=False)

    skills, pose, _ = setup_skills(monkeypatch, ask)
    def partial_motion(ctx, command):
        pose[0] = .31

    monkeypatch.setattr(actions.motion, "base_prefix", partial_motion)
    assert skills.approach(1) == "hold"
    assert starts == [[0., 0.], [.31, 0.]]
    assert skills.ctx.on_tick is None and not skills.approached


def test_contact_loss_cancels_the_active_plan(monkeypatch):
    stages = []

    def ask(stage, **request):
        stages.append(stage)
        if stage == "base_plan":
            return response(1, "forward")
        assert stage == "base_cancel" and request["reason"] == "contact lost"
        return dict(event="cancelled")

    skills, _, _ = setup_skills(monkeypatch, ask)

    def drive(ctx, command):
        ctx.env.tactile = lambda: {"opposed_contact": False}
        skills.sense.sim.steps = 5
        ctx.on_tick()
        pytest.fail("contact loss ignored")

    monkeypatch.setattr(actions.motion, "base_prefix", drive)
    assert skills.approach(1) == "hold"
    assert stages == ["base_plan", "base_cancel"] and skills.ctx.on_tick is None


def test_occupied_corridor_brakes_before_next_prefix(monkeypatch):
    def ask(stage, **request):
        if stage == "base_plan":
            return response(1, "forward")
        assert stage == "base_cancel" and request["reason"] == "obstacle"
        return dict(event="cancelled")

    skills, _, _ = setup_skills(monkeypatch, ask)
    monkeypatch.setattr(skills, "view", lambda: (None, None))
    monkeypatch.setattr(actions.P, "corridor_blocked", lambda *a, **kw: .5)

    def drive(ctx, command):
        skills.sense.sim.steps = 20
        ctx.on_tick()
        pytest.fail("obstacle ignored")

    monkeypatch.setattr(actions.motion, "base_prefix", drive)
    assert skills.approach(1) == "hold" and skills.ctx.on_tick is None


def test_stance_requires_entry_then_quiet_dwell_and_expires_on_drift():
    gate = actions.Stance([0., 0.], -np.pi)
    pose = lambda x: [x, 0., .78, np.pi - .02]
    for _ in range(10):
        assert not gate.sample(pose(.094))
    assert gate.sample(pose(.079))
    assert not gate.settled()
    for _ in range(5):
        gate.sample(pose(.094))
    assert not gate.settled()  # still drifting
    gate.sample(pose(.094))
    assert gate.settled()
    assert not gate.sample(pose(.106)) and not gate.settled()
    assert not gate.sample(pose(.09))
    assert not gate.sample([.02, 0., .78, np.pi - .1])


def test_approach_brakes_in_motion_and_confirms_after_settling(monkeypatch):
    def ask(stage, **request):
        if stage == "base_plan":
            return response(1, "forward")
        assert stage == "base_feedback"
        return dict(allowed=True, feedback=dict(event="reached"))

    skills, pose, records = setup_skills(monkeypatch, ask)
    def drive(ctx, command):
        pose[0] = 3. - actions.STAND_OFF_M - .07
        skills.sense.sim.steps = 1
        ctx.on_tick()
        pytest.fail("continued past the goal")

    monkeypatch.setattr(actions.motion, "base_prefix", drive)
    assert skills.approach(1).startswith("stand-off reached")
    assert [r["event"] for r in records if "stance" in r["event"]] == ["stance_brake", "stance_settled"]
    assert skills.ctx.on_tick is None
    pose[0] -= .10
    assert not skills.place(1)


def test_stalled_turn_returns_to_agent_without_twelve_retries(monkeypatch):
    def ask(stage, **request):
        if stage == "base_plan":
            r = response(1, "turn")
            r["command"]["yaw_rad"] = .6
            return r
        assert stage == "base_feedback"
        return dict(allowed=True, feedback=dict(event="deviated"))

    skills, _, records = setup_skills(monkeypatch, ask)
    monkeypatch.setattr(actions.motion, "base_prefix", lambda *args: None)
    assert skills.approach(1) == "stand-off missed"
    assert len([r for r in records if r["event"] == "base_command"]) == 2
    assert any(r["event"] == "turn_stalled" for r in records)


def test_cautious_forward_preserves_cadence_and_lateral_steps(monkeypatch):
    # No motion bank needed. Inspect the synthesized clip before conversion.
    player = SimpleNamespace(Clip=lambda frames, key: frames)
    monkeypatch.setattr(actions.motion, "load", lambda: (None, player, None, None))
    ctx = SimpleNamespace(lib={"idle": SimpleNamespace(z=[.8], joints=np.zeros((1, 2)))})
    clip = SimpleNamespace(n=4, dp=np.array([[1., 1.], [1., -1.], [1., 1.], [0., 0.]]),
                           joints=np.ones((4, 2)), z=np.full(4, .76), tilt=np.ones((4, 4)))
    frames = actions.motion.cautious_walk(ctx, clip)
    np.testing.assert_allclose(frames[:, 0], np.arange(4) * .34)
    np.testing.assert_allclose(frames[:, 1], [0, 1, 0, 1])
    np.testing.assert_allclose(frames[:, -2:], .55)
    assert frames is actions.motion.cautious_walk(ctx, clip)


def test_late_reply_does_not_delay_natural_arrival(monkeypatch):
    waiting, release = Event(), Event()

    def ask(stage, **req):
        if stage == "base_plan":
            return response(1, "forward") if req["pad_revision"] == 1 else response(2, "left")
        if stage == "track":
            return dict(status="candidate" if req["tick"] == 10 else "confirmed")
        if stage == "base_cancel":
            return dict(event="cancelled")
        if stage == "publish_track":
            return dict(allowed=True, belief_revision=2)
        if stage == "base_feedback":
            return dict(allowed=True, feedback=dict(event="reached"))
        assert stage == "decide"
        waiting.set()
        release.wait(3)
        return dict(allowed=False)

    skills, pose, events = setup_skills(monkeypatch, ask)
    monkeypatch.setattr(skills, "view", lambda: (dict(centre=[3., .4, .8], pixels=120), None))

    def drive(ctx, command):
        for i in range(skills.tick()+1, 27):
            skills.sense.sim.steps = i
            if i == 26:
                assert waiting.wait(1)
                pose[:2] = skills.stand_off(3)
            ctx.on_tick()

    monkeypatch.setattr(actions.motion, "base_prefix", drive)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            assert pool.submit(skills.approach, 1).result(timeout=1).startswith("stand-off reached")
            assert [r["event"] for r in events][-2:] == ["review_expired", "walk_end"]
        finally:
            release.set()
            skills.inference_pool.shutdown()


def test_compatible_forward_reservations_keep_gait_phase(monkeypatch):
    clip = SimpleNamespace(loop_point=lambda: (120, 30))
    state = SimpleNamespace(clip=clip, keep=np.ones(2))
    player = SimpleNamespace(s=state, index=73, switch=lambda *a, **k: pytest.fail("restarted gait"))
    pose = np.array([0., 0., 0.])
    ctx = SimpleNamespace(player=player, pose=lambda: pose.copy(), set_phase=lambda phase: None)
    ctx.tick = lambda cmd: pose.__setitem__(0, pose[0] + .01)
    monkeypatch.setattr(actions.motion, "short_gait", lambda *a: clip)
    monkeypatch.setattr(actions.motion, "load", lambda: (None, SimpleNamespace(wrap=lambda x: x,
                                                                          Command=dict), None, None))
    actions.motion.base_prefix(ctx, dict(gait="forward", yaw_rad=0., end_xy_m=[.45, 0.]))
    assert .41 < pose[0] < .45


@pytest.mark.parametrize("gait,sign", [("left", 1), ("right", -1)])
def test_side_translation_uses_clip_and_restores_player(monkeypatch, gait, sign):
    clip = SimpleNamespace(loop_point=lambda: (300, 0))
    keep = np.ones(2)
    state = SimpleNamespace(clip=clip, keep=keep)
    player = SimpleNamespace(s=state, index=5)
    pose = np.zeros(3)
    ctx = SimpleNamespace(player=player, pose=lambda: pose.copy(), set_phase=lambda phase: None)
    commands = []

    def tick(cmd):
        np.testing.assert_array_equal(state.keep, [0., 1.])
        assert not getattr(cmd, "lateral", 0)
        commands.append(cmd)
        pose[1] += sign * .004

    ctx.tick = tick
    monkeypatch.setattr(actions.motion, "short_gait", lambda ctx, family: {"walk": clip}[family])
    monkeypatch.setattr(actions.motion, "sidestep", lambda ctx, direction: {gait: clip}[direction])
    monkeypatch.setattr(actions.motion, "load", lambda: (None, SimpleNamespace(wrap=lambda x: x,
                                                                            Command=SimpleNamespace), None, None))
    actions.motion.base_prefix(ctx, dict(gait=gait, end_xy_m=[0., .5*sign], yaw_rad=0.))
    assert .465 <= sign * pose[1] <= .5
    assert commands
    assert state.keep is keep


def test_sidestep_mirror_phase_and_upper_body():
    from kinex_sim_g1_newton.sidestep import frames

    idle = np.arange(29) / 100.
    left, period = frames(idle, "left")
    right, other = frames(idle, "right")
    assert period == other == 64
    assert left[period, 1] > .2
    np.testing.assert_allclose(right[:, :7], left[:, :7] * [1, -1, 1, 1, -1, 1, -1])
    np.testing.assert_allclose(np.linalg.norm(left[:, 3:7], axis=1), 1.)
    upper = set(range(29))
    for col, sign in zip((0, 3, 6, 9, 13, 17), (1, -1, -1, 1, 1, -1)):
        upper.difference_update((col, col+1))
        np.testing.assert_allclose(right[:, 7+col:9+col], sign * left[:, [8+col, 7+col]])
    for q in (left, right):
        np.testing.assert_allclose(q[period:, 2:], q[:-period, 2:])
        np.testing.assert_allclose(q[:, 7:][:, sorted(upper)], np.tile(idle[sorted(upper)], (len(q), 1)))
    with pytest.raises(ValueError):
        frames(idle, "forward")


@pytest.mark.parametrize("support,retained,offset,expected", [
    (True, True, 0., True), (False, True, 0., False), (True, False, 0., False), (True, True, .08, False),
])
def test_release_requires_measured_support_and_contact(monkeypatch, support, retained, offset, expected):
    skills, pose, events = setup_skills(monkeypatch, lambda **kw: None)
    skills.approached = skills.held = True
    skills.target = 1
    pose[:2] = skills.stand_off(1)
    skills.item = {"size_m": [.07, .07]}
    skills.sense.frame = lambda: object()
    skills.visual = SimpleNamespace(destination=lambda *a, **kw: {"centre": [3., 0., .8], "size_m": [.20, .20]},
                                    support=lambda *a: dict(verified=support))
    def lower(ctx, goal, release_check, **kwargs):
        ctx.env.tactile = lambda: dict(opposed_contact=retained)
        return dict(success=release_check([3., 0., .86 + offset], [3., 0., .86]))
    monkeypatch.setattr(actions.M, "place", lower)
    assert skills.place(1) is expected
    assert events[-1]["event"] == "release_check" and events[-1]["allowed"] is expected
    skills.inference_pool.shutdown()
