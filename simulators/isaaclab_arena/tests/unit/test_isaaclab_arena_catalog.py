from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim.catalog import resolve
from kinex_sim_isaaclab_arena import assets, worker
from kinex_sim_isaaclab_arena.skills import Skills, sequence


def test_arena_catalog():
    _, config, entry = resolve(assets.TASK)
    assert entry["native_task"] == "galileo_g1_locomanip_pick_and_place"
    assert entry["max_steps"] == 30 * 50
    assert config["devices"] == {"g1": "joint", "camera_head": "rgbd"}
    assert config["environment"] == "halo" and config["source_mode"] == "local"


def test_worker_environment(monkeypatch):
    for key in ("ROS_DOMAIN_ID", "AMENT_PREFIX_PATH", "PIXI_ENVIRONMENT_NAME", "PYTHONPATH", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(key, "ros-test")
    python, env = worker.native_environment()
    assert python.endswith("third_party/isaaclab_arena/.pixi/envs/default/bin/python")
    assert "ros-test" not in env.values()
    assert env["PATH"].split(":")[0] == str(assets.PYTHON.parent)
    assert "/.pixi/" not in env["PATH"].partition(":")[2]


@pytest.mark.parametrize("item", [
    {"skill": "set_posture", "level": 1.1}, {"skill": "turn_in_place", "yaw_rad": np.nan},
    {"skill": "follow_path", "points": [[.1, np.inf]]}, {"skill": "walk_forward", "object_pose": []},
    {"skill": "set_hands", "upper": [3.] * 8}, {"skill": "sidestep", "side": "up"},
    {"skill": "stand_hold", "seconds": -.1},
])
def test_reject_invalid_sequence(item):
    with pytest.raises(ValueError):
        sequence({"sequence": [{"skill": "stand_hold", "seconds": .4}, {"seconds": 1, **item}]}, None)


@pytest.fixture
def rig():
    plans = []

    def command(op, args):
        if op == "set_plan":
            plans.append(args)
        else:
            assert op == "queue_skill"
            take.queue.append(SimpleNamespace(skill=SimpleNamespace(id=args["skill"])))
        return {"status": "accepted"}

    take = SimpleNamespace(command=command, queue=[], current=SimpleNamespace(skill=SimpleNamespace(id="idle")),
                           blend=None, heading_deg=0., posture=0., tick=0, amp_target=np.zeros(16),
                           calls=[], spec=SimpleNamespace(max_calls_per_s=10))
    odom = SimpleNamespace(velocity=np.array([.4, 0., 0.]), tilt=0., history=[None]*10,
                           yaw=0., xyz=np.zeros(3))
    skills = Skills(SimpleNamespace(take=take, odom=odom, sensors=SimpleNamespace(gyro=np.zeros(3))),
                    np.zeros(24), np.tile([-1., 1.], (24, 1)))
    return skills, plans


def test_squat_waits_for_continuous_settling(rig):
    skills, plans = rig
    odom = skills.odom
    skills.start({"skill": "set_posture", "seconds": .8, "level": .5})
    for i in range(40):
        if i == 10:
            odom.velocity[:] = 0
            odom.tilt = .3
        if i == 20:
            odom.tilt = .05
        skills.tick()
    assert not np.any([p["posture"] for p in plans[:3]])
    np.testing.assert_allclose(plans[3]["posture"], np.arange(1, 11) * .02)


def test_path_fallback_reports_remaining_distance(rig):
    skills, plans = rig

    def unavailable(*args):
        raise RuntimeError("CUDA unavailable")

    skills.steering = SimpleNamespace(solve=unavailable)
    skills.start({"skill": "follow_path", "seconds": .2, "points": [[0., .4]]})
    skills.tick()
    assert skills.fallback == "CUDA unavailable" and not skills.solves
    assert [item.skill.id for item in skills.take.queue] == ["walk_in", "walk"]
    assert np.all(np.diff(plans[0]["heading_deg"]) > 0)
    assert skills.phase_result(10)["next_distance_m"] == .4
    skills.odom.xyz[1] = .35
    assert skills.phase_result(10)["waypoints_remaining"] == 0


@pytest.mark.parametrize("skill,extra,expected", [
    ("walk_backward", {}, [-.18, 0.]),
    ("sidestep", {"side": "right"}, [0., -.18]),
    ("sidestep", {"side": "left"}, [0., .18]),
])
def test_strafing_uses_body_axes_and_fixed_heading(rig, skill, extra, expected):
    skills, plans = rig

    def solve(history, take, delta, facing, speed, turn):
        np.testing.assert_allclose(delta, expected, atol=1e-10)
        assert facing == 0 and speed == .18 and not turn
        return np.ones(8), np.zeros(10)

    skills.steering = SimpleNamespace(solve=solve)
    skills.odom.yaw = np.pi / 2
    skills.start({"skill": skill, "seconds": 1., **extra})
    skills.tick()
    assert skills.solves == 1 and not skills.take.queue
    assert np.all(plans[0]["amplitudes"][:, :8] == 1)


def test_upper_overlay_survives_gait_and_stop_releases_locomotion(rig):
    skills, plans = rig
    skills.start({"sequence": [
        {"skill": "set_hands", "seconds": .2, "upper": [.3] * 8, "fingers_rad": [.2] * 24},
        {"skill": "walk_forward", "seconds": 1.},
    ]})
    for _ in range(11):
        skills.tick()
    assert skills.phase == "walk_forward"
    assert np.all(plans[-1]["amplitudes"][:, 8:] == .3) and np.all(skills.fingers == .2)
    skills.take.amp_target[:] = .3
    skills.idle()
    assert not skills.take.queue and not skills.remaining and not skills.pending
    assert not skills.take.amp_target[:8].any() and np.all(skills.take.amp_target[8:] == .3)


def test_stop_can_still_queue_idle_at_rate_limit(rig):
    skills, _ = rig
    skills.take.current.skill.id = "walk"
    skills.take.calls = [0] * 9
    skills.start({"skill": "walk_forward", "seconds": 1.})
    with pytest.raises(ValueError, match="too many"):
        skills.tick()
    skills.idle()
    assert skills.take.queue[0].skill.id == "idle"
