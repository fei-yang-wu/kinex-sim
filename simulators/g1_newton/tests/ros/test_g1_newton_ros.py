"""g1_newton on actual ROS 2 graphs (leased domains): every device's topics, services and actions, the
/g1/stop latency into a standing hold, and a perception-driven task on an unseen evaluation seed.

The worker runs Newton and ovrtx in the ImitationLab Isaac Lab 3.0 environment; a graph's first frames
compile RTX shaders, so startup allows several minutes."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from custom_interfaces.action import Json
from custom_interfaces.srv import Json as Query
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, JointState
from std_srvs.srv import Trigger

from kinex_sim_runtime.devices import STREAM_QOS
from tests.ros.support import Graph, ended, execute

STARTUP_S = 300.
SIZES = {"camera_head": (640, 400), "camera_chest": (424, 240)}
FX = {"camera_head": 296.51219, "camera_chest": 216.486}
STOP_WALL_S = .5          # /g1/stop reply, wall time
SHEAR_WORDS = ("shear", "tangential", "friction")   # and the exact key "ft"


class Run(Graph):
    """A g1_newton graph on a chosen task and seed (the shared Graph launches the backend's default task)."""

    def __init__(self, tmp_path, task="g1_newton/pick-place-local", seed=0, **options):
        self.extra = [f"task:={task}", f"seed:={seed}"]
        super().__init__(tmp_path, backend="g1_newton", startup_s=STARTUP_S, **options)
        self.robot = self.node.create_client(Query, "g1/robot_state")
        self.judge = self.node.create_client(Query, "world/judge")
        self.metrics = self.node.create_client(Query, "world/scene_eval_metrics")
        self.g1_stop = self.node.create_client(Trigger, "g1/stop")
        self.action = ActionClient(self.node, Json, "g1/execute_skill")
        self.until(lambda: self.action.server_is_ready() and all(
            c.service_is_ready() for c in (self.robot, self.judge, self.metrics, self.g1_stop)), 30.)

    def start(self, argv):
        if argv[:2] == ["ros2", "launch"]:
            argv = [*argv, *self.extra]
        return super().start(argv)

    def query(self, client):
        reply = self.call(client, Query.Request(), 60.)
        assert reply.success, reply.message
        return json.loads(reply.response)

    def goal(self, **request):
        return execute(self, self.action, Json.Goal(request=json.dumps(request)))


def cli(*args):
    return json.loads(subprocess.check_output(["kinex-sim", *args], text=True, timeout=120))


def walk(value, path=""):
    """Every key path of a nested JSON value."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from walk(item, f"{path}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from walk(item, path)


def no_privileged_or_shear(state):
    keys = [k.lower() for k in walk(state)]
    last = [k.rsplit("/", 1)[-1] for k in keys]
    assert not [k for k in last if k in ("ft", "ft_n") or any(s in k for s in SHEAR_WORDS)], keys
    assert not [k for k in keys if "object" in k or "scene_state" in k], keys


def test_doctor():
    report = cli("doctor", "g1_newton", "--json")
    assert report["ready"] and not report["issues"]


def test_realtime_devices_topics_services_actions_and_stop(tmp_path):
    """camera_head, camera_chest, g1 and world on a realtime graph; then /g1/stop during the task skill."""
    graph = Run(tmp_path, mode="realtime")
    try:
        # g1: joint_state stream.
        joints = []
        graph.node.create_subscription(JointState, "g1/joint_state", joints.append, STREAM_QOS)
        graph.until(lambda: len(joints) >= 5, 60.)
        assert len(joints[-1].name) == 29 and len(joints[-1].position) == 29
        # cameras: synchronized RGB-D at the device sizes and the profile intrinsics.
        for camera, (w, h) in SIZES.items():
            image, depth = graph.frame(camera, depth=True, timeout=120.)
            assert (image.width, image.height) == (w, h) == (depth.width, depth.height)
            assert image.encoding == "rgb8" and depth.encoding == "16UC1"
            infos = []
            subscription = graph.node.create_subscription(CameraInfo, f"{camera}/camera_info", infos.append,
                                                          STREAM_QOS)
            graph.until(lambda: infos, 30.)
            graph.node.destroy_subscription(subscription)
            assert (infos[0].width, infos[0].height) == (w, h)
            assert infos[0].k[0] == pytest.approx(FX[camera], abs=1e-2)
            assert infos[0].k[2] == pytest.approx((w - 1) / 2)
        # g1/robot_state: optical camera FK and a normal-force-only tactile packet.
        state = graph.query(graph.robot)
        assert state["pelvis"]["position_m"][2] > .6 and len(state["position_rad"]) == 29
        assert set(state["cameras"]) >= set(SIZES)
        assert set(state["tactile"]["zones"]) == {"thumb", "index", "middle", "ring", "pinky", "palm"}
        no_privileged_or_shear(state)
        # world: clock, judge (simulation-only evaluator).
        assert graph.now().time_s > 0.
        verdict = graph.query(graph.judge)
        assert verdict["sim_only"] and verdict["falls"] == 0
        # g1/execute_skill: a primitive goal to completion.
        handle = graph.goal(skill="stand", seconds=.5)
        status, success, message = ended(graph, handle)
        assert success, message
        # /g1/stop while the task program runs: a reply within STOP_WALL_S, the goal aborts, a standing hold.
        handle = graph.goal(skill="pick_place_local")
        graph.until(lambda: graph.query(graph.robot)["phase"] not in ("idle", "stand hold"), 60.)
        graph.spin(2.)
        before = graph.now().time_s
        t0 = time.perf_counter()
        assert graph.call(graph.g1_stop, Trigger.Request()).success
        reply_s = time.perf_counter() - t0
        state = graph.query(graph.robot)
        hold_s = time.perf_counter() - t0
        assert state["phase"] == "stand hold"
        status, success, _ = ended(graph, handle)
        assert not success
        print(f"\ng1/stop realtime: reply {reply_s * 1e3:.1f} ms wall, stand hold seen {hold_s * 1e3:.1f} ms wall, "
              f"world advanced {state['time_s'] - before:.3f} s")
        assert reply_s < STOP_WALL_S
        graph.spin(2.)
        state = graph.query(graph.robot)
        assert state["phase"] == "stand hold" and state["pelvis"]["position_m"][2] > .6
        assert graph.query(graph.judge)["falls"] == 0
    finally:
        graph.close()


def test_stepped_stop_is_immediate_and_holds(tmp_path):
    """In stepped mode the stop takes effect with no world time passing."""
    graph = Run(tmp_path, mode="stepped")
    try:
        handle = graph.goal(skill="walk_to", xy=[0., 0.])
        assert graph.wait(1.5, timeout=60.).success
        moving = graph.query(graph.robot)
        assert moving["phase"] == "walk_to" and moving["generation"] == 0 and not moving["stopped"]
        before = graph.now().time_s
        t0 = time.perf_counter()
        assert graph.call(graph.g1_stop, Trigger.Request()).success
        reply_s = time.perf_counter() - t0
        state = graph.query(graph.robot)
        assert state["phase"] == "stand hold" and graph.now().time_s == before
        assert state["generation"] == 1 and state["stopped"]
        assert not ended(graph, handle)[1]
        print(f"\ng1/stop stepped: reply {reply_s * 1e3:.1f} ms wall, 0 world ticks")
        assert reply_s < STOP_WALL_S
        assert graph.wait(2.).success
        state = graph.query(graph.robot)
        assert state["phase"] == "stand hold" and state["pelvis"]["position_m"][2] > .6
        assert graph.query(graph.judge)["falls"] == 0
    finally:
        graph.close()


def test_stepped_unseen_seed_1000_task_from_onboard_perception(tmp_path):
    """The task skill on the evaluation split, driven from head RGB-D, camera FK and tactile only."""
    graph = Run(tmp_path, seed=1000, mode="stepped")
    try:
        handle = graph.goal(skill="pick_place_local")
        start = graph.now().time_s
        while True:     # 2 s of world time per wait call: one call must return within its wall timeout
            waited = graph.wait(None, goals=[handle], limit=2., timeout=120.)
            assert waited.success, waited
            if all(waited.finished):
                break
            assert waited.time_s - start < 300., "the task program did not end in 300 s of world time"
        status, success, message = ended(graph, handle)
        verdict = graph.query(graph.judge)
        print(f"\nseed 1000: {message[:200]} judge {verdict}")
        assert success and verdict["passed"] and verdict["split"] == "eval", verdict
        assert verdict["falls"] == 0 and verdict["upright_cos"] > .95
    finally:
        graph.close()


def test_stepped_wave2_drawer_task_seed_1000_layout_metrics_and_stop(tmp_path):
    """A Wave 2 task over ROS: the seed-1000 world is the one the generator gives (and differs from seed 1001),
    robot_state carries both hands' normal-force tactile and no privileged state, scene_eval_metrics is
    served, and /g1/stop mid-motion bumps the generation and holds."""
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from kinex_sim_g1_newton import procedural

    def digest(world):
        return hashlib.sha256(json.dumps(world, sort_keys=True).encode()).hexdigest()[:16]

    graph = Run(tmp_path, task="g1_newton/drawer-open-pick", seed=1000, mode="stepped")
    try:
        metrics = graph.query(graph.metrics)
        assert metrics["sim_only"] and metrics["task"] == "drawer_open_pick" and metrics["split"] == "eval"
        assert metrics["world_digest"] == digest(procedural.generate("drawer_open_pick", 1000))
        assert metrics["world_digest"] != digest(procedural.generate("drawer_open_pick", 1001))
        state = graph.query(graph.robot)
        no_privileged_or_shear(state)
        assert not [k for k in walk(state) if any(w in k.lower() for w in ("drawer", "prop", "button", "event"))]
        assert state["tactile"]["side"] == "right" and state["tactile_left"]["side"] == "left"
        handle = graph.goal(skill="drawer_open_pick")
        start = graph.now().time_s
        while graph.query(graph.robot)["phase"] in ("idle", "look"):
            assert graph.wait(1., timeout=120.).success
            assert graph.now().time_s - start < 60.
        assert graph.wait(1., timeout=120.).success
        before = graph.now().time_s
        t0 = time.perf_counter()
        assert graph.call(graph.g1_stop, Trigger.Request()).success
        reply_s = time.perf_counter() - t0
        state = graph.query(graph.robot)
        print(f"\ng1/stop drawer task: phase before stop moved on, reply {reply_s * 1e3:.1f} ms wall, generation "
              f"{state['generation']}")
        assert state["phase"] == "stand hold" and state["stopped"] and state["generation"] == 1
        assert graph.now().time_s == before and not ended(graph, handle)[1]
        assert graph.wait(2.).success
        assert graph.query(graph.metrics)["falls"] == 0
    finally:
        graph.close()
