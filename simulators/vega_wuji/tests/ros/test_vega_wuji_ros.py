"""vega_wuji on actual ROS 2 graphs (leased domains): the vega, camera_head, camera_chest and world devices,
/vega/stop preemption into a measured-joint hold, and the seed-1000 unseen_eval world.

The worker runs Newton and ovrtx in the ImitationLab Isaac Lab 3.0 environment; a graph's first frames
compile RTX shaders, so startup allows several minutes. One graph runs at a time (one GPU)."""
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

STARTUP_S = 420.
SIZES = {"camera_head": (640, 360), "camera_chest": (424, 240)}
FX = {"camera_head": 266.8597, "camera_chest": 148.1877}
STOP_WALL_S = .5
FORBIDDEN = ("shear", "tangential", "friction", "object", "collider", "geom", "label", "slot", "scene_state")


class Run(Graph):
    def __init__(self, tmp_path, task="vega_wuji/press-button", seed=0, **options):
        self.extra = [f"task:={task}", f"seed:={seed}"]
        super().__init__(tmp_path, backend="vega_wuji", startup_s=STARTUP_S, **options)
        self.robot = self.node.create_client(Query, "vega/robot_state")
        self.judge = self.node.create_client(Query, "world/judge")
        self.metrics = self.node.create_client(Query, "world/scene_eval_metrics")
        self.vega_stop = self.node.create_client(Trigger, "vega/stop")
        self.action = ActionClient(self.node, Json, "vega/execute_skill")
        self.until(lambda: self.action.server_is_ready() and all(
            c.service_is_ready() for c in (self.robot, self.judge, self.metrics, self.vega_stop)), 30.)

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
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from walk(item, f"{path}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from walk(item, path)


def no_privileged_or_shear(state):
    last = [k.lower().rsplit("/", 1)[-1] for k in walk(state)]
    assert not [k for k in last if k in ("ft", "ft_n") or any(w in k for w in FORBIDDEN)], last


def test_doctor():
    report = cli("doctor", "vega_wuji", "--json")
    assert report["ready"] and not report["issues"], report


def test_realtime_devices_topics_services_actions_and_stop(tmp_path):
    """vega, camera_head, camera_chest and world on a realtime graph; then /vega/stop during the task skill."""
    graph = Run(tmp_path, mode="realtime")
    try:
        joints = []
        graph.node.create_subscription(JointState, "vega/joint_state", joints.append, STREAM_QOS)
        graph.until(lambda: len(joints) >= 5, 60.)
        assert len(joints[-1].name) == 54 and len(joints[-1].position) == 54
        assert joints[-1].name[0] == "L_arm_j1" and joints[-1].name[27] == "R_arm_j1"
        for camera, (w, h) in SIZES.items():
            image, depth = graph.frame(camera, depth=True, timeout=180.)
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
        state = graph.query(graph.robot)
        assert len(state["position_rad"]) == 54 and set(state["cameras"]) >= set(SIZES)
        assert state["tactile"]["shape"] == [2, 16] and len(state["tactile"]["normal_N"]) == 2
        no_privileged_or_shear(state)
        assert graph.now().time_s > 0.
        verdict = graph.query(graph.judge)
        assert verdict["sim_only"] and not verdict["fell"]
        handle = graph.goal(skill="hold", seconds=.5)
        status, success, message = ended(graph, handle)
        assert success, message
        handle = graph.goal(skill="press_button")
        graph.until(lambda: graph.query(graph.robot)["phase"] in ("reach_pose", "bimanual_coord"), 120.)
        graph.spin(1.)
        before = graph.now().time_s
        t0 = time.perf_counter()
        assert graph.call(graph.vega_stop, Trigger.Request()).success
        reply_s = time.perf_counter() - t0
        state = graph.query(graph.robot)
        assert state["phase"] == "stopped hold" and state["stopped"] and state["generation"] == 1
        assert not ended(graph, handle)[1]
        print(f"\nvega/stop realtime: reply {reply_s * 1e3:.1f} ms wall, world advanced {state['time_s'] - before:.3f} s")
        assert reply_s < STOP_WALL_S
        graph.spin(2.)
        later = graph.query(graph.robot)
        drift = max(abs(a - b) for a, b in zip(later["position_rad"][:7], state["position_rad"][:7]))
        # Stopped mid-motion: the hold latches the measured joints and absorbs the arm's velocity (mrad).
        assert later["phase"] == "stopped hold" and drift < 2e-2, drift
    finally:
        graph.close()


def test_stepped_stop_is_immediate_and_holds(tmp_path):
    """In stepped mode the stop takes effect with no world time passing."""
    graph = Run(tmp_path, task="vega_wuji/shake-container", mode="stepped")
    try:
        handle = graph.goal(skill="shake_container")
        start = graph.now().time_s
        while graph.query(graph.robot)["phase"] in ("idle", "look", "plan", "pre_grasp"):
            assert graph.wait(.5, timeout=120.).success
            assert graph.now().time_s - start < 30.
        assert graph.wait(1., timeout=120.).success
        moving = graph.query(graph.robot)
        assert moving["generation"] == 0 and not moving["stopped"]
        before = graph.now().time_s
        t0 = time.perf_counter()
        assert graph.call(graph.vega_stop, Trigger.Request()).success
        reply_s = time.perf_counter() - t0
        state = graph.query(graph.robot)
        assert state["phase"] == "stopped hold" and graph.now().time_s == before
        assert state["generation"] == 1 and state["stopped"]
        assert not ended(graph, handle)[1]
        print(f"\nvega/stop stepped: reply {reply_s * 1e3:.1f} ms wall, 0 world ticks")
        assert reply_s < STOP_WALL_S
        assert graph.wait(2.).success
        later = graph.query(graph.robot)
        drift = max(abs(a - b) for a, b in zip(later["position_rad"], state["position_rad"]))
        assert later["phase"] == "stopped hold" and drift < 2e-2, drift
    finally:
        graph.close()


def test_stepped_unseen_seed_1000_press_button_from_onboard_perception(tmp_path):
    """The seed-1000 unseen_eval layout is the generator's (and differs from seed 1001); the task skill
    runs from head RGB-D, encoders and tactile only; robot_state has no privileged keys."""
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from kinex_sim_vega_wuji import worlds

    graph = Run(tmp_path, seed=1000, mode="stepped")
    try:
        metrics = graph.query(graph.metrics)
        assert metrics["sim_only"] and metrics["task"] == "press_button" and metrics["split"] == "unseen_eval"
        world = worlds.generate("press_button", 1000)
        other = worlds.generate("press_button", 1001)
        assert metrics["world"]["clip"] == world["clip"] and metrics["world"]["tabletop"] == world["tabletop"]
        assert metrics["world"]["offset"] == pytest.approx(world["offset"])
        assert metrics["world"]["offset"] != pytest.approx(other["offset"])
        no_privileged_or_shear(graph.query(graph.robot))
        handle = graph.goal(skill="press_button")
        start = graph.now().time_s
        while True:
            waited = graph.wait(None, goals=[handle], limit=2., timeout=120.)
            assert waited.success, waited
            if all(waited.finished):
                break
            assert waited.time_s - start < 120., "the task program did not end in 120 s of world time"
        status, success, message = ended(graph, handle)
        verdict = graph.query(graph.judge)
        print(f"\nseed 1000 press_button: {message[:300]} judge passed={verdict['passed']} "
              f"peak={verdict['peak_robot_object_N']:.2f} N")
        assert verdict["sim_only"] and verdict["split"] == "unseen_eval" and not verdict["fell"]
        # The outcome is the offline judge's; the goal's own success is the executor's self-report (its
        # 2.5 N click detector), printed above.
        assert status is not None and verdict["passed"], verdict
    finally:
        graph.close()
