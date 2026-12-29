"""Actual managed CLI and ROS 2 graphs on leased simulation domains."""
import json
from pathlib import Path
import subprocess
import time

import pytest
from custom_interfaces.action import Json
from custom_interfaces.srv import Json as Query
from rclpy.action import ActionClient
from std_srvs.srv import Trigger
import yaml

from tests.ros.support import Graph, ended, execute


def cli(*args):
    return json.loads(subprocess.check_output(["kinex-sim", *args], text=True, timeout=120))


def test_doctor():
    report = cli("doctor", "halo", "--json")
    assert report["ready"] and not report["issues"]


def test_detached_door_export_and_strict_judge(tmp_path):
    run = cli("launch", "halo/door", "--execution-mode", "stepped", "--detach", "--json")
    key = run["id"]
    try:
        export = cli("setup", "halo/door", "--directory", str(tmp_path), "--domain-id", str(run["domain_id"]), "--json")
        assert export["robot"] == "halo/g1"
        workspace = Path(export["workspace"])
        assert yaml.safe_load((workspace / "workspace.yaml").read_text())["identity"]["kind"] == "humanoid"
        for name in ("world", "g1"):
            profile = yaml.safe_load((workspace / "devices" / name / "profile.yaml").read_text())
            assert profile["loaded"] and profile["runtime"]["domain_id"] == run["domain_id"]
        assert profile["operations"]["execute_skill"]["type"] == "custom_interfaces/action/Json"
        assert (workspace / "devices/g1/g1.urdf").is_file()
        assert cli("judge", key, "--json")["state"] == "pending"
        report = cli("exec", key, "--", "python", "-m", "kinex_sim_halo.demos.control")
        assert report["start"]["position_m"][0] < 4.6 and report["end"]["position_m"][0] > 5.2
        record, = cli("judge", key, "--json")["episodes"]
        assert record["success"] and record["passed"] and report["judge"]["passed"]
        assert record["falls"] == 0 and record["door_or_wall_contact_max_N"] < 1.
        assert record["step"] * .02 == pytest.approx(report["time_s"])
    finally:
        assert not cli("stop", key, "--json")["running"]


def test_stepped_five_finger_pick_place():
    run = cli("launch", "halo/dex-pick-place", "--seed", "0", "--execution-mode", "stepped", "--detach", "--json")
    key = run["id"]
    try:
        report = cli("exec", key, "--", "python", "-m", "kinex_sim_halo.demos.control")
        assert report["action_success"] and report["judge"]["passed"]
        record, = cli("judge", key, "--json")["episodes"]
        assert record["success"] and record["passed"] and record["falls"] == 0
        assert record["lifted"] and record["placed_on_target"] and not record["dropped"]
        assert record["target_error_m"] <= .10 and record["airborne_opposed_s"] >= .2
        assert record["max_thumb_N"] > .4 and record["max_fingers_N"] > .4 and record["obj_shape"] == "cylinder"
    finally:
        assert not cli("stop", key, "--json")["running"]


@pytest.mark.parametrize("mode", ["stepped", "realtime"])
def test_world_stop_and_reset(tmp_path, mode):
    graph = Graph(tmp_path, backend="halo", mode=mode)
    try:
        action = ActionClient(graph.node, Json, "g1/execute_skill")
        stop = graph.node.create_client(Trigger, "g1/stop")
        reset = graph.node.create_client(Trigger, "world/reset")
        robot = graph.node.create_client(Query, "g1/robot_state")
        graph.until(lambda: action.server_is_ready() and all(c.service_is_ready() for c in (stop, reset, robot)))
        handle = execute(graph, action, Json.Goal(request='{"skill":"door"}'))
        assert graph.wait(1.).success
        assert not graph.call(reset, Trigger.Request()).success
        before = graph.now().time_s
        assert graph.call(stop, Trigger.Request()).success
        assert not ended(graph, handle)[1]
        if mode == "stepped":
            assert graph.now().time_s == before
        assert graph.wait(1.).success
        state = json.loads(graph.call(robot, Query.Request()).response)
        assert state["phase"] == "idle" and state["pelvis"]["position_m"][2] > .62
        assert graph.call(reset, Trigger.Request()).success
        assert graph.now().time_s < .5
    finally:
        graph.close()


def test_realtime_spectator_recording(tmp_path):
    directory = tmp_path / "rec"
    run = cli("launch", "halo/door", "--execution-mode", "realtime", "--record", str(directory),
              "--record-rate", "10", "--record-size", "640x360", "--record-views", "third_person",
              "--detach", "--json")
    try:
        journal = directory / "third_person.frames.jsonl"
        deadline = time.monotonic() + 15
        while not journal.exists() or len(journal.read_text().splitlines()) < 3:
            assert time.monotonic() < deadline, "no live spectator frames"
            time.sleep(.1)
    finally:
        assert not cli("stop", run["id"], "--json")["running"]
    video = directory / "third_person.mp4"
    assert video.stat().st_size > 0 and not (directory / "overview.mp4").exists()
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                     "-show_entries", "stream=width,height,nb_read_frames", "-of", "json", str(video)],
                                    text=True, timeout=15)
    stream, = json.loads(probe)["streams"]
    assert (stream["width"], stream["height"]) == (640, 360)
    assert int(stream["nb_read_frames"]) >= 3


def test_realtime_local_rgbd_and_place():
    import rclpy
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from sensor_msgs.msg import CameraInfo, Image
    from kinex_sim_runtime.devices import FRAME_QOS, STREAM_QOS

    run = cli("launch", "halo/pick-place-local", "--seed", "0", "--execution-mode", "realtime", "--detach", "--json")
    context, node = Context(), None
    try:
        rclpy.init(context=context, domain_id=run["domain_id"])
        node = Node("halo_camera_check", context=context)
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        received = {}
        for topic in ("image", "depth", "camera_info"):
            info = topic == "camera_info"
            node.create_subscription(CameraInfo if info else Image, "/camera_head/" + topic,
                                     lambda msg, key=topic: received.update({key: msg}),
                                     STREAM_QOS if info else FRAME_QOS)
        deadline = time.monotonic() + 15
        while (len(received) != 3 or received["image"].header.stamp != received["depth"].header.stamp):
            assert time.monotonic() < deadline, "missing synchronized head RGB-D"
            executor.spin_once(timeout_sec=.1)
        assert all((msg.width, msg.height) == (640, 400) for msg in received.values())
        assert received["camera_info"].k[0] == pytest.approx(296.51219)
        assert received["image"].encoding == "rgb8" and any(received["image"].data)
        assert received["depth"].encoding == "16UC1" and any(received["depth"].data)
        action = ActionClient(node, Json, "/g1/execute_skill")
        assert action.wait_for_server(timeout_sec=10.)
        sent = action.send_goal_async(Json.Goal(request='{"skill":"pick-place-local"}'))
        executor.spin_until_future_complete(sent, timeout_sec=10.)
        assert sent.done() and sent.result().accepted
        result = sent.result().get_result_async()
        executor.spin_until_future_complete(result, timeout_sec=65.)
        assert result.done() and result.result().result.success
        record, = cli("judge", run["id"], "--json")["episodes"]
        assert record["passed"] and record["lifted"] and record["placed_on_target"]
        assert not record["dropped"] and record["target_error_m"] <= .12
    finally:
        if node is not None:
            executor.shutdown()
            node.destroy_node()
        context.try_shutdown()
        assert not cli("stop", run["id"], "--json")["running"]
