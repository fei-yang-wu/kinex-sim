"""Client for a freshly launched, recorded stepped seed-0 Arena world (see docs)."""
import json
import os

import pytest
import rclpy
from action_msgs.msg import GoalStatus
from custom_interfaces.action import Json
from custom_interfaces.srv import Json as Query, Wait
from rclpy.action import ActionClient
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_srvs.srv import Trigger

from kinex_sim_runtime.devices import FRAME_QOS, STREAM_QOS


def probe():
    rclpy.init()
    node = rclpy.create_node("arena_probe")
    messages = {}
    for topic, kind in (("/camera_head/image", Image), ("/camera_head/camera_info", CameraInfo),
                        ("/g1/joint_state", JointState)):
        qos = FRAME_QOS if kind is Image else STREAM_QOS
        node.create_subscription(kind, topic, lambda msg, key=topic: messages.update({key: msg}), qos)

    def wait(future):
        rclpy.spin_until_future_complete(node, future, timeout_sec=180.)
        assert future.done()
        return future.result()

    def call(kind, endpoint, **kwargs):
        client = node.create_client(kind, endpoint)
        assert client.wait_for_service(timeout_sec=20.), endpoint
        response = wait(client.call_async(kind.Request(**kwargs)))
        assert response.success, response.message
        return json.loads(response.response) if kind is Query else response

    action = ActionClient(node, Json, "/g1/execute_skill")
    try:
        state = call(Query, "/g1/robot_state", request="{}")
        assert state["time_s"] == 0 and len(state["position_rad"]) == 29
        initial = call(Query, "/world/judge", request="{}")
        assert initial["steps"] == 0 and initial["metrics"]["target_error_m"] > 0
        assert action.wait_for_server(timeout_sec=20.)
        request = {"sequence": [
            {"skill": "stand_hold", "seconds": 1.},
            {"skill": "turn_in_place", "yaw_rad": -.15, "seconds": .6},
            {"skill": "set_posture", "level": .12, "seconds": .8},
            {"skill": "set_posture", "level": 0., "seconds": .6},
            {"skill": "follow_path", "points": [[.16, -.03]], "seconds": .4},
            {"skill": "stand_hold", "seconds": .6},
        ]}
        handle = wait(action.send_goal_async(Json.Goal(request=json.dumps(request))))
        assert handle.accepted
        waited = call(Wait, "/world/wait", seconds=4.2)
        result = wait(handle.get_result_async())
        final = call(Query, "/g1/robot_state", request="{}")
        call(Trigger, "/g1/stop")
        judge = call(Query, "/world/judge", request="{}")
        report = dict(time_s=waited.time_s, status=result.status, message=result.result.message,
                      action=json.loads(result.result.response or "{}"), judge=judge,
                      final_odometry=final["odometry_m"], topics=list(messages))
        print(json.dumps(report), flush=True)
        assert result.status == GoalStatus.STATUS_SUCCEEDED and len(waited.ended) == 1
        assert final["time_s"] == waited.time_s == 4.
        assert report["action"]["mppi_solves"] > 0 and report["action"]["fallback"] is None
        assert judge["falls"] == 0 and judge["steps"] == 200
        assert judge["is_success"] == judge["success"]
        assert 0. <= judge["subtask_progress"] == judge["progress"]["overall_score"] <= 1.
        assert {"brown_box", "blue_sorting_bin"} <= judge["object_info"].keys()
        assert {"robot_fall", "success", "time_out"} <= judge["terminations"].keys()
        for sample in (state, final):
            assert set(sample) == {
                "time_s", "joints", "phase", "position_rad", "velocity_rad_s", "orientation_xyzw",
                "gyro_rad_s", "odometry_m", "velocity_m_s", "hand_joints", "fingers_rad", "posture",
            }
        assert len(messages["/g1/joint_state"].name) == 29
        assert messages["/camera_head/camera_info"].width == 640
        image = messages["/camera_head/image"]
        assert (image.width, image.height, image.encoding) == (640, 480, "rgb8") and any(image.data)
    finally:
        action.destroy()
        node.destroy_node()
        rclpy.shutdown()


def test_recorded_world():
    if os.environ.get("ARENA_RECORDED_PROBE") != "1":
        pytest.skip("requires a fresh recorded stepped Arena launch")
    probe()


if __name__ == "__main__":
    probe()
