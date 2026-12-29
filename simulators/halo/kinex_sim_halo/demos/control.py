"""Run the bedroom skill exclusively through the public ROS contract."""
import json
import math

import rclpy
from custom_interfaces.action import Json
from custom_interfaces.srv import Json as Query, Wait
from rclpy.action import ActionClient
from rclpy.node import Node


def control(node):
    def receive(future):
        rclpy.spin_until_future_complete(node, future, timeout_sec=120.)
        if not future.done():
            raise TimeoutError("HALO ROS response")
        return future.result()

    def call(endpoint, kind=Query, **fields):
        client = node.create_client(kind, endpoint)
        if not client.wait_for_service(timeout_sec=30.):
            raise TimeoutError(endpoint)
        reply = receive(client.call_async(kind.Request(**fields)))
        if not reply.success:
            raise RuntimeError(reply.message)
        return json.loads(reply.response) if kind is Query else reply

    scene = call("g1/scene_state")
    start = call("g1/robot_state")
    action = ActionClient(node, Json, "g1/execute_skill")
    if not action.wait_for_server(timeout_sec=30.):
        raise TimeoutError("g1/execute_skill")
    goal = Json.Goal(request=json.dumps({"skill": scene["skill"]}))
    handle = receive(action.send_goal_async(goal))
    if not handle.accepted:
        raise RuntimeError("skill rejected")
    result = handle.get_result_async()
    wait = call("world/wait", Wait, seconds=math.inf)
    reply = receive(result).result
    end = call("g1/robot_state")
    verdict = call("world/judge")
    return {"start": start["pelvis"], "end": end["pelvis"], "time_s": wait.time_s,
            "action_success": reply.success, "judge": verdict}


def main():
    rclpy.init()
    node = Node("halo_control_demo")
    try:
        report = control(node)
        print(json.dumps(report), flush=True)
        if not report["judge"]["passed"]:
            raise SystemExit(1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
