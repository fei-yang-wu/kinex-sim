"""One seed-0 rollout, with mandatory review video and decode check."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
import numpy as np
import torch

from . import arena

PROGRAM = [
    {"skill": "stand_hold", "seconds": 1.0},
    {"skill": "turn_in_place", "yaw_rad": -.15, "seconds": .6},
    {"skill": "set_posture", "level": .12, "seconds": .8},
    {"skill": "set_posture", "level": 0., "seconds": .6},
    {"skill": "follow_path", "points": [[.16, -.03]], "seconds": .4},
    {"skill": "stand_hold", "seconds": .6},
]


@torch.inference_mode()
def run(mode, output, task=None, reset_only=False, cart_push=False):
    output.mkdir(parents=True, exist_ok=False)
    video = output / "third_person.mp4"
    head_video = output / "robot_head_cam.mp4"
    sim = None
    if mode == "baseline":
        env, _ = arena.make(0)
        action = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
        from isaaclab_arena.terms.transforms import (
            get_target_link_position_in_target_frame, get_target_link_quaternion_in_target_frame,
        )
        for start, link in ((2, "left_wrist_yaw_link"), (9, "right_wrist_yaw_link")):
            action[:, start:start+3] = get_target_link_position_in_target_frame(env.unwrapped, link)
            action[:, start+3:start+7] = get_target_link_quaternion_in_target_frame(env.unwrapped, link)
        action[:, 19] = .75
    else:
        from .backend import IsaacLabArenaSim
        sim = IsaacLabArenaSim()
        sim.load(task or sim.default_task, 0)
        env = sim.env
        if not reset_only and not cart_push:
            sim.start("g1/execute_skill", {"sequence": PROGRAM})
    try:
        for name in ("review_camera", "robot_head_cam"):
            frame = arena.rgb(env, name)
            d = env.unwrapped.scene[name].data
            print(name, frame.dtype, frame.min(), frame.max(), frame.std(), d.pos_w.torch, d.quat_w_ros.torch,
                  d.intrinsic_matrices.torch, flush=True)
            imageio.imwrite(output / (name + ".png"), frame)
        if "distance_to_image_plane" in env.unwrapped.scene["robot_head_cam"].data.output:
            depth = arena.depth(env, "robot_head_cam")
            finite = depth[depth > 0.0]
            if finite.size:
                print("robot_head_cam depth_m min/med/max:", float(finite.min()), float(np.median(finite)),
                      float(finite.max()), "valid_frac:", float(finite.size / depth.size), flush=True)
            preview = np.clip(depth / 5.0 * 255.0, 0, 255).astype(np.uint8)
            imageio.imwrite(output / "robot_head_cam_depth.png", preview)
        if arena.rgb(env, "review_camera").std() < 2:
            raise RuntimeError("blank review camera before rollout")
        samples = []
        world = env.unwrapped
        with (imageio.get_writer(video, fps=25, codec="libx264", pixelformat="yuv420p") as writer,
              imageio.get_writer(head_video, fps=25, codec="libx264", pixelformat="yuv420p") as head_writer):
            writer.append_data(arena.rgb(env, "review_camera"))
            head_writer.append_data(arena.rgb(env, "robot_head_cam"))
            audit = arena.Audit(env) if sim is None else sim.audit
            robot = env.unwrapped.scene["robot"]
            print("Arena", robot.joint_names, env.unwrapped.step_dt, env.unwrapped.physics_dt,
                  robot.data.root_link_pos_w.torch, flush=True)
            for tick in range(10 if reset_only else 100 if cart_push else 200):
                if cart_push and 10 <= tick < 30:
                    cart = world.scene["cart"]
                    force = torch.tensor([[[12., 0., 0.]]], device=world.device)
                    cart.instantaneous_wrench_composer.set_forces_and_torques_index(
                        forces=force, is_global=True)
                if sim is None:
                    _, _, terminal, timeout, info = env.step(action)
                    audit.sample(env, info)
                    done = bool(terminal.item() or timeout.item())
                else:
                    sim.step(None)
                    done = sim.done
                sample = {"tick": tick + 1}
                for item in world.g1_benchmark.items:
                    if item.role in ("target", "distractor"):
                        obj = world.scene[item.name]
                        sample[item.name] = world.arena_world.get_pose_e(item.name)[0].tolist()
                        sample[item.name + "_speed"] = obj.data.root_link_lin_vel_w.torch[0].norm().item()
                    if item.joints:
                        obj = world.scene[item.name]
                        sample[item.name + "_joints"] = dict(zip(obj.joint_names, obj.data.joint_pos.torch[0].tolist()))
                for key, sensor in world.scene.sensors.items():
                    if key.startswith(("audit_", "hit_", "robot_contact", "seat_contact", "support_contact")):
                        sample[key] = sensor.data.normal_force_matrix_w.torch[0].norm(dim=-1).max().item()
                samples.append(sample)
                if tick % 2 or done:
                    writer.append_data(arena.rgb(env, "review_camera"))
                    head_writer.append_data(arena.rgb(env, "robot_head_cam"))
                if done:
                    break
        (output / "settling.json").write_text(json.dumps(samples, allow_nan=False) + "\n")
        result = dict(mode=mode, seed=0, **audit.report)
        if cart_push:
            result["push"] = dict(newtons=12., ticks=[11, 30], mode="one instantaneous pulse per control tick")
        if sim:
            judge = sim.call("world/judge", {})
            assert judge["object_info"] and judge["terminations"].keys() >= {"time_out", "robot_fall", "success"}
            assert 0 <= judge["subtask_progress"] <= 1 and judge["is_success"] == sim.success
            assert judge["passed"] is judge["is_success"] is judge["success"] is judge["arena_passed"]
            assert not set(sim.call("g1/robot_state", {})).intersection(judge)
            result.update(judge)
        if sim and not reset_only and not cart_push:
            result["action"] = sim.goals["g1/execute_skill"]["result"]
            result["status"] = sim.goals["g1/execute_skill"]["status"]
        probe = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams",
                                         "v:0", "-show_entries",
                                         "stream=codec_name,width,height,nb_read_frames,duration,avg_frame_rate",
                                         "-of", "json", str(video)])
        result["video"] = json.loads(probe)["streams"][0]
        if int(result["video"]["nb_read_frames"]) < 2:
            raise RuntimeError("empty recording")
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"], check=True)
        (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
        print(result, flush=True)
        if audit.steps != (10 if reset_only else 100 if cart_push else 200) or audit.report["falls"]:
            raise RuntimeError("incomplete or unstable smoke rollout")
        if sim and not reset_only and not cart_push and (result["status"] != "succeeded" or not result["action"]["mppi_solves"]
                    or result["action"]["fallback"] is not None):
            raise RuntimeError("spectral smoke did not complete with GPU steering")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("baseline", "spectral"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--reset-only", action="store_true", help="Record reset and ten idle ticks")
    parser.add_argument("--cart-push", action="store_true", help="Apply instantaneous offline force pulses to the cart")
    args = parser.parse_args()
    if args.cart_push and (args.task != "g1_push_cart_forward" or args.reset_only or args.mode != "spectral"):
        parser.error("--cart-push requires spectral --task g1_push_cart_forward without --reset-only")
    if args.mode == "baseline" and (args.task or args.reset_only):
        parser.error("baseline only supports the full Galileo check")
    run(args.mode, args.output, args.task, args.reset_only, args.cart_push)
