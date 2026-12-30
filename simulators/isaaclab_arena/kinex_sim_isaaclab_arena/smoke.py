"""One seed-0 rollout, with mandatory review video and decode check."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio.v2 as imageio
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
def run(mode, output, task=None, reset_only=False):
    output.mkdir(parents=True, exist_ok=False)
    video = output / "third_person.mp4"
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
        if not reset_only:
            sim.start("g1/execute_skill", {"sequence": PROGRAM})
    try:
        for name in ("review_camera", "robot_head_cam"):
            frame = arena.rgb(env, name)
            d = env.unwrapped.scene[name].data
            print(name, frame.dtype, frame.min(), frame.max(), frame.std(), d.pos_w.torch, d.quat_w_ros.torch,
                  d.intrinsic_matrices.torch, flush=True)
            imageio.imwrite(output / (name + ".png"), frame)
        if arena.rgb(env, "review_camera").std() < 2:
            raise RuntimeError("blank review camera before rollout")
        with imageio.get_writer(video, fps=25, codec="libx264", pixelformat="yuv420p") as writer:
            writer.append_data(arena.rgb(env, "review_camera"))
            audit = arena.Audit(env) if sim is None else sim.audit
            robot = env.unwrapped.scene["robot"]
            print("Arena", robot.joint_names, env.unwrapped.step_dt, env.unwrapped.physics_dt,
                  robot.data.root_link_pos_w.torch, flush=True)
            for tick in range(10 if reset_only else 200):
                if sim is None:
                    _, _, terminal, timeout, info = env.step(action)
                    audit.sample(env, info)
                    done = bool(terminal.item() or timeout.item())
                else:
                    sim.step(None)
                    done = sim.done
                if tick % 2 or done:
                    writer.append_data(arena.rgb(env, "review_camera"))
                if done:
                    break
        result = dict(mode=mode, seed=0, **audit.report)
        if sim:
            judge = sim.call("world/judge", {})
            assert judge["object_info"] and judge["terminations"].keys() >= {"time_out", "robot_fall", "success"}
            assert 0 <= judge["subtask_progress"] <= 1 and judge["is_success"] == sim.success
            assert not set(sim.call("g1/robot_state", {})).intersection(judge)
            result.update(judge)
        if sim and not reset_only:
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
        if audit.steps != (10 if reset_only else 200) or audit.report["falls"]:
            raise RuntimeError("incomplete or unstable smoke rollout")
        if sim and not reset_only and (result["status"] != "succeeded" or not result["action"]["mppi_solves"]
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
    args = parser.parse_args()
    if args.mode == "baseline" and (args.task or args.reset_only):
        parser.error("baseline only supports the full Galileo check")
    run(args.mode, args.output, args.task, args.reset_only)
