"""Generate the floating-pelvis G1 rig from the local HALO MuJoCo scene."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "simulators/halo"), str(Path(__file__).parent)]

import rigs  # noqa: E402
from kinex_sim_halo.backend import HaloSim, OPTICAL  # noqa: E402


def main():
    sim = HaloSim()
    sim.reset("door", 0)
    model = sim.env.m
    world = rigs.world("World time and episode control.")
    world["operations"].update(
        reset=rigs.operation("Restart the same task and seed while idle. World time returns to zero.",
                             "service", "input", "/world/reset", "std_srvs/srv/Trigger"),
        judge=rigs.operation("Send {} for the physical verdict, falls, contact peaks and seat support.",
                             "service", "input", "/world/judge", "custom_interfaces/srv/Json"))
    g1 = rigs.joint("g1", "Unitree G1 with a floating pelvis and whole-body skills.",
                    sim.layout.joint_names, sim.state()[0],
                    {"parent": None, "translation_m": None, "rotation_xyzw": None},
                    tip=None, model="g1.urdf", targets=False)
    g1["operations"]["stop"]["description"] = "Cancel the skill and blend into standing hold."
    for name, fields in (("robot_state", "pelvis pose, joint positions and velocities, phase, optical camera poses and contact forces"),
                         ("scene_state", "skill, object layout, poses and contact peaks")):
        g1["operations"][name] = rigs.operation(
            f"Send {{}} for {fields}. World positions in m, orientations xyzw, forces in N.",
            "service", "input", f"/g1/{name}", "custom_interfaces/srv/Json")
    rigs.action(g1, "execute_skill", "custom_interfaces/action/Json",
                'Send {"skill": "<skill from scene_state>"} to perform the task or chain. '
                'For individual stages send subtask and optional finish. pick_box accepts box_xyz and '
                'place_box accepts target_xyz and local. Use world metres. Wait for the result on world/wait.')
    g1["operations"]["execute_skill"]["timeout_s"] = 120
    urdf = rigs.mujoco_tree(model, "pelvis", "g1", "Unitree G1. base_link is the floating pelvis.")
    devices = {"world": world, "g1": g1}
    d = sim.env.d
    torso = rigs.body_world(d, model.body("torso_link").id)
    for name in sim.cameras:
        cam = d.camera(name)
        optical = rigs.transform(cam.xpos, cam.xmat.reshape(3, 3) @ OPTICAL)
        frame = rigs.pose_frame("g1:torso_link", rigs.relative(torso, optical))
        devices[name] = rigs.camera(name, f"Forward RGB-D camera at {name[7:]} height on the torso.",
                                    sim.intrinsics(name), frame, (.02, 20.))
    rigs.write_rig(ROOT / "simulators/halo/rigs/g1", rigs.workspace("g1", "Unitree G1", "humanoid", "G1"),
                   devices, {"devices/g1/g1.urdf": urdf})
    sim.close()


if __name__ == "__main__":
    main()
