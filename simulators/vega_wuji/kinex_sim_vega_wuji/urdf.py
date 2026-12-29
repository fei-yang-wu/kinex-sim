"""Write a kinematic URDF of the Vega 1U + 2 x Wuji Hand 2.1 from the robot USD (no inertia, no geometry).

Link frames are the USD body frames, so frame names in the device profiles (vega:zed_left_camera,
vega:torso_flip_link, ...) mean the same pose in the URDF, in Newton and in the render stage. Every USD joint
has localPos1 = 0, so a joint's URDF origin is localPose0 * inverse(localRot1) and its axis, in the child frame,
is localRot1 * axis. Run: python -m kinex_sim_vega_wuji.urdf <out.urdf>
"""
import math
import sys
from pathlib import Path

import numpy as np

from . import assets, layout

AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _rot(q):
    """Gf quaternion (real first) -> 3x3."""
    w, (x, y, z) = q.GetReal(), q.GetImaginary()
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _rpy(r):
    pitch = math.asin(max(-1.0, min(1.0, -r[2, 0])))
    if abs(math.cos(pitch)) < 1e-9:
        return math.atan2(-r[0, 1], r[1, 1]), pitch, 0.0
    return math.atan2(r[2, 1], r[2, 2]), pitch, math.atan2(r[1, 0], r[0, 0])


def build(usd=None):
    from pxr import Usd, UsdPhysics
    stage = Usd.Stage.Open(str(usd or assets.robot_usd()))
    links, joints, children = [], [], set()
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.RigidBodyAPI):
            links.append(prim.GetName())
        if not prim.IsA(UsdPhysics.Joint):
            continue
        joint = UsdPhysics.Joint(prim)
        body0, body1 = joint.GetBody0Rel().GetTargets(), joint.GetBody1Rel().GetTargets()
        if not body0 or not body1:
            continue
        r0, r1 = _rot(joint.GetLocalRot0Attr().Get()), _rot(joint.GetLocalRot1Attr().Get())
        pos0 = np.array(joint.GetLocalPos0Attr().Get(), float)
        assert np.linalg.norm(np.array(joint.GetLocalPos1Attr().Get(), float)) < 1e-6, prim.GetPath()
        rotation = r0 @ r1.T
        entry = {"name": prim.GetName(), "parent": body0[0].name, "child": body1[0].name,
                 "xyz": pos0, "rpy": _rpy(rotation), "type": "fixed"}
        if prim.IsA(UsdPhysics.RevoluteJoint):
            axis = r1 @ np.array(AXES[prim.GetAttribute("physics:axis").Get()])
            lower = math.radians(prim.GetAttribute("physics:lowerLimit").Get())
            upper = math.radians(prim.GetAttribute("physics:upperLimit").Get())
            entry.update(type="revolute", axis=axis, lower=lower, upper=upper)
        joints.append(entry)
        children.add(entry["child"])
    names = {j["name"] for j in joints if j["type"] == "revolute"}
    missing = [n for n in layout.NAMES if n not in names]
    assert not missing, f"USD lacks layout joints {missing}"
    roots = [name for name in links if name not in children]
    return links, joints, roots


def write(path):
    links, joints, roots = build()
    out = ['<?xml version="1.0"?>',
           f'<!-- Dexmate Vega 1U + two Wuji Hand 2.1, kinematic only, written from the robot USD by '
           f'kinex_sim_vega_wuji.urdf. Root {roots[0]} is fixed in the world at '
           f'{list(layout.BASE_POS)} xyzw {list(layout.BASE_XYZW)}. -->',
           '<robot name="vega">']
    out += [f'  <link name="{name}"/>' for name in links]
    for j in joints:
        out.append(f'  <joint name="{j["name"]}" type="{j["type"]}">')
        out.append(f'    <parent link="{j["parent"]}"/>')
        out.append(f'    <child link="{j["child"]}"/>')
        out.append('    <origin xyz="{:.6g} {:.6g} {:.6g}" rpy="{:.9g} {:.9g} {:.9g}"/>'.format(*j["xyz"], *j["rpy"]))
        if j["type"] == "revolute":
            out.append('    <axis xyz="{:.6g} {:.6g} {:.6g}"/>'.format(*np.round(j["axis"], 9)))
            out.append(f'    <limit lower="{j["lower"]:.6g}" upper="{j["upper"]:.6g}" effort="100" velocity="10"/>')
        out.append('  </joint>')
    out.append('</robot>')
    Path(path).write_text("\n".join(out) + "\n")
    return roots


if __name__ == "__main__":
    print("root links:", write(sys.argv[1]))
