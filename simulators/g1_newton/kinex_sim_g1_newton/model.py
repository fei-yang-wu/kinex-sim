"""The G1 + two Inspire RH56DFTP hands as one MJCF, with a procedural world.

The body is Embodied-Control's 29-DoF G1 from HALO's scene (the tracker's
training body). The hands are SIMPLE's Inspire model grafted under both
wrist_yaw_links (the graft of `agentic/g1kinex/inspire_model.py`): six
actuated degrees of freedom per hand (four fingers, thumb pitch and yaw) and
five mimic joints coupled by joint equalities, as in the real linkage. No
welds: an object is held only through contact.

Newton imports this MJCF (`ModelBuilder.add_mjcf`) and steps it with the
MuJoCo-Warp solver. A CPU MjModel of the same document is kept for kinematic
queries (IK, camera poses) only; it never steps.
"""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import assets

# Inspire constants of `inspire_model.py`: position servos with a 1 N m limit.
FINGER_KP, FINGER_KV = 3.0, .05
FINGER_ARMATURE, FINGER_DAMPING = .002, .1
FINGERS = ("pinky", "ring", "middle", "index")
HAND_DOF = ("pinky_proximal", "ring_proximal", "middle_proximal", "index_proximal",
            "thumb_proximal_pitch", "thumb_proximal_yaw")
MIMIC = {"thumb_intermediate": ("thumb_proximal_pitch", 1.6), "thumb_distal": ("thumb_proximal_pitch", 2.4),
         **{f"{f}_intermediate": (f"{f}_proximal", 1.) for f in FINGERS}}
DOF_RANGE = {"thumb_proximal_yaw": (-.1, 1.3), "thumb_proximal_pitch": (0., .5),
             **{f"{f}_proximal": (0., 1.7) for f in FINGERS}}
SIDES = (("R", "right"), ("L", "left"))
HAND_FRICTION = [1.5, .02, .001]
# Onboard RGB-D on the torso: (position, resolution, vertical fov, pitch down).
CAMERAS = {
    "camera_head": ([.104, .001, .478], [640, 400], 68., 22.),
    "camera_chest": ([.075, 0., .36], [424, 240], 58., 32.),
}
# MuJoCo geom name prefixes of the robot's own bodies (everything under the pelvis).
ROBOT_ROOT = "pelvis"


def joint_name(prefix, dof):
    return f"{prefix}_{dof}_joint"


def hand_actuators():
    return [joint_name(p, d) for p, _ in SIDES for d in HAND_DOF]


def _floats(node, key, default):
    return [float(v) for v in node.get(key, default).split()]


def _copy_geom(body, node, meshes):
    mesh = node.get("mesh")
    meshes.add(mesh)
    kwargs = dict(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=_floats(node, "rgba", "1 1 1 1"),
                  pos=_floats(node, "pos", "0 0 0"), quat=_floats(node, "quat", "1 0 0 0"), density=0, mass=0)
    if node.get("contype") == "0":
        kwargs.update(contype=0, conaffinity=0, group=1)
    else:
        kwargs.update(name=body.name + "_collision", condim=4, friction=HAND_FRICTION, group=3)
    body.add_geom(**kwargs)


def _copy_body(parent, node, meshes):
    body = parent.add_body(name=node.get("name"), pos=_floats(node, "pos", "0 0 0"),
                           quat=_floats(node, "quat", "1 0 0 0"))
    for child in node:
        if child.tag == "inertial":
            body.explicitinertial = True
            body.mass = float(child.get("mass"))
            body.ipos = _floats(child, "pos", "0 0 0")
            body.iquat = _floats(child, "quat", "1 0 0 0")
            body.inertia = _floats(child, "diaginertia", "0 0 0")
        elif child.tag == "joint":
            name = child.get("name")
            dof = name[2:-6]
            low, high = DOF_RANGE.get(dof, (0., 1.25) if dof == "thumb_distal" else _floats(child, "range", "0 0"))
            body.add_joint(name=name, type=mj.mjtJoint.mjJNT_HINGE, axis=_floats(child, "axis", "0 0 1"),
                           range=[low, high], limited=mj.mjtLimited.mjLIMITED_TRUE,
                           actfrcrange=[-1., 1.], actfrclimited=mj.mjtLimited.mjLIMITED_TRUE,
                           armature=FINGER_ARMATURE, damping=FINGER_DAMPING)
        elif child.tag == "geom":
            _copy_geom(body, child, meshes)
        elif child.tag == "body":
            _copy_body(body, child, meshes)


def graft_hands(spec, source=assets.INSPIRE):
    simple = ET.parse(source).getroot()
    meshdir = (source.parent / simple.find("compiler").get("meshdir", ".")).resolve()
    files = {m.get("name"): meshdir / m.get("file") for m in simple.find("asset").iter("mesh")}
    sources = {b.get("name"): b for b in simple.iter("body")}
    meshes = set()
    for prefix, side in SIDES:
        wrist = spec.body(f"{side}_wrist_yaw_link")
        for geom in list(wrist.geoms):
            if geom.meshname == f"{side}_rubber_hand":
                spec.delete(geom)
        base = wrist.add_body(name=f"{prefix}_hand_base_link")
        base.explicitinertial = True
        base.mass, base.inertia = 1e-6, [1e-10] * 3
        for node in sources[f"{side}_wrist_yaw_link"].findall("geom"):
            if "hand_base_link" in (node.get("mesh") or ""):
                _copy_geom(base, node, meshes)
        for node in sources[f"{side}_wrist_yaw_link"].findall("body"):
            _copy_body(base, node, meshes)
    for name in sorted(meshes):
        spec.add_mesh(name=name, file=str(files[name]))
    for prefix, side in SIDES:
        names = [f"{side}_wrist_yaw_link", f"{prefix}_hand_base_link"] + [
            b.name for b in spec.body(f"{prefix}_hand_base_link").find_all("body")]
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                spec.add_exclude(bodyname1=a, bodyname2=b)
        for mimic, (driver, ratio) in MIMIC.items():
            spec.add_equality(type=mj.mjtEq.mjEQ_JOINT, name1=joint_name(prefix, mimic),
                              name2=joint_name(prefix, driver), data=[0, ratio] + [0] * (mj.mjNEQDATA - 2),
                              solref=[.02, 1.])
    for name in hand_actuators():
        low, high = DOF_RANGE[name[2:-6]]
        act = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                                ctrlrange=[low, high], ctrllimited=mj.mjtLimited.mjLIMITED_TRUE,
                                forcerange=[-1., 1.], forcelimited=mj.mjtLimited.mjLIMITED_TRUE)
        act.set_to_position(kp=FINGER_KP, kv=FINGER_KV)


def robot_spec():
    """HALO's G1 alone: the bedroom's other bodies, world geoms, lights and textures removed."""
    spec = mj.MjSpec.from_file(str(assets.root() / assets.SCENE))
    world = spec.worldbody
    for body in list(world.bodies):
        if body.name != ROBOT_ROOT:
            spec.delete(body)
    for geom in list(world.geoms):
        spec.delete(geom)
    for light in list(world.lights):
        spec.delete(light)
    for camera in list(world.cameras):
        spec.delete(camera)
    for site in list(world.sites):
        spec.delete(site)
    for name, (pos, resolution, fovy, pitch) in CAMERAS.items():
        a = np.deg2rad(pitch)
        spec.body("torso_link").add_camera(name=name, pos=pos, resolution=resolution, fovy=fovy,
                                            xyaxes=[0, -1, 0, np.sin(a), 0, np.cos(a)])
    graft_hands(spec)
    # Drop assets the removed room used (meshes, textures and materials no geom names).
    used_meshes = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used_meshes:
            spec.delete(mesh)
    used_materials = {g.material for g in spec.geoms if g.material}
    for material in list(spec.materials):
        if material.name not in used_materials:
            spec.delete(material)
    used_textures = {t for m in spec.materials for t in m.textures if t}
    for texture in list(spec.textures):
        if texture.name not in used_textures:
            spec.delete(texture)
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 100.
    return spec


def compile_cpu(spec):
    m = spec.compile()
    m.vis.map.znear = .02 / m.stat.extent
    m.vis.map.zfar = 30. / m.stat.extent
    return m
