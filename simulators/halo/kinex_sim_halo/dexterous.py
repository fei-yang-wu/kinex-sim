"""Inspire RH56 hands on HALO's G1, for single-hand dexterous grasping.

The graft follows `agentic/g1kinex/inspire_model.py`. Only the dexterous tasks
build it, in memory; the twelve other tasks keep the original scene.
"""
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .locomanip import CAMERAS, FAR
from .scoring import Evidence

TASKS = ("dex_pick_place", "dex_locomanip", "door_dex_pick_place")
# SIMPLE's G1 with Inspire hands, from the RoboEnv checkout's cache.
SIMPLE_MODEL = Path(os.environ.get(
    "HALO_INSPIRE_MODEL", "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/"
    "robots/g1/g1_29dof_with_inspire_hand.xml"))

# Constants of `inspire_model.py`.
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
OBJECT_FRICTION = [1.2, .02, .002]

# Inspire command order: pinky, ring, middle, index, thumb pitch, thumb yaw.
OPEN = np.array([0., 0., 0., 0., 0., 1.15])
# Wrap: index and middle saturate their 1 N m servos, ring and pinky press
# gently. The thumb sits above the finger force centroid, and their couple
# rolls the object in the hand; weighting the upper fingers removes it.
CLOSED = np.array([.75, .75, 1.45, 1.45, .48, 1.3])
# A walking carry rolls the object in the gentler wrap; the sidestep does not.
CARRY_GRIP = np.array([1.45, 1.45, 1.7, 1.7, .5, 1.3])
REST = np.zeros(6)


def joint_name(prefix, dof):
    return f"{prefix}_{dof}_joint"


def hand_actuators():
    return [joint_name(p, d) for p, _ in SIDES for d in HAND_DOF]


def sample(task, seed):
    """Seeded stands, pad and object. Even seeds hold a can, odd seeds a carton."""
    rng = np.random.default_rng([310 + TASKS.index(task), seed])
    local = task == "dex_pick_place"
    door = task == "door_dex_pick_place"
    x, y = (6.47, 3.36) if door else (4.25, 2.35)
    delta = rng.uniform(.55, .70) if local else rng.uniform(1.15, 1.35)
    source_top, target_top = rng.uniform(.80, .84, 2)
    shape = "cylinder" if seed % 2 == 0 else "block"
    mass = rng.uniform(.15, .19) if shape == "cylinder" else rng.uniform(.15, .21)
    # Objects and pads sit on the near half of each stand top, within reach.
    near = rng.uniform(.11, .13)
    obj = [x - near, y + rng.uniform(-.02, .02), source_top + .06]
    pad = [x - .12, y + delta, target_top]
    layout = {"source_stand": {"pos": [x, y], "top": source_top},
              "target_stand": {"pos": [x, y + delta], "top": target_top},
              "target_pad": {"pos": pad},
              "dex_object": {"pos": obj, "mass": mass, "shape": shape}}
    start = [x - rng.uniform(.87, .92), y, .15 if local else 0.]
    if door:
        import chain
        first, start = chain.sample("door_goto", np.random.default_rng([100, seed]))
        layout["door"] = first["door"]
    return layout, start


def _copy_body(parent, node, meshes):
    """Recreate one SIMPLE finger subtree under a MjSpec body."""
    floats = lambda key, default: [float(v) for v in node.get(key, default).split()]
    body = parent.add_body(name=node.get("name"), pos=floats("pos", "0 0 0"), quat=floats("quat", "1 0 0 0"))
    for child in node:
        if child.tag == "inertial":
            body.explicitinertial = True
            body.mass = float(child.get("mass"))
            body.ipos = [float(v) for v in child.get("pos").split()]
            body.iquat = [float(v) for v in child.get("quat").split()]
            body.inertia = [float(v) for v in child.get("diaginertia").split()]
        elif child.tag == "joint":
            name = child.get("name")
            dof = name[2:-6]
            low, high = DOF_RANGE.get(dof, (0., 1.25) if dof == "thumb_distal" else
                                      [float(v) for v in child.get("range").split()])
            body.add_joint(name=name, type=mj.mjtJoint.mjJNT_HINGE, axis=[float(v) for v in child.get("axis").split()],
                           range=[low, high], limited=mj.mjtLimited.mjLIMITED_TRUE,
                           actfrcrange=[-1., 1.], actfrclimited=mj.mjtLimited.mjLIMITED_TRUE,
                           armature=FINGER_ARMATURE, damping=FINGER_DAMPING)
        elif child.tag == "geom":
            _copy_geom(body, child, meshes)
        elif child.tag == "body":
            _copy_body(body, child, meshes)
    return body


def _copy_geom(body, node, meshes, **extra):
    mesh = node.get("mesh")
    meshes.add(mesh)
    visual = node.get("contype") == "0"
    kwargs = dict(type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh, rgba=[float(v) for v in node.get("rgba").split()],
                  pos=[float(v) for v in node.get("pos", "0 0 0").split()],
                  quat=[float(v) for v in node.get("quat", "1 0 0 0").split()], density=0, mass=0)
    if visual:
        kwargs.update(contype=0, conaffinity=0, group=1)
    else:
        kwargs.update(name=body.name + "_collision", condim=4, friction=HAND_FRICTION, group=3)
    body.add_geom(**kwargs, **extra)


def graft_hands(spec, source=SIMPLE_MODEL):
    """Inspire hands under both wrist_yaw_links. The wrists keep EC's inertials."""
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
        # The SIMPLE base mesh hangs from the wrist itself. A weightless child
        # body keeps the wrist inertial and names the palm for contact sensing.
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
    # No contacts inside a hand: the thumb and palm hulls overlap at rest.
    for prefix, side in SIDES:
        names = [f"{side}_wrist_yaw_link"] + [b.name for b in spec.body(f"{prefix}_hand_base_link").find_all("body")]
        names.insert(1, f"{prefix}_hand_base_link")
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                spec.add_exclude(bodyname1=a, bodyname2=b)
    for prefix, _ in SIDES:
        for mimic, (driver, ratio) in MIMIC.items():
            spec.add_equality(type=mj.mjtEq.mjEQ_JOINT, name1=joint_name(prefix, mimic),
                              name2=joint_name(prefix, driver), data=[0, ratio, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                              solref=[.02, 1.])
    for name in hand_actuators():
        low, high = DOF_RANGE[name[2:-6]]
        act = spec.add_actuator(name=name, target=name, trntype=mj.mjtTrn.mjTRN_JOINT,
                                ctrlrange=[low, high], ctrllimited=mj.mjtLimited.mjLIMITED_TRUE,
                                forcerange=[-1., 1.], forcelimited=mj.mjtLimited.mjLIMITED_TRUE)
        act.set_to_position(kp=FINGER_KP, kv=FINGER_KV)


def fixtures(spec, layout):
    box = mj.mjtGeom.mjGEOM_BOX
    for i, name in enumerate(("source_stand", "target_stand")):
        stand = layout.get(name, {"pos": [FAR, 3*i], "top": .80})
        top, half = stand["top"], (.30 if i else .275)
        body = spec.worldbody.add_body(name=name, pos=[*stand["pos"], 0.])
        body.add_geom(name=name, type=box, pos=[0, 0, top-.02], size=[half, half, .02], rgba=[.35, .40, .45, 1.])
        body.add_geom(type=box, pos=[0, 0, (top-.04)/2], size=[.13, .13, (top-.04)/2], rgba=[.27, .30, .33, 1.])
    pad = spec.body("target_stand").add_body(name="target_pad", pos=np.subtract(layout["target_pad"]["pos"],
                                                                           [*layout["target_stand"]["pos"], 0.]))
    pad.add_geom(name="target_pad", type=box, pos=[0, 0, .002], size=[.16, .16, .002], contype=0, conaffinity=0,
                 rgba=[.05, .78, .82, 1.])
    obj = layout["dex_object"]
    body = spec.worldbody.add_body(name="dex_object", pos=obj["pos"])
    body.add_freejoint(name="dex_object_free")
    kind, size = ((mj.mjtGeom.mjGEOM_CYLINDER, [.032, .060, 0.]) if obj["shape"] == "cylinder"
                  else (box, [.030, .026, .060]))
    body.add_geom(name="dex_object", type=kind, size=size, mass=obj["mass"], rgba=[.92, .20, .16, 1.],
                  condim=4, friction=OBJECT_FRICTION, solref=[.012, 1.])


def model(path, layout):
    """Build the graft before HaloEnv indexes the compiled bodies and geoms."""
    spec = mj.MjSpec.from_file(str(path))
    for name, (pos, resolution, fovy, pitch) in CAMERAS.items():
        a = np.deg2rad(pitch)
        spec.body("torso_link").add_camera(name=name, pos=pos, resolution=resolution, fovy=fovy,
                                            xyaxes=[0, -1, 0, np.sin(a), 0, np.cos(a)])
    graft_hands(spec)
    fixtures(spec, layout)
    m = spec.compile()
    m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.impratio = 100.
    return m


def bind(env, mujoco):
    """Hand servos follow ``env.hand_targets`` at every 2 ms substep.

    ``mujoco`` is the private namespace HaloEnv calls ``mj_step`` through. The
    tracker still sets only the 29 body joints through ``qfrc_applied``.
    """
    m = env.m
    env.hand_actuators = np.array([m.actuator(name).id for name in hand_actuators()])
    env.hand_targets = np.r_[REST, REST]
    # Finger joints precede the scene's legacy box in qpos.
    env.box_adr = int(m.jnt_qposadr[m.body_jntadr[env.box_body]])
    step = mj.mj_step

    def substep(model, data, nstep=1):
        data.ctrl[env.hand_actuators] = env.hand_targets
        step(model, data, nstep)

    mujoco.mj_step = substep
    env.tactile = Tactile(env)


TOUCH = ("thumb", "index", "middle", "ring", "pinky", "palm")


# ------------------------------------------------------------------ tactile
# The right hand as an Inspire RH56DFTP reports it: joint angles, targets and
# stall status, and per-zone normal force with its centre of pressure. Every
# non-self contact counts. No shear, no friction ratio, no object identity:
# DexterousEvidence alone, the offline judge, knows which body is the object.
DIGITS = ("pinky", "ring", "middle", "index", "thumb_pitch", "thumb_yaw")
ACTIVE_N = .4           # zone contact threshold
STALL_RAD = .08         # a closed digit this far short of its target is blocked
MOVING_RAD_S = .25
CLOSED_RAD = (.3, .3, .3, .3, .2, np.inf)   # targets that count as closing; yaw only positions


class Tactile:
    def __init__(self, env):
        m = env.m
        self.env = env
        self.robot = m.body("pelvis").id
        self.wrist = m.body("right_wrist_yaw_link").id
        self.zone = {}
        for g in range(m.ngeom):
            name = m.body(m.geom_bodyid[g]).name
            if m.body_rootid[m.geom_bodyid[g]] != self.robot or not name.startswith("R_") or not m.geom_contype[g]:
                continue
            self.zone[g] = "palm" if name == "R_hand_base_link" else next(t for t in TOUCH[:5] if t in name)
        joints = [m.joint(joint_name("R", d)) for d in HAND_DOF]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.vadr = np.array([j.dofadr[0] for j in joints])
        self.reflex = {"slip_detected": False, "slip_arrests": 0, "last_event": None}

    def wrist_frame(self):
        d = self.env.d
        return d.xpos[self.wrist].copy(), d.xmat[self.wrist].reshape(3, 3).copy()

    def zones(self):
        """Per-zone normal force (N) and force-weighted centre of pressure in the wrist frame."""
        m, d = self.env.m, self.env.d
        origin, rotation = self.wrist_frame()
        force = dict.fromkeys(TOUCH, 0.)
        moment = {zone: np.zeros(3) for zone in TOUCH}
        buf = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            zone, other = self.zone.get(c.geom1), c.geom2
            if zone is None:
                zone, other = self.zone.get(c.geom2), c.geom1
            if zone is None or m.body_rootid[m.geom_bodyid[other]] == self.robot:
                continue
            mj.mj_contactForce(m, d, i, buf)
            normal = float(abs(buf[0]))
            force[zone] += normal
            moment[zone] += normal * (rotation.T @ (c.pos - origin))
        return {zone: {"normal_N": force[zone],
                       "cop_wrist_m": (moment[zone] / force[zone]).tolist() if force[zone] > 1e-6 else None,
                       "active": force[zone] > ACTIVE_N} for zone in TOUCH}

    def digits(self):
        d = self.env.d
        q, v, target = d.qpos[self.qadr], d.qvel[self.vadr], self.env.hand_targets[:6]
        out = {}
        for i, name in enumerate(DIGITS):
            error = float(target[i] - q[i])
            if abs(v[i]) > MOVING_RAD_S:
                status = "moving"
            elif target[i] < CLOSED_RAD[i]:
                status = "stalled_contact" if abs(error) > STALL_RAD and i == 5 else "open"
            else:
                status = "stalled_contact" if error > STALL_RAD else "empty_closed"
            out[name] = {"q_rad": float(q[i]), "target_rad": float(target[i]), "stall_error_rad": error,
                         "status": status}
        return out

    def snapshot(self):
        origin, rotation = self.wrist_frame()
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, rotation.ravel())
        zones = self.zones()
        fingers = sum(zones[t]["normal_N"] for t in TOUCH[1:5])
        return {"time_s": float(self.env.d.time), "wrist_pose": {"position_m": origin.tolist(),
                                                                "orientation_xyzw": quat[[1, 2, 3, 0]].tolist()},
                "zones": zones, "digits": self.digits(),
                "opposed_contact": bool(zones["thumb"]["normal_N"] > ACTIVE_N and fingers > ACTIVE_N),
                "reflex": dict(self.reflex)}


def grasp_confirmed(snapshot):
    """Thumb opposed to the fingers, and at least one closing digit blocked by contact."""
    blocked = [d for d in DIGITS[:5] if snapshot["digits"][d]["status"] == "stalled_contact"]
    return snapshot["opposed_contact"] and bool(blocked)


class SlipMonitor:
    """A 50 Hz slip reflex from hardware signals: grip force drop, fingers
    closing past their recent angles, or the centre of pressure drifting in
    the wrist frame. Each signal is compared with its value WINDOW ticks
    earlier: a slip is fast, while walking re-seats the object slowly. One
    finger rolling off a curved side is not a slip; an object leaving the
    hand lets at least COLLAPSE_DIGITS close together. Each detection
    squeezes once, a bounded number of times."""

    DROP, COLLAPSE_RAD, COLLAPSE_DIGITS, DRIFT_M = .5, .12, 2, .012
    WINDOW, PERSIST, SETTLE, MAX_ARRESTS = 15, 3, 12, 3
    SQUEEZE = np.array([.10, .10, .10, .10, .04, 0.])

    def __init__(self, tactile):
        self.tactile, self.env = tactile, tactile.env
        self.history, self.wait, self.count, self.arrests = [], self.SETTLE, 0, 0

    def signals(self):
        zones = self.tactile.zones()
        grip = zones["thumb"]["normal_N"] + sum(zones[t]["normal_N"] for t in TOUCH[1:5])
        cops = [zones["thumb"]["cop_wrist_m"], self._centre(zones)]
        q = self.env.d.qpos[self.tactile.qadr[:4]].copy()
        return grip, cops, q

    @staticmethod
    def _centre(zones):
        total = sum(zones[t]["normal_N"] for t in TOUCH[1:5])
        if total <= 1e-6:
            return None
        return (sum(zones[t]["normal_N"] * np.asarray(zones[t]["cop_wrist_m"]) for t in TOUCH[1:5]
                    if zones[t]["cop_wrist_m"] is not None) / total).tolist()

    def __call__(self):
        now = self.signals()
        if self.wait:
            # Skip the start and each squeeze until the servos settle.
            self.wait -= 1
            self.history = []
            return
        self.history.append(now)
        if len(self.history) <= self.WINDOW:
            return
        grip0, cops0, q0 = self.history.pop(0)
        grip, cops, q = now
        if grip0 < 1.:
            return
        drift = any(a is not None and b is not None and np.linalg.norm(np.subtract(a, b)) > self.DRIFT_M
                    for a, b in zip(cops, cops0))
        collapse = np.count_nonzero(q - q0 > self.COLLAPSE_RAD) >= self.COLLAPSE_DIGITS
        slip = grip < self.DROP * grip0 or collapse or drift
        self.count = self.count + 1 if slip else 0
        reflex = self.tactile.reflex
        reflex["slip_detected"] = self.count >= self.PERSIST
        if reflex["slip_detected"] and self.arrests < self.MAX_ARRESTS:
            hi = np.array([DOF_RANGE[d][1] for d in HAND_DOF])
            self.env.hand_targets[:6] = np.minimum(self.env.hand_targets[:6] + self.SQUEEZE, hi)
            self.arrests += 1
            reflex["slip_arrests"] += 1
            reflex["last_event"] = "SLIP_ARRESTED"
            self.count, self.wait = 0, self.SETTLE


class DexterousEvidence(Evidence):
    """Per-finger normal forces on the object, sampled after every control tick."""

    def __init__(self, task):
        super().__init__()
        self.task = task
        self.limit = .10 if task == "dex_pick_place" else .14
        self.opposed = self.longest = self.settled = 0
        self.holding = False
        self.dropped = self.crossed = False
        self.peak = dict.fromkeys(("thumb", "fingers", "palm"), 0.)

    def bind(self, env):
        m = env.m
        self.shape = env.layout["dex_object"]["shape"]
        self.obj = m.geom("dex_object").id
        joint = m.joint("dex_object_free")
        self.q, self.v = joint.qposadr[0], joint.dofadr[0]
        self.rest = env.layout["dex_object"]["pos"][2]
        self.target = np.array(env.layout["target_pad"]["pos"][:2])
        self.keys = {}
        pelvis = m.body("pelvis").id
        for g in range(m.ngeom):
            body = m.body(m.geom_bodyid[g])
            if m.body_rootid[body.id] == pelvis:
                part = next((t for t in TOUCH[:5] if t in body.name), None)
                if part is None:
                    part = "palm" if body.name.endswith("hand_base_link") else "robot"
                self.keys[g] = part + "_N"
            elif body.name in ("source_stand", "target_stand"):
                self.keys[g] = "obj_" + body.name.split("_")[0] + "_N"
            elif m.geom(g).name == "floor":
                self.keys[g] = "obj_floor_N"
        self.forces = dict.fromkeys((*(t + "_N" for t in TOUCH), "robot_N", "obj_source_N", "obj_target_N",
                                     "obj_floor_N"), 0.)
        self.position(env.d)

    def position(self, d):
        self.xyz = d.qpos[self.q:self.q+3].copy()
        self.speed = float(np.linalg.norm(d.qvel[self.v:self.v+3]))
        self.error = float(np.linalg.norm(self.xyz[:2] - self.target))

    def sample(self, ctx):
        super().sample(ctx)
        m, d = ctx.env.m, ctx.env.d
        self.position(d)
        forces = dict.fromkeys(self.forces, 0.)
        buf = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self.obj not in (c.geom1, c.geom2):
                continue
            key = self.keys.get(c.geom2 if c.geom1 == self.obj else c.geom1)
            if key is not None:
                mj.mj_contactForce(m, d, i, buf)
                forces[key] += float(abs(buf[0]))
        self.forces = forces
        thumb, palm = forces["thumb_N"], forces["palm_N"]
        fingers = sum(forces[t + "_N"] for t in FINGERS)
        for key, value in (("thumb", thumb), ("fingers", fingers), ("palm", palm)):
            self.peak[key] = max(self.peak[key], value)
        self.dropped |= bool(forces["obj_floor_N"] or self.xyz[2] <= .25)
        self.crossed |= bool(ctx.env.pose()[0] > 5.2)
        # A stage continues while the hand holds the object off its supports;
        # the strict lift additionally needs 4 cm of height.
        self.holding = bool(thumb > .4 and fingers > .4 and not forces["obj_source_N"]
                            and not forces["obj_target_N"] and not forces["obj_floor_N"])
        airborne = self.holding and self.xyz[2] >= self.rest + .04
        self.opposed = self.opposed + 1 if airborne else 0
        self.longest = max(self.longest, self.opposed)
        touching = sum(forces[t + "_N"] for t in TOUCH) + forces["robot_N"]
        placed = (not touching and forces["obj_target_N"] > .4 and self.speed < .08 and self.error <= self.limit)
        self.settled = self.settled + 1 if placed else 0

    def hand(self):
        """The current per-finger forces, for robot_state."""
        return {key: self.forces[key] for key in (*(t + "_N" for t in TOUCH), "robot_N")}

    def measures(self, layout, completed):
        lifted, placed = self.longest >= 10, self.settled >= 15
        valid = lifted and placed and not self.dropped and ("door" not in layout or self.crossed)
        return {**super().measures(layout, valid), **self.forces,
                "lifted": lifted, "dropped": self.dropped, "placed_on_target": placed,
                "airborne_opposed_s": self.longest * .02, "target_error_m": self.error,
                "max_thumb_N": self.peak["thumb"], "max_fingers_N": self.peak["fingers"],
                "max_palm_N": self.peak["palm"], "obj_shape": self.shape,
                "obj_xyz": self.xyz.tolist(), "obj_speed_mps": self.speed}


# ------------------------------------------------------------------ control
# Grasp centre in the right wrist_yaw_link frame: the can's axis when the palm
# (+y) faces it, the fingers (+x) reach past it and the finger stack is vertical.
GRASP = np.array([.21, .062, 0.])
# Seat the object 1.2 cm above the grasp point: the opposed thumb then meets it
# nearer mid-height and the pinky still clears the stand top.
ALIGN_DZ, ALIGN_REFINE = -.012, 1
PRESS = -.008      # press the object base onto the pad: the pad takes its weight
RELEASE_DZ = -.015
# Object relative to the pelvis at the grasp standoff, in heading axes.
STANDOFF = np.array([.40, -.06])
DT = .02
DEBUG = False
NOMINAL = np.zeros(7)
POSTURE = .002
ROTATION = .2
# Right-arm IK bounds: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw.
# A natural, trackable box, so an unreachable target degrades gracefully
# instead of swinging the arm behind the body. final_rate03 follows elbow
# flexion only to about -0.8 rad (joint limit -1.05).
NATURAL = np.array([[-1.6, -.9, -.9, -.6, -1.2, -1.2, -1.2], [.7, .25, .9, 1.6, 1.2, 1.2, 1.2]])


def heading(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class HandIK:
    """Right-arm damped least squares from the measured body, grasp point and palm axes."""

    def __init__(self, env):
        from skills import ARMS

        self.env, self.m = env, env.m
        self.d = mj.MjData(env.m)
        right = ARMS[1::2]
        self.qadr, self.vadr = env.qadr[right], env.vadr[right]
        lo, hi = env.m.jnt_range[env.m.dof_jntid[self.vadr]].T
        self.lo, self.hi = np.maximum(lo, NATURAL[0]), np.minimum(hi, NATURAL[1])
        self.wrist = env.m.body("right_wrist_yaw_link").id
        self.jac = np.zeros((2, 3, env.m.nv))

    def grasp(self, d=None):
        """World grasp point and wrist axes of a state (default: the measured one)."""
        d = self.env.d if d is None else d
        rot = d.xmat[self.wrist].reshape(3, 3)
        return d.xpos[self.wrist] + rot @ GRASP, rot

    def solve(self, xyz, rot, q):
        """Seven joints near the zero posture, which is itself a handshake grasp:
        forearm forward, palm facing left, finger stack vertical. Bounded
        Levenberg-Marquardt from the current and the zero seed; a step is kept
        only if it lowers the cost, so an unreachable target ends at the
        closest natural posture."""
        best = min((self._solve(xyz, rot, seed) for seed in (q, NOMINAL)), key=lambda result: result[0])
        self._residual(best[1], xyz, rot)
        return best[1]

    def _residual(self, q, xyz, rot):
        m, d = self.m, self.d
        d.qpos[self.qadr] = q
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        point, now = self.grasp(d)
        posture = np.sqrt(POSTURE) * (q - NOMINAL)
        return np.r_[point - xyz, ROTATION * .5 * np.cross(rot.T, now.T).sum(0), posture], point

    def _solve(self, xyz, rot, q):
        m, d = self.m, self.d
        d.qpos[:] = self.env.d.qpos
        q = np.clip(np.array(q, float), self.lo, self.hi)
        jp, jr = self.jac
        residual, point = self._residual(q, xyz, rot)
        cost, damping = residual @ residual, 1e-3
        for _ in range(80):
            mj.mj_jac(m, d, jp, jr, point, self.wrist)
            jac = np.vstack((jp[:, self.vadr], ROTATION * jr[:, self.vadr], np.sqrt(POSTURE) * np.eye(7)))
            gradient, normal = jac.T @ residual, jac.T @ jac
            while damping < 1e3:
                trial = np.clip(q - np.linalg.solve(normal + damping * np.eye(7), gradient), self.lo, self.hi)
                candidate, at = self._residual(trial, xyz, rot)
                if candidate @ candidate < cost:
                    break
                damping *= 4
            else:
                break
            improvement = cost - candidate @ candidate
            q, residual, point, cost = trial, candidate, at, candidate @ candidate
            damping = max(damping / 3, 1e-6)
            if improvement < 1e-9:
                break
        self._residual(q, xyz, rot)
        return cost, q


class Hand:
    """Arm overlay and finger targets for one grasp, kept between stages."""

    def __init__(self, ctx):
        from skills import ARMS

        self.ctx, self.ik = ctx, HandIK(ctx.env)
        self.left = ctx.lib["idle"].joints[:, ARMS[0::2]].mean(0)
        self.offset = np.zeros(3)   # tracking correction, pelvis heading axes

    def pose(self, xyz, yaw=None):
        """Arm overlay values placing the grasp point at world ``xyz``, palm axes at ``yaw``."""
        from skills import ARMS

        ctx = self.ctx
        yaw = ctx.env.pose()[3] if yaw is None else yaw
        over = ctx.player.s.over
        start = over[1][1::2] if over is not None else NOMINAL
        q = np.empty(len(ARMS))
        target = np.asarray(xyz) + heading(ctx.env.pose()[3]) @ self.offset
        q[0::2], q[1::2] = self.left, self.ik.solve(target, heading(yaw), start)
        return q

    def reach(self, phase, xyz, ticks, fingers=None, yaw=None, refine=0):
        """Ramp the grasp point to world ``xyz``, then refine on its measured position."""
        self.ramp(phase, self.pose(xyz, yaw), ticks, fingers)
        for _ in range(refine):
            self.correct(xyz)
            self.ramp(phase, self.pose(xyz, yaw), 15)
        if DEBUG:
            p = self.ctx.env.pose()
            rel = lambda v: np.round((np.asarray(v) - p[:3]) @ heading(p[3]), 3)
            print(f"   reach {phase}: target {rel(xyz)} ik {rel(self.ik.grasp(self.ik.d)[0])} "
                  f"measured {rel(self.ik.grasp()[0])} offset {np.round(self.offset, 3)} "
                  f"q {np.round(self.ctx.player.s.over[1][1::2], 2)}")

    def ramp(self, phase, q, ticks, fingers=None):
        """Smoothly move the arm overlay and, optionally, the right fingers."""
        from skills import ARMS

        ctx, env = self.ctx, self.ctx.env
        ctx.set_phase(phase)
        player = ctx.player
        if player.s.over is None or player.s.ow == 0:
            player.overlay(ARMS, q, seconds=ticks * DT)
            start = None
        else:
            start = player.s.over[1].copy()
        hand = env.hand_targets[:6].copy()
        for k in range(1, ticks + 1):
            a = k / ticks
            a = a * a * (3 - 2 * a)
            if start is not None:
                player.overlay(ARMS, start + a * (q - start))
            if fingers is not None:
                env.hand_targets[:6] = hand + a * (np.asarray(fingers) - hand)
            ctx.tick()

    def release(self, xyz):
        """Stop squeezing, then open the thumb before the fingers.

        Blocked fingers rest near half closure and blocked thumbs near none, so
        one shared ramp would free the fingers first and the thumb would push
        the object over. Opening takes 0.45 s in all."""
        env = self.ctx.env
        ids = env.m.actuator_trnid[env.hand_actuators[:6], 0]
        held = env.d.qpos[env.m.jnt_qposadr[ids]]
        # The pad stops the hand above ``xyz``, the lowering target. Part of the
        # tracking correction held the object up, so the unloaded arm springs
        # upward. Keep lowering the target while the digits open: any remaining
        # drag then presses the object onto the pad.
        self.ramp("release", self.ctx.player.s.over[1], 5, np.r_[held[:5], OPEN[5]])
        for k, (target, ticks) in enumerate(((np.r_[held[:4], OPEN[4:]], 8), (OPEN, 10))):
            self.ramp("release", self.pose(np.asarray(xyz) + [0., 0., RELEASE_DZ * (k + 1) / 2]), ticks, target)

    def fingers(self, phase, target, seconds):
        self.ramp(phase, self.ctx.player.s.over[1], max(1, int(seconds / DT)), target)

    def correct(self, xyz, ticks=12):
        """Average the measured grasp point error with the overlay held."""
        ctx = self.ctx
        error = np.zeros(3)
        for _ in range(ticks):
            ctx.tick()
            error += (np.asarray(xyz) - self.ik.grasp()[0]) / ticks
        step = heading(ctx.env.pose()[3]).T @ error
        self.offset += step * min(1., .05 / max(np.linalg.norm(step), 1e-9))
        self.offset *= min(1., .08 / max(np.linalg.norm(self.offset), 1e-9))
        return error


def bearing(ctx, xy):
    x, y, _ = ctx.pose()
    return float(np.arctan2(xy[1] - y, xy[0] - x))


def walk_to(ctx, goal, face, gait="walk", stop=.10):
    """Short-gait walk to a pelvis goal, then turn on the spot to ``face``."""
    from player import Command, wrap
    from seat_staging import _short_gait
    from skills import to_idle, turn_to

    goal = np.asarray(goal, float)
    if np.linalg.norm(goal - ctx.pose()[:2]) > stop + .04:
        turn_to(ctx, bearing(ctx, goal), tol=.03)
        clip = _short_gait(ctx, gait)
        end, start = clip.loop_point()
        ctx.player.switch(clip, start, blend=16)
        best = np.inf
        for _ in range(900):
            distance = float(np.linalg.norm(goal - ctx.pose()[:2]))
            if distance <= stop or distance > best + .05:
                break
            best = min(best, distance)
            if ctx.player.index >= end:
                ctx.player.switch(clip, start, 12)
            error = wrap(bearing(ctx, goal) - ctx.pose()[2])
            ctx.tick(Command(omega=float(np.clip(2. * error, -.45, .45))))
        to_idle(ctx, .65, 12)
    turn_to(ctx, face, tol=.02)
    ctx.hold(.3)


def step(ctx, distance, face):
    """Short-gait steps straight ahead (or back, if negative) along ``face``."""
    from player import Command, wrap
    from seat_staging import _short_gait
    from skills import to_idle, turn_to

    if abs(distance) < .04:
        return
    start = ctx.pose()[:2].copy()
    axis = heading(face)[:2, 0]
    clip = _short_gait(ctx, "walk" if distance > 0 else "back")
    end, loop = clip.loop_point()
    ctx.player.switch(clip, loop, blend=16)
    # Stop short: the gait coasts about 5 cm into the stance.
    for _ in range(300):
        if abs(axis @ (ctx.pose()[:2] - start)) >= abs(distance) - .05:
            break
        if ctx.player.index >= end:
            ctx.player.switch(clip, loop, 12)
        ctx.tick(Command(omega=float(np.clip(1.5 * wrap(face - ctx.pose()[2]), -.45, .45))))
    to_idle(ctx, .65, 12)
    turn_to(ctx, face, tol=.02)
    ctx.hold(.3)


def sidestep(ctx, goal, face, stop=.06):
    """Step left along the heading's lateral axis until the pelvis is abreast of ``goal``."""
    from player import Command, wrap
    from seat_staging import _short_gait
    from skills import to_idle, turn_to

    clip = _short_gait(ctx, "side")
    end, start = clip.loop_point()
    ctx.player.switch(clip, start, blend=20)
    for _ in range(600):
        x, y, yaw = ctx.pose()
        if (heading(face)[:2, :2].T @ (goal - [x, y]))[1] < stop:
            break
        if ctx.player.index >= end:
            ctx.player.switch(clip, start, 12)
        ctx.tick(Command(omega=float(np.clip(1.5 * wrap(face - yaw), -.45, .45))))
    to_idle(ctx, .85, blend=15)
    turn_to(ctx, face, tol=.02)
    ctx.hold(.3)


def standoff(xyz, face):
    return np.asarray(xyz[:2], float) - heading(face)[:2, :2] @ STANDOFF


def body(ctx, rel):
    """World point from pelvis heading-frame coordinates."""
    p = ctx.env.pose()
    return np.r_[p[:2], p[2]] + heading(p[3]) @ rel


READY = np.array([.16, -.19, .16])     # grasp point, relative to the pelvis, hand raised and clear
CARRY = np.array([.40, -.10, .19])
STOW = np.array([.30, -.12, .12])
RAISE = np.array([.36, -.10, 0.])
CLEAR = .25        # stand-off margin while carrying past the stands


def dex_pick(ctx, xyz, evidence):
    xyz = np.asarray(xyz, float)
    hand = ctx.dex = Hand(ctx)
    pose = ctx.env.pose()
    # A retry starts beside the stand: keep the stance when the object is in reach.
    rel = heading(pose[3])[:2, :2].T @ (xyz[:2] - pose[:2])
    near = bool(.25 <= rel[0] <= .45 and -.16 <= rel[1] <= .04)
    face = pose[3] if near else bearing(ctx, xyz)
    ctx.set_phase("align")
    ctx.hold(.3)
    from skills import turn_to
    if not near:
        turn_to(ctx, bearing(ctx, standoff(xyz, face)), tol=.03)
    # Raise the open hand before entering the stand's footprint. The tracker
    # lets a raised hand sag up to 8 cm: refine, or the pinky drags on the top.
    hand.reach("raise hand", body(ctx, READY), 45, OPEN, refine=1)
    # That correction belongs to this pose alone; the grasp learns its own.
    hand.offset[:] = 0.
    ctx.set_phase("approach")
    if not near:
        walk_to(ctx, standoff(xyz, face), face)
    yaw = ctx.env.pose()[3]
    # Slide in level: the pre-shaped thumb clears the object's back by 1.5 cm.
    side = heading(yaw) @ [0., -.10, ALIGN_DZ + .01]
    hand.reach("pre-shape", xyz + side, 40, OPEN, yaw)
    ctx.hold(.3)
    hand.reach("pre-grasp", xyz + side, 1, yaw=yaw, refine=2)
    hand.reach("align", xyz + [0., 0., ALIGN_DZ], 35, yaw=yaw, refine=ALIGN_REFINE)
    ctx.hold(.3)
    hand.fingers("close", CLOSED, .45)
    ctx.hold(.3)
    # Preload check from the hand's own sensors, before any lift.
    tactile = ctx.env.tactile
    shot = tactile.snapshot()
    if not grasp_confirmed(shot):
        tactile.reflex["last_event"] = "GRASP_INSUFFICIENT_CONTACTS"
        # Reopen, back out along the approach, then up to the ready pose.
        hand.fingers("reopen", OPEN, .35)
        hand.ramp("retract", hand.pose(xyz + side, yaw), 30)
        hand.ramp("retract", hand.pose(body(ctx, READY)), 35, OPEN)
        ctx.hold(.3)
        ctx.dex = None
        return {"success": False, "grasp_event": "GRASP_INSUFFICIENT_CONTACTS", "tactile": shot}
    tactile.reflex["last_event"] = "GRASP_CONFIRMED"
    # Up and over the stand: the elbow cannot raise the hand close to the body.
    hand.reach("lift", xyz + heading(yaw) @ [.06, 0., .13], 45, yaw=yaw, refine=2)
    hand.reach("tuck", body(ctx, CARRY), 45, refine=1)
    ctx.hold(.4)
    return {"success": tactile.snapshot()["opposed_contact"], "grasp_event": "GRASP_CONFIRMED", "tactile": shot}


def dex_place(ctx, target, local, evidence):
    from player import Command
    from seat_staging import _short_gait
    from skills import ARMS, to_idle

    target = np.asarray(target, float)
    hand = ctx.dex
    face = ctx.env.pose()[3]
    goal = standoff(target, face)
    # Keep the object clear of both stand edges: leave the source stand, cross
    # behind the stands, raise the object above the target, then step in.
    back = goal - heading(face)[:2, 0] * CLEAR
    ctx.set_phase("back off")
    step(ctx, -CLEAR, face)
    # Closer to the body, the carried object bobs less while walking.
    hand.reach("stow", body(ctx, STOW), 35, refine=1)
    if not local:
        # Walking swings the object in the hand: squeeze for the carry.
        hand.fingers("squeeze", CARRY_GRIP, .3)
    ctx.set_phase("carry")
    ctx.on_tick = SlipMonitor(ctx.env.tactile)
    try:
        if local and (heading(face)[:2, :2].T @ (back - ctx.pose()[:2]))[1] > 0:
            sidestep(ctx, back, face)
        else:
            walk_to(ctx, back, face)
        rest = target + [0., 0., .06]
        # Lift in place, clear of the stand edge, before stepping in.
        hand.reach("raise", np.r_[body(ctx, RAISE)[:2], rest[2] + .10], 40, refine=1)
    finally:
        ctx.on_tick = None
    if not local or ctx.env.tactile.reflex["slip_arrests"]:
        hand.fingers("regrip", CLOSED, .3)
    ctx.set_phase("step in")
    walk_to(ctx, goal, face, stop=.12)
    yaw = ctx.env.pose()[3]
    hand.ramp("extend", hand.pose(rest + [0., 0., .07], yaw), 30)
    # Lower until the base rests on the pad, at the seat the grasp commanded.
    seat = rest + [0., 0., ALIGN_DZ + PRESS]
    hand.reach("lower", seat, 40, yaw=yaw, refine=1)
    ctx.hold(.25)
    hand.release(seat)
    ctx.hold(.2)
    # The open thumb still stands behind the object: draw the hand straight
    # back along the palm before moving it aside.
    point = hand.ik.grasp()[0]
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ [-.09, -.01, .01], yaw), 30)
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ [-.12, -.08, .06], yaw), 25)
    hand.ramp("retract", hand.pose(body(ctx, READY)), 35, REST)
    ctx.set_phase("step back")
    gait = _short_gait(ctx, "back")
    ctx.player.switch(gait, gait.loop_point()[1], 15)
    for _ in range(70):
        if np.linalg.norm(target[:2] - ctx.pose()[:2]) > .62:
            break
        ctx.tick(Command())
    to_idle(ctx, .45, blend=14)
    ctx.player.overlay(ARMS, None, seconds=.9)
    ctx.set_phase("release arm")
    # Let a released object stop rocking before the skill reports done.
    ctx.hold(1.6)
    ctx.dex = None
    # Released: no zone of the hand still touches anything.
    return not any(zone["active"] for zone in ctx.env.tactile.zones().values())


def _xyz(value):
    return (isinstance(value, list) and len(value) == 3
            and all(type(x) in (float, int) and np.isfinite(x) and -100 < x < 100 for x in value))


def valid_goal(goal):
    if not isinstance(goal, dict):
        return False
    name = goal.get("subtask")
    if name == "turn_to":
        yaw = goal.get("yaw_rad")
        return (goal.keys() == {"subtask", "yaw_rad"} and type(yaw) in (int, float)
                and -np.pi <= yaw <= np.pi)
    allowed = {"dex_pick": {"obj_xyz"}, "dex_place": {"target_xyz", "local"}}.get(name)
    if allowed is None or goal.keys() - {"subtask", "finish", *allowed}:
        return False
    if any(key in goal and not isinstance(goal[key], bool) for key in ("local", "finish")):
        return False
    return all(_xyz(goal[key]) for key in ("obj_xyz", "target_xyz") if key in goal)


def stage(ctx, goal, evidence):
    name = goal["subtask"]
    if name == "turn_to":
        from .locomanip import stage as turn

        return turn(ctx, goal, evidence)
    layout = ctx.env.layout
    # Results carry only what the robot measures. The simulator's verdict on the
    # object (DexterousEvidence) is added by the backend under "judge".
    tactile = ctx.env.tactile
    if name == "dex_pick":
        if getattr(ctx, "dex", None) is not None:
            return {"subtask": name, "success": False, "note": "the right hand is already holding"}
        outcome = dex_pick(ctx, goal.get("obj_xyz", layout["dex_object"]["pos"]), evidence)
        return {"subtask": name, **outcome}
    if getattr(ctx, "dex", None) is None or not tactile.snapshot()["opposed_contact"]:
        return {"subtask": name, "success": False, "note": "no opposed five-finger grasp"}
    local = goal.get("local", evidence.task == "dex_pick_place")
    ok = dex_place(ctx, goal.get("target_xyz", layout["target_pad"]["pos"]), local, evidence)
    return {"subtask": name, "success": ok, "tactile": tactile.snapshot()}


def execute(ctx, evidence):
    """Full-task action uses the same motions as independent stage actions."""
    from .campaign import execute_subtask

    attempts = []
    if evidence.task == "door_dex_pick_place":
        attempts.append(execute_subtask(ctx, "sidewalk", evidence))
    for name in ("dex_pick", "dex_place"):
        if attempts and not attempts[-1]["success"]:
            break
        attempts.append(stage(ctx, {"subtask": name}, evidence))
    return attempts[-1]["success"], {"attempts": attempts}
