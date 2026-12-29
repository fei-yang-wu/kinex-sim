"""Newton physics for one G1 episode: MuJoCo-Warp solver, frozen tracker, procedural world.

One 20 ms control tick: the tracker reads the measured state (joint angles and
velocities, projected gravity and angular velocity from the IMU, the
reference window), returns 29 joint targets, and Newton integrates ten 2 ms
substeps with position actuators (the bundle's kp, kd, armature and effort
limits). The hands' twelve servos follow ``hand_targets``.

Three corrections make Newton's MJCF import match the tracker's training
body exactly (see README): self-collision within the articulation is off and
the shape gap is zero (HALO's scene excludes those pairs), inertials come
from the compiled MuJoCo model (Newton otherwise fills a weightless body
with 1000 kg/m^3 of mesh volume), and joint targets are indexed by
coordinate.

Hardware boundary: `tactile()` reports only what an Inspire RH56DFTP measures
(per-zone normal force and centre of pressure, digit angles, servo targets,
stall); `evaluation()` holds object poses and object-filtered forces for the
offline judge and is never an input to control.
"""
import math
import os
import tempfile
from pathlib import Path

import mujoco as mj
import numpy as np

from . import assets, model as robot_model
from .tracker import Tracker

SUBSTEPS = 10
PERIOD = .02
ZONES = ("thumb", "index", "middle", "ring", "pinky", "palm")
DIGITS = ("pinky", "ring", "middle", "index", "thumb_pitch", "thumb_yaw")
ACTIVE_N = .4
STALL_RAD = .08
MOVING_RAD_S = .25
CLOSED_RAD = (.3, .3, .3, .3, .2, np.inf)
OBJECT_FRICTION = (1.2, .02, .002)


def yaw_of_wxyz(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def quat_yaw(yaw):
    """xyzw quaternion of a heading."""
    return np.array([0., 0., math.sin(yaw / 2), math.cos(yaw / 2)])


def rotate_inv(q_wxyz, v):
    w, x, y, z = q_wxyz
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    return R.T @ v


def zone_of(body, side="right"):
    """Tactile zone of a hand body name of one side, or None."""
    p = "R_" if side == "right" else "L_"
    if not body.startswith(p):
        return None
    if body == f"{p}hand_base_link":
        return "palm"
    for zone in ZONES[:5]:
        if body.startswith(f"{p}{zone}"):
            return zone
    return None


HAND = {"right": slice(0, 6), "left": slice(6, 12)}


class Episode:
    """Newton model, solver and state of one procedural world."""

    def __init__(self, world, device="cuda:0"):
        import newton
        import warp as wp

        self.wp, self.newton = wp, newton
        wp.config.quiet = True
        self.world = world
        base = assets.root()
        self.tracker = Tracker(base / assets.BUNDLE)
        contract = self.tracker.contract()
        self.joint_names = list(contract["isaac_joint_names"])
        spec = robot_model.robot_spec()
        self.cpu = robot_model.compile_cpu(spec)          # kinematic mirror, never stepped
        self.cpu_data = mj.MjData(self.cpu)
        cache = Path(os.environ.get("KINEX_SIM_RUN_DIR") or tempfile.gettempdir()) / "g1_newton"
        cache.mkdir(parents=True, exist_ok=True)
        xml = cache / f"robot_{os.getpid()}.xml"
        xml.write_text(spec.to_xml())

        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.default_shape_cfg.gap = 0.0
        builder.add_mjcf(str(xml), floating=True, enable_self_collisions=False)
        xml.unlink()
        self._match_inertials(builder)
        labels = [label.split("/")[-1] for label in builder.joint_label]
        self.joint_index = {name: i for i, name in enumerate(labels)}
        q_start, qd_start = list(builder.joint_q_start), list(builder.joint_qd_start)
        self.body_coord = np.array([q_start[self.joint_index[n]] for n in self.joint_names])
        self.body_dof = np.array([qd_start[self.joint_index[n]] for n in self.joint_names])
        for k, dof in enumerate(self.body_dof):
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            builder.joint_target_ke[dof] = contract["stiffness"][k]
            builder.joint_target_kd[dof] = contract["damping"][k]
            builder.joint_effort_limit[dof] = contract["effort_limit"][k]
            builder.joint_armature[dof] = contract["armature"][k]
        self.hand_names = robot_model.hand_actuators()
        self.hand_coord = np.array([q_start[self.joint_index[n]] for n in self.hand_names])
        self.hand_dof = np.array([qd_start[self.joint_index[n]] for n in self.hand_names])
        self.robot_bodies = len(builder.body_label)
        self.robot_body_names = frozenset(label.split("/")[-1] for label in builder.body_label)
        self.body_names = [label.split("/")[-1] for label in builder.body_label]
        # The CPU mirror's qpos address of every Newton coordinate of the robot.
        free = int(newton.JointType.FREE)
        base = next(i for i, kind in enumerate(builder.joint_type) if int(kind) == free)
        self.mirror = []
        for name, i in self.joint_index.items():
            if i == base:
                continue
            try:
                jid = self.cpu.joint(name).id
            except KeyError:        # fixed joints Newton adds for welded bodies carry no coordinate
                continue
            self.mirror.append((q_start[i], self.cpu.jnt_qposadr[jid]))
        self.mirror = np.array(self.mirror)
        self.base_coord, self.base_dof = q_start[base], qd_start[base]

        builder.add_ground_plane()
        self.objects, self.kinematic, self.props = self._add_world(builder, world)
        shape_labels = [str(label).split("/")[-1] for label in builder.shape_label]
        self.model = builder.finalize(device=device)
        # GPU MuJoCo-Warp by default. Its contact and constraint reductions use floating-point atomics, so two
        # runs of one seed agree to ~1e-3 rad over seconds, not bit for bit (Warp's deterministic atomics
        # need a > 2^31-entry workspace for this model). G1_NEWTON_SOLVER=cpu steps the same converted model
        # with CPU MuJoCo: bitwise repeatable, for offline evaluation.
        self.cpu_solver = os.environ.get("G1_NEWTON_SOLVER", "warp") == "cpu"
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, use_mujoco_cpu=self.cpu_solver, integrator="euler", cone="elliptic", impratio=100.,
            njmax=int(os.environ.get("G1_NEWTON_NJMAX", 400)), nconmax=int(os.environ.get("G1_NEWTON_NCONMAX", 96)))
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        # Ten substeps as one CUDA graph (an even count: the state buffers end where they began).
        self.graph = None
        if (wp.get_device(device).is_cuda and not self.cpu_solver
                and os.environ.get("G1_NEWTON_GRAPH", "1") != "0"):
            self._substeps()
            with wp.ScopedCapture(device=device) as capture:
                self._substeps()
            self.graph = capture.graph
        self.mj_conv = self.solver.mj_model
        self.mj_conv_data = mj.MjData(self.mj_conv)
        # Converted geom -> Newton shape -> body name (robot MJCF names, world labels, "world").
        names = [label.split("/")[-1] for label in builder.body_label]
        shape_body = self.model.shape_body.numpy()
        geom_shape = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        # Static shapes are named "world:<label>" (tables, walls, obstacles) for the offline judge.
        self._geom_body = [names[shape_body[s]] if s >= 0 and shape_body[s] >= 0
                           else ("world:" + shape_labels[s] if s >= 0 else "world") for s in geom_shape]
        # The grafted Inspire servos are MJCF position actuators: Newton drives them from control.mujoco.ctrl
        # (MJCF actuator order). The 29 body actuators of HALO's scene are zero-gain motors at zero control.
        self.hand_ctrl = np.array([self.cpu.actuator(n).id for n in self.hand_names])
        self.hand_targets = np.zeros(12)
        # Per-digit grip force limit (N m at the driven joint), as the RH56DFTP's per-finger force threshold
        # sets it: the servo's target never leads its measured angle by more than limit / kp.
        self.hand_force = np.full(12, 1.)
        self.hand_targets[[5, 11]] = 0.
        self.delta = None
        self.steps = 0
        self._synced = -1
        self._last_q = None
        self.torso = self.cpu.body("torso_link").id
        q_start = self.model.joint_q_start.numpy()
        self.prop_coord = {name: int(q_start[self._joint_of_body(b)]) for name, b in self.props.items()}
        self.events = {e.get("prop") or e.get("mannequin"): dict(e, t0=None) for e in world.get("events", ())}
        self._lift_xy = None

    # ----------------------------------------------------------------- build
    def _match_inertials(self, builder):
        wp = self.wp
        cpu = robot_model.compile_cpu(robot_model.robot_spec())
        for i, label in enumerate(builder.body_label):
            name = label.split("/")[-1]
            try:
                j = cpu.body(name).id
            except KeyError:
                continue
            R = np.zeros(9)
            mj.mju_quat2Mat(R, cpu.body_iquat[j])
            R = R.reshape(3, 3)
            inertia = R @ np.diag(cpu.body_inertia[j]) @ R.T
            mass = float(cpu.body_mass[j])
            builder.body_mass[i] = mass
            builder.body_com[i] = wp.vec3(*cpu.body_ipos[j])
            builder.body_inertia[i] = wp.mat33(*inertia.ravel())
            builder.body_inv_mass[i] = 1. / mass if mass > 0 else 0.
            builder.body_inv_inertia[i] = wp.mat33(*np.linalg.inv(inertia).ravel()) if mass > 0 else wp.mat33(0.)

    def _add_world(self, builder, world):
        """Static architecture and furniture, free objects and kinematic mannequins."""
        newton, wp = self.newton, self.wp
        static = newton.ModelBuilder.ShapeConfig(mu=.9, gap=0.)
        objects, kinematic = {}, {}

        def xform(pos, yaw=0.):
            return wp.transform(wp.vec3(*map(float, pos)), wp.quat(*map(float, quat_yaw(yaw))))

        for box in world["static_boxes"]:
            builder.add_shape_box(-1, xform=xform(box["pos"], box.get("yaw", 0.)), hx=box["half"][0],
                                  hy=box["half"][1], hz=box["half"][2], cfg=static, label=box["name"])
        for obj in world["objects"]:
            cfg = newton.ModelBuilder.ShapeConfig(mu=OBJECT_FRICTION[0], mu_torsional=OBJECT_FRICTION[1],
                                                  mu_rolling=OBJECT_FRICTION[2], gap=0., density=0.)
            half = np.asarray(obj["half"], float)
            body = builder.add_body(xform=xform(obj["pos"], obj.get("yaw", 0.)), mass=obj["mass"],
                                    inertia=wp.mat33(*np.diag(self._box_inertia(obj)).ravel()),
                                    label=obj["name"], lock_inertia=True)
            if obj["shape"] == "cylinder":
                builder.add_shape_cylinder(body, radius=float(half[0]), half_height=float(half[2]), cfg=cfg,
                                           label=obj["name"])
            else:
                builder.add_shape_box(body, hx=float(half[0]), hy=float(half[1]), hz=float(half[2]), cfg=cfg,
                                      label=obj["name"])
            objects[obj["name"]] = body
        for person in world["mannequins"]:
            body = builder.add_body(xform=xform(person["path"][0][:2] + [0.], 0.), mass=60., is_kinematic=True,
                                    label=person["name"], lock_inertia=True,
                                    inertia=wp.mat33(*np.diag([8., 8., 1.]).ravel()))
            builder.add_shape_capsule(body, xform=xform([0., 0., .87]), radius=.19, half_height=.68,
                                      cfg=static, label=person["name"])
            kinematic[person["name"]] = body
        props = {}
        for prop in world.get("props", ()):
            joint = prop["joint"]
            parts = prop["parts"]
            ext = np.max([np.abs(p["pos"]) + p["half"] for p in parts], 0)
            mass = float(prop.get("mass", 1.))
            inertia = np.diag(mass * (np.array([ext[1] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[2] ** 2,
                                                ext[0] ** 2 + ext[1] ** 2])) / 3)
            if joint["type"] == "kinematic":
                body = builder.add_body(xform=xform(prop["pos"], prop["yaw"]), mass=mass, is_kinematic=True,
                                        label=prop["name"], lock_inertia=True, inertia=wp.mat33(*inertia.ravel()))
                kinematic[prop["name"]] = body
            else:
                body = builder.add_link(xform=xform(prop["pos"], prop["yaw"]), mass=mass, label=prop["name"],
                                        lock_inertia=True, inertia=wp.mat33(*inertia.ravel()))
                spring = float(joint.get("stiffness", 0.))
                j = builder.add_joint_prismatic(
                    -1, body, parent_xform=xform(prop["pos"], prop["yaw"]), child_xform=wp.transform_identity(),
                    axis=wp.vec3(*map(float, joint["axis_local"])), limit_lower=float(joint["lower"]),
                    limit_upper=float(joint["upper"]), damping=float(joint.get("damping", 0.)),
                    friction=float(joint.get("friction", 0.)), armature=.01,
                    target_ke=spring, target_kd=0., target_pos=0.,
                    actuator_mode=newton.JointTargetMode.POSITION if spring > 0 else None,
                    label=f"{prop['name']}_slide", collision_filter_parent=True)
                builder.add_articulation([j], label=prop["name"])
                props[prop["name"]] = body
            cfg = newton.ModelBuilder.ShapeConfig(mu=.9, gap=0., density=0.)
            for k, part in enumerate(parts):
                if part.get("visual"):
                    continue
                h = part["half"]
                if part.get("shape") == "cylinder":
                    builder.add_shape_cylinder(body, xform=xform(part["pos"]), radius=float(h[0]),
                                               half_height=float(h[2]), cfg=cfg, label=f"{prop['name']}_{k}")
                else:
                    builder.add_shape_box(body, xform=xform(part["pos"]), hx=float(h[0]), hy=float(h[1]),
                                          hz=float(h[2]), cfg=cfg, label=f"{prop['name']}_{k}")
        return objects, kinematic, props

    @staticmethod
    def _box_inertia(obj):
        m = obj["mass"]
        if obj["shape"] == "cylinder":
            r, _, h = obj["half"]
            return [m * (3 * r * r + 4 * h * h) / 12, m * (3 * r * r + 4 * h * h) / 12, m * r * r / 2]
        x, y, z = 2 * np.asarray(obj["half"])
        return [m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12]

    # ----------------------------------------------------------------- state
    def reset(self, bank_pose, mannequin_t=0.):
        """Robot at a bank-layout reference frame (xyz, wxyz, 29 joints), at rest; fingers open."""
        q = self.model.joint_q.numpy().copy()
        b = self.base_coord
        w, x, y, z = bank_pose[3:7]
        q[b:b + 7] = [bank_pose[0], bank_pose[1], bank_pose[2] + .005, x, y, z, w]
        q[self.body_coord] = bank_pose[7:]
        q[self.hand_coord] = 0.
        self.state.joint_q.assign(q)
        self.state.joint_qd.zero_()
        self.next_state.joint_q.assign(q)
        self.next_state.joint_qd.zero_()
        target = q.copy()
        self.control.joint_target_q.assign(target.astype(np.float32))
        self.newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.tracker.reset()
        self.steps = 0
        self.move_mannequins(mannequin_t)
        self._read()

    def _read(self):
        self._q = self.state.joint_q.numpy()
        self._qd = self.state.joint_qd.numpy()
        self._body_q = None

    def body_q(self):
        if self._body_q is None:
            self._body_q = self.state.body_q.numpy()
        return self._body_q

    def base(self):
        """Pelvis position and wxyz orientation (state estimate: odometry + IMU on hardware)."""
        b = self.base_coord
        x, y, z, w = self._q[b + 3:b + 7]
        return self._q[b:b + 3].copy(), np.array([w, x, y, z])

    def pose(self):
        p, q = self.base()
        return np.array([p[0], p[1], p[2], yaw_of_wxyz(q)])

    def bank_pose(self):
        p, q = self.base()
        return np.r_[p, q, self._q[self.body_coord]]

    def joints(self):
        return self._q[self.body_coord].copy(), self._qd[self.body_dof].copy()

    def hand_joints(self):
        return self._q[self.hand_coord].copy(), self._qd[self.hand_dof].copy()

    def tilt_deg(self, body=None):
        if body is None:
            _, q = self.base()
            g = rotate_inv(q, np.array([0., 0., -1.]))
            return float(np.degrees(np.arccos(np.clip(-g[2], -1, 1))))
        d = self.kinematics()
        return float(np.degrees(np.arccos(np.clip(d.xmat[body][8], -1, 1))))

    def top_z(self):
        d = self.kinematics()
        return float(d.xpos[self.cpu.body("torso_link").id][2] + .55)

    def kinematics(self):
        """The CPU mirror at the measured configuration (forward kinematics only)."""
        if self._synced != self.steps:
            d = self.cpu_data
            p, q = self.base()
            d.qpos[:3], d.qpos[3:7] = p, q
            d.qpos[self.mirror[:, 1]] = self._q[self.mirror[:, 0]]
            mj.mj_kinematics(self.cpu, d)
            mj.mj_comPos(self.cpu, d)
            mj.mj_camlight(self.cpu, d)
            self._synced = self.steps
        return self.cpu_data

    # --------------------------------------------------------------- control
    def move_mannequins(self, t):
        """Kinematic bodies at time t: walking mannequins and scenario props (SIMULATION-ONLY scenario logic)."""
        if not self.kinematic:
            return
        q = self.state.joint_q.numpy()
        q_start = self.model.joint_q_start.numpy()
        for person in self.world["mannequins"]:
            event = self.events.get(person["name"])
            if person.get("once"):
                xy, yaw = crossing_pose(person, None if event is None else event["t0"], t)
            else:
                xy, yaw = mannequin_pose(person, t)
            j = q_start[self._joint_of_body(self.kinematic[person["name"]])]
            q[j:j + 7] = [xy[0], xy[1], 0., *quat_yaw(yaw)]
        for prop in self.world.get("props", ()):
            if prop["joint"]["type"] != "kinematic":
                continue
            event = self.events.get(prop["name"])
            xyz = np.array(prop["pos"], float) + [0., 0., .001]
            if event is not None and event["t0"] is not None:
                s = np.clip((t - event["t0"] - event.get("delay_s", 0.)) / event["duration_s"], 0., 1.)
                s = s * s * (3 - 2 * s)
                xyz[:2] += s * np.asarray(event["delta"])
            j = q_start[self._joint_of_body(self.kinematic[prop["name"]])]
            q[j:j + 7] = [*xyz, *quat_yaw(prop["yaw"])]
        self.state.joint_q.assign(q)
        self.next_state.joint_q.assign(q)

    def scenario(self):
        """SIMULATION-ONLY scenario triggers (the world's scripted disturbances), checked once per tick.

        A trigger fires once the target object is carried (supported by the robot alone) and, for a
        crossing pedestrian, once the robot comes within the trigger radius of the crossing point. The robot
        program never sees this logic; it only perceives the consequences with its cameras."""
        if not self.events:
            return
        if all(e["t0"] is not None for e in self.events.values()) or self.steps % 5:
            return
        lifted = self.carried("target_object")
        here = np.asarray(self.pose()[:2], float)
        last, self._scenario_xy = getattr(self, "_scenario_xy", None), here
        velocity = np.zeros(2) if last is None else (here - last) / (5 * PERIOD)
        speed = float(np.linalg.norm(velocity))
        for event in self.events.values():
            if event["t0"] is not None:
                continue
            if not lifted:
                return
            if self._lift_xy is None:
                self._lift_xy = self.pose()[:2]
            trigger = event["trigger"]
            if "near" in trigger and math.dist(self.pose()[:2], trigger["near"]) > trigger["radius"]:
                continue
            if trigger.get("moving") and speed < .12:
                continue        # a crossing starts only while the robot walks ...
            if trigger.get("toward") and "near" in trigger:
                ahead = np.asarray(trigger["near"], float) - here
                if velocity @ ahead < .7 * speed * np.linalg.norm(ahead):
                    continue    # ... toward the crossing point (the carry, not a look-around step)
            if "away" in trigger and math.dist(self.pose()[:2], self._lift_xy) < trigger["away"]:
                continue
            event["t0"] = self.steps * PERIOD

    def _joint_of_body(self, body):
        child = self.model.joint_child.numpy()
        return int(np.flatnonzero(child == body)[0])

    def step(self, window):
        """One tick on an 11-frame bank-layout reference window; returns the encoder code."""
        p, quat = self.base()
        q, qd = self.joints()
        b = self.base_dof
        ang_world = self._qd[b + 3:b + 6]
        wire = np.concatenate([window[:, 7:], window[:, :3], window[:, [4, 5, 6, 3]]], 1)
        target, z = self.tracker.step(q, qd, rotate_inv(quat, np.array([0., 0., -1.])), rotate_inv(quat, ang_world),
                                      quat[[1, 2, 3, 0]], wire, self.delta)
        self.apply(target)
        return z

    def apply(self, body_targets):
        targets = self.control.joint_target_q.numpy()
        targets[self.body_coord] = body_targets
        self.control.joint_target_q.assign(targets)
        ctrl = self.control.mujoco.ctrl.numpy()
        q = self._q[self.hand_coord]
        lead = self.hand_force / robot_model.FINGER_KP
        ctrl[self.hand_ctrl] = np.clip(self.hand_targets, q - lead, q + lead)
        self.control.mujoco.ctrl.assign(ctrl)
        self.scenario()
        if self.kinematic:
            self.move_mannequins((self.steps + 1) * PERIOD)
        if self.graph is not None:
            self.wp.capture_launch(self.graph)
        else:
            self._substeps()
        self.steps += 1
        self._read()

    def _substeps(self):
        for _ in range(SUBSTEPS):
            self.state.clear_forces()
            self.solver.step(self.state, self.next_state, self.control, None, PERIOD / SUBSTEPS)
            self.state, self.next_state = self.next_state, self.state

    # --------------------------------------------------------------- sensing
    def contacts(self):
        """Converted-model contacts of the last substep: [(body1, body2, force_n, world point)]."""
        if getattr(self, "_contact_step", -1) == self.steps:
            return self._contact_cache
        out = []
        if self.cpu_solver:
            m, d = self.solver.mj_model, self.solver.mj_data
            buf = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                mj.mj_contactForce(m, d, i, buf)
                g1, g2 = c.geom          # MuJoCo-Warp fills `geom`; the legacy geom1/geom2 stay zero
                out.append((self._geom_body[g1], self._geom_body[g2], float(buf[0]), c.pos.copy()))
        else:
            # Read active contacts and normal constraint forces directly from MuJoCo-Warp device arrays.
            # Avoids mjw.get_data_into(), which copies ~60 unrelated arrays and hits an island-remap
            # IndexError in mujoco_warp 4.1.0 when constraint counts shrink across steps.
            import mujoco_warp as mjw
            md = self.solver.mjw_data
            nacon = min(int(md.nacon.numpy()[0]), md.naconmax)
            if nacon > 0:
                wid = md.contact.worldid.numpy()[:nacon]
                ctype = md.contact.type.numpy()[:nacon]
                ct = getattr(mjw, "ContactType", None) or __import__(
                    "mujoco_warp._src.types", fromlist=["ContactType"]).ContactType
                mask = (wid == 0) & ((ctype & (ct.CONSTRAINT | ct.PASSIVE)) != 0)
                if np.any(mask):
                    geoms = md.contact.geom.numpy()[:nacon][mask]
                    poss = md.contact.pos.numpy()[:nacon][mask]
                    dims = md.contact.dim.numpy()[:nacon][mask]
                    addrs = md.contact.efc_address.numpy()[:nacon][mask]
                    efc_f = md.efc.force.numpy()[0]
                    pyramidal = (self.mj_conv.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL)
                    for (g1, g2), pos, dim, addr in zip(geoms, poss, dims, addrs):
                        a0 = int(addr[0])
                        if a0 < 0:
                            fn = 0.0
                        elif pyramidal and dim > 1:
                            fn = float(efc_f[addr[:2 * (int(dim) - 1)]].sum())
                        else:
                            fn = float(efc_f[a0])
                        out.append((self._geom_body[int(g1)], self._geom_body[int(g2)], fn, np.asarray(pos, dtype=float).copy()))
        self._contact_cache, self._contact_step = out, self.steps
        return out

    def tactile(self, side="right"):
        """What an Inspire RH56DFTP measures, in HALO's packet layout: per-zone normal force and centre of
        pressure in the right wrist frame, digit angles, servo targets and stall status. Every contact with
        anything but the robot counts. No shear, no friction ratio, no object identity."""
        cache = getattr(self, "_tactile_cache", {})
        if getattr(self, "_tactile_step", -1) == self.steps and side in cache:
            return cache[side]
        if getattr(self, "_tactile_step", -1) != self.steps:
            cache = self._tactile_cache = {}
        d = self.kinematics()
        wrist = self.cpu.body(f"{side}_wrist_yaw_link").id
        R, origin = d.xmat[wrist].reshape(3, 3).copy(), d.xpos[wrist].copy()
        force = dict.fromkeys(ZONES, 0.)
        moment = {zone: np.zeros(3) for zone in ZONES}
        for a, b, fn, point in self.contacts():
            for mine, other in ((a, b), (b, a)):
                zone = zone_of(mine, side)
                if zone is None or other in self.robot_body_names:
                    continue
                force[zone] += abs(fn)
                moment[zone] += abs(fn) * (R.T @ (point - origin))
        zones = {z: {"normal_N": float(force[z]),
                     "cop_wrist_m": (moment[z] / force[z]).tolist() if force[z] > 1e-6 else None,
                     "active": bool(force[z] > ACTIVE_N)} for z in ZONES}
        q, v = self.hand_joints()
        q, v, targets = q[HAND[side]], v[HAND[side]], self.hand_targets[HAND[side]]
        digits = {}
        for i, name in enumerate(DIGITS):
            target = float(targets[i])
            error = target - float(q[i])
            if abs(v[i]) > MOVING_RAD_S:
                status = "moving"
            elif target < CLOSED_RAD[i]:
                status = "stalled_contact" if abs(error) > STALL_RAD and i == 5 else "open"
            else:
                status = "stalled_contact" if error > STALL_RAD else "empty_closed"
            digits[name] = {"q_rad": float(q[i]), "target_rad": target, "stall_error_rad": error, "status": status}
        fingers = sum(zones[t]["normal_N"] for t in ZONES[1:5])
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, R.ravel())
        out = {"time_s": round(self.steps * PERIOD, 4), "frame": f"{side}_wrist_yaw_link", "side": side,
               "wrist_pose": {"position_m": origin.tolist(), "orientation_xyzw": quat[[1, 2, 3, 0]].tolist()},
               "zones": zones, "digits": digits,
               "opposed_contact": bool(zones["thumb"]["normal_N"] > ACTIVE_N and fingers > ACTIVE_N)}
        cache[side], self._tactile_step = out, self.steps
        return out

    # ---------------------------------------------------------- offline eval
    def object_pose(self, name):
        """SIMULATION-ONLY: an object's pose for the offline judge and replay, never control."""
        T = self.body_q()[self.objects[name]]
        return np.asarray(T[:3]), np.asarray(T[3:7])

    def carried(self, name):
        """SIMULATION-ONLY: the object touches the robot and nothing else (held off its support)."""
        touching = {b for (a, b), f in self.evaluation_contacts().items() if a == name and abs(f) > .2}
        return bool(touching) and touching <= self.robot_body_names

    def prop_position(self, name):
        """SIMULATION-ONLY: a jointed prop's slide (m) for the offline judge, never control."""
        return float(self.state.joint_q.numpy()[self.prop_coord[name]])

    def prop_pose(self, name):
        """SIMULATION-ONLY: a prop body's pose (rendering, offline judge)."""
        body = self.props.get(name, self.kinematic.get(name))
        T = self.body_q()[body]
        return np.asarray(T[:3]), np.asarray(T[3:7])

    def object_velocity(self, name):
        return np.asarray(self.state.body_qd.numpy()[self.objects[name]])

    def evaluation_contacts(self):
        """SIMULATION-ONLY: per-object contact forces (object identity) for the offline judge."""
        out = {}
        for a, b, fn, _ in self.contacts():
            for one, two in ((a, b), (b, a)):
                key = (one, two)
                out[key] = out.get(key, 0.) + fn
        return out


def _xyzw(wxyz):
    return np.asarray(wxyz)[[1, 2, 3, 0]]


def mannequin_pose(person, t):
    """Deterministic walk along a closed polyline at constant speed; returns (xy, yaw)."""
    path = np.asarray(person["path"], float)
    seg = np.diff(np.vstack([path, path[:1]]), axis=0)
    lengths = np.linalg.norm(seg, axis=1)
    s = (person["speed"] * t + person.get("phase", 0.)) % lengths.sum()
    k = int(np.searchsorted(np.cumsum(lengths), s, side="right"))
    k = min(k, len(seg) - 1)
    start = s - (np.cumsum(lengths)[k] - lengths[k])
    xy = path[k] + seg[k] * (start / lengths[k])
    return xy, float(math.atan2(seg[k][1], seg[k][0]))


def crossing_pose(person, t0, t):
    """A pedestrian who waits at the first path point until triggered at t0, then walks the path once."""
    path = np.asarray(person["path"], float)
    seg = path[1] - path[0]
    yaw = float(math.atan2(seg[1], seg[0]))
    if t0 is None:
        return path[0], yaw
    s = np.clip(person["speed"] * (t - t0) / np.linalg.norm(seg), 0., 1.)
    return path[0] + s * seg, yaw
