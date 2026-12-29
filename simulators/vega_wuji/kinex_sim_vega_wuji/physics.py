"""Newton MuJoCo-Warp physics of one Vega 1U + two Wuji Hand 2.1 episode on a spectral38 desk scene.

One 20 ms control tick (50 Hz) is decimation 4 x physics dt 5 ms, each physics step two
2.5 ms MuJoCo-Warp substeps: eight solver steps, captured once as a CUDA graph. The
solver settings are the spectral38 bank's: 100 iterations, 50 line-search iterations,
tolerance 1e-6, elliptic friction cones, friction 0.93 on every shape. Gravity is
compensated on every robot body (``mujoco:gravcomp`` 1) and routed through the joint
actuators (``mujoco:jnt_actgravcomp``), as the reference scene does: without it the
arms sag ~0.01 rad. The hands' digit colliders keep up to 256 convex-hull vertices.
Self-collision follows the assembly's ``physics:filteredPairs``.

The 54 joints are mapped to Newton coordinates by name (layout.NAMES order). The model
is built once per scene USD (``topology``); ``reset`` restores the initial state and
places the seeded layout (object offsets, distractors) without rebuilding.

Hardware boundary: ``joints()`` and ``tactile()`` are what the real robot measures
(joint encoders; per-link normal force against any surface, no shear, no identities).
``object_pose`` / ``articulation`` / ``evaluation_contacts`` are SIMULATION-ONLY,
for the offline judge and rendering, never for control.
"""
import math
import os
import re

import numpy as np

from . import assets, layout

DT = 0.005
SUBSTEPS = 2
DECIMATION = 4
PERIOD = DT * DECIMATION            # 50 Hz
STEP = DT / SUBSTEPS
FRICTION = 0.93
ITERATIONS, LS_ITERATIONS, TOLERANCE = 100, 50, 1e-6
DIGIT_HULL = 256
# Contact gap (m): Newton reports a contact once two shapes come this close. The default (unset: the
# builder's rigid gap) yields ~2600 speculative contacts on this self-colliding hand pair and overflows
# the solver's contact buffer, which drops real ones.
CONTACT_GAP = 0.004
ROBOT_PREFIX = "/vega_1u_wuji2"
SLOTS = ("rev", "pri", "free_a", "free_b")
PARK = np.array([0., 40., .55])     # the distractor pool's parking shelf (out of every view)

_HAND_LINK_RE = re.compile(r"/wuji_(left|right)/([^/]+)")
_PALM = frozenset({"wrist", "mount", "midpalm", "thenar", "hypothenar", "adductor_pollicis"})
_SEGMENTS = (("_distal", "distal"), ("_tip", "distal"), ("_middle", "middle"), ("_proximal", "proximal"),
             ("_palm", "proximal"))


def hand_link_part(link):
    """``palm`` or ``<finger>_<segment>`` of a Wuji link name without its side prefix; a glove pad
    (``*_cover``) belongs to the link it is fixed to (contact_classes.hand_link_part)."""
    base = link.removesuffix("_cover")
    if base in _PALM or base.startswith(("palm_", "wrist_")):
        return "palm"
    for finger in layout.FINGERS:
        if base.startswith(finger + "_"):
            rest = base[len(finger):].removeprefix("_finger")
            for prefix, segment in _SEGMENTS:
                if rest.startswith(prefix):
                    return f"{finger}_{segment}"
    return None


def hand_link_channel(label):
    """The tactile channel (0..31) of a hand collider label, or -1 for any other shape."""
    m = _HAND_LINK_RE.search(label)
    if m is None:
        return -1
    side, link = m.groups()
    prefix = "l_" if side == "left" else "r_"
    part = hand_link_part(link.removeprefix(prefix)) if link.startswith(prefix) else None
    if part is None:
        raise ValueError(f"hand collider {label!r} has no tactile channel")
    return layout.HAND_LINKS.index(f"{'L' if side == 'left' else 'R'}/{part}")


def _scene_joint_params(clip):
    """{joint path: frictionloss, armature, damping} of the scene's articulation joints (MuJoCo attributes)."""
    from pxr import Usd
    stage = Usd.Stage.Open(str(assets.scene_usd(clip)))
    out = {}
    for path in ("/Scene/rev/joint", "/Scene/pri/joint"):
        prim = stage.GetPrimAtPath(path)
        if prim and prim.IsValid():
            get = lambda name, default: float(prim.GetAttribute(name).Get()) if prim.GetAttribute(name) and \
                prim.GetAttribute(name).Get() is not None else default  # noqa: E731
            out[path] = {"frictionloss": get("mjc:frictionloss", 0.), "armature": get("mjc:armature", 0.),
                         "damping": get("mjc:damping", 0.)}
    return out


def quat_xyzw_yaw(yaw):
    return np.array([0., 0., math.sin(yaw / 2), math.cos(yaw / 2)])


def quat_mul_xyzw(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz])


def rot_xyzw(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _tactile_kernel():
    import warp as wp

    @wp.kernel
    def tactile(nacon: wp.array(dtype=wp.int32), geom: wp.array(dtype=wp.vec2i), worldid: wp.array(dtype=wp.int32),
                efc_address: wp.array2d(dtype=wp.int32), efc_force: wp.array2d(dtype=wp.float32),
                geom_code: wp.array2d(dtype=wp.int32), out: wp.array(dtype=wp.float32)):
        # Every live contact adds its normal force (the first constraint row under elliptic cones) to the
        # channel of each hand link it touches: against the table, an object, the other hand, anything.
        c = wp.tid()
        if c >= nacon[0]:
            return
        addr = efc_address[c, 0]
        if addr < 0:
            return
        w = worldid[c]
        g = geom[c]
        a = geom_code[w, g[0]]
        b = geom_code[w, g[1]]
        f = efc_force[w, addr]
        if a >= 0:
            wp.atomic_add(out, a, f)
        if b >= 0 and b != a:
            wp.atomic_add(out, b, f)

    return tactile


class Episode:
    """Newton model, solver and state of one scene (one topology)."""

    def __init__(self, clip, distractors=3, device="cuda:0"):
        import newton
        import warp as wp

        wp.config.quiet = True
        self.wp, self.newton = wp, newton
        self.clip = clip
        self.scene = assets.scenes()["clips"][clip]
        self.device = device
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        base = wp.transform(wp.vec3(*layout.BASE_POS), wp.quat(*layout.BASE_XYZW))
        builder.add_usd(str(assets.robot_usd()), xform=base, floating=False, enable_self_collisions=True,
                        load_visual_shapes=False)
        self.robot_bodies = builder.body_count
        robot_shapes = builder.shape_count
        builder.add_usd(str(assets.scene_usd(clip)), load_visual_shapes=False)
        self.scene_bodies = list(range(self.robot_bodies, builder.body_count))
        self._add_pool(builder, distractors)
        self._configure(builder, robot_shapes)
        self.model = builder.finalize(device=device)
        self._index(builder)
        self.cpu_solver = os.environ.get("VEGA_WUJI_SOLVER", "warp") == "cpu"
        # Contacts come from Newton's collision pipeline at every substep (collision decimation 1), as in
        # the spectral38 stack: MuJoCo's own mesh-box narrow phase lets the desk objects' convex hulls sink
        # ~4.6 cm into the table cube; Newton's keeps them at the recorded height (0.726 m for 0b3d18).
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, use_mujoco_cpu=self.cpu_solver, integrator="implicitfast", cone="elliptic",
            iterations=ITERATIONS, ls_iterations=LS_ITERATIONS, tolerance=TOLERANCE, use_mujoco_contacts=False,
            njmax=int(os.environ.get("VEGA_WUJI_NJMAX", 6000)),
            nconmax=int(os.environ.get("VEGA_WUJI_NCONMAX", 1200)))
        self.contacts = self.model.contacts()
        self.state, self.next_state = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.initial_q = self.model.joint_q.numpy().copy()
        self._tactile_setup()
        self.graph = None
        if (wp.get_device(device).is_cuda and not self.cpu_solver
                and os.environ.get("VEGA_WUJI_GRAPH", "1") != "0"):
            self._tick()
            with wp.ScopedCapture(device=device) as capture:
                self._tick()
            self.graph = capture.graph
        self.steps = 0
        self.reset()

    # ----------------------------------------------------------------- build
    def _add_pool(self, builder, count):
        """Distractor pool: simple free props parked on a shelf out of view; a seeded layout moves some
        of them onto the table at reset (same topology for every seed)."""
        newton, wp = self.newton, self.wp
        shelf = newton.ModelBuilder.ShapeConfig(mu=FRICTION)
        builder.add_shape_box(-1, xform=wp.transform(wp.vec3(*(PARK - [0, 0, .05])), wp.quat_identity()),
                              hx=1., hy=1., hz=.05, cfg=shelf, label="/Pool/shelf")
        self.pool = []
        shapes = (("box", (.025, .025, .035)), ("cylinder", (.03, .03, .045)), ("box", (.04, .02, .025)),
                  ("cylinder", (.022, .022, .06)))
        for k in range(count):
            kind, half = shapes[k % len(shapes)]
            cfg = newton.ModelBuilder.ShapeConfig(mu=FRICTION, density=400.)
            pos = PARK + [.3 * k - .3, 0., half[2] + .002]
            body = builder.add_body(xform=wp.transform(wp.vec3(*pos), wp.quat_identity()),
                                    label=f"/Pool/distractor_{k}")
            if kind == "box":
                builder.add_shape_box(body, hx=half[0], hy=half[1], hz=half[2], cfg=cfg, label=f"/Pool/distractor_{k}")
            else:
                builder.add_shape_cylinder(body, radius=half[0], half_height=half[2], cfg=cfg,
                                           label=f"/Pool/distractor_{k}")
            self.pool.append({"name": f"distractor_{k}", "body": body, "kind": kind, "half": half,
                              "park": pos})

    def _configure(self, builder, robot_shapes):
        newton = self.newton
        labels = [label.rsplit("/", 1)[-1] for label in builder.joint_label]
        q_start, qd_start = list(builder.joint_q_start), list(builder.joint_qd_start)
        index = {}
        for j, name in enumerate(labels):
            if str(builder.joint_label[j]).startswith(ROBOT_PREFIX) and name in layout.NAMES:
                if name in index:
                    raise RuntimeError(f"two robot joints named {name}")
                index[name] = j
        missing = [n for n in layout.NAMES if n not in index]
        if missing:
            raise RuntimeError(f"robot joints missing from the USD: {missing}")
        self.coord = np.array([q_start[index[n]] for n in layout.NAMES])
        self.dof = np.array([qd_start[index[n]] for n in layout.NAMES])
        for name, dof in zip(layout.NAMES, self.dof):
            kp, kd, limit, armature = layout.drive(name)
            builder.joint_target_mode[dof] = int(newton.JointTargetMode.POSITION)
            builder.joint_target_ke[dof] = kp
            builder.joint_target_kd[dof] = kd
            builder.joint_effort_limit[dof] = limit
            builder.joint_armature[dof] = armature
            builder.joint_friction[dof] = 0.
        # The articulated objects' hinge and slide friction (mjc:frictionloss, mjc:armature of the scene USD):
        # without it the laptop lid falls from its demonstrated opening to the 132.8 deg stop.
        joint_params = _scene_joint_params(self.clip)
        for j, label in enumerate(builder.joint_label):
            params = joint_params.get(str(label))
            if params is not None:
                dof = qd_start[j]
                builder.joint_friction[dof] = params["frictionloss"]
                builder.joint_armature[dof] = params["armature"]
                builder.joint_target_kd[dof] = params["damping"]
        gravcomp = builder.custom_attributes["mujoco:gravcomp"]
        for body in range(self.robot_bodies):
            gravcomp.values[body] = 1.0
        actgrav = builder.custom_attributes["mujoco:jnt_actgravcomp"]
        for dof in self.dof:
            actgrav.values[int(dof)] = True
        self.channel = np.full(builder.shape_count, -1, np.int32)
        hulls = 0
        for s in range(builder.shape_count):
            builder.shape_material_mu[s] = FRICTION
            builder.shape_gap[s] = CONTACT_GAP
            label = str(builder.shape_label[s])
            if s < robot_shapes and "/wuji_" in label:
                self.channel[s] = ch = hand_link_channel(label)
                if "/collisions/" in label and ch % 16 != 0 and builder.shape_source[s] is not None:
                    builder.shape_source[s].maxhullvert = DIGIT_HULL
                    hulls += 1
        self.digit_hulls = hulls
        per = np.bincount(self.channel[self.channel >= 0], minlength=32)
        if (per == 0).any():
            raise RuntimeError(f"tactile channels without a collider: "
                               f"{[layout.HAND_LINKS[i] for i in np.flatnonzero(per == 0)]}")

    def _index(self, builder):
        self.body_names = [str(label) for label in builder.body_label]
        self.body = {label.rsplit("/", 1)[-1]: i for i, label in enumerate(self.body_names[:self.robot_bodies])}
        self.slot_body = {}
        for i in self.scene_bodies:
            label = self.body_names[i]
            if label.startswith("/Scene/"):
                self.slot_body[label[len("/Scene/"):]] = i
        child = self.model.joint_child.numpy()
        q_start = self.model.joint_q_start.numpy()
        jtype = self.model.joint_type.numpy()
        free = int(self.newton.JointType.FREE)
        self.free_coord = {}
        for j in range(self.model.joint_count):
            if int(jtype[j]) == free:
                self.free_coord[int(child[j])] = int(q_start[j])
        self.art_coord = {}
        for j, label in enumerate(builder.joint_label):
            label = str(label)
            if label in ("/Scene/rev/joint", "/Scene/pri/joint"):
                self.art_coord[label.split("/")[2]] = (int(q_start[j]), int(self.model.joint_qd_start.numpy()[j]))
        lower = self.model.joint_limit_lower.numpy()
        upper = self.model.joint_limit_upper.numpy()
        self.lower, self.upper = lower[self.dof].astype(float), upper[self.dof].astype(float)

    def _tactile_setup(self):
        wp = self.wp
        g2s = self.solver.mjc_geom_to_newton_shape
        g2s = g2s.numpy() if hasattr(g2s, "numpy") else np.asarray(g2s)
        table = np.where(g2s >= 0, self.channel[np.maximum(g2s, 0)], -1).astype(np.int32)
        self._geom_code = wp.array(table, dtype=wp.int32, device=self.device)
        self._tactile = wp.zeros(32, dtype=wp.float32, device=self.device)
        self._kernel = _tactile_kernel()

    # --------------------------------------------------------------- stepping
    def _tick(self):
        for _ in range(DECIMATION * SUBSTEPS):
            self.state.clear_forces()
            self.model.collide(self.state, self.contacts)
            self.solver.step(self.state, self.next_state, self.control, self.contacts, STEP)
            self.state, self.next_state = self.next_state, self.state
        self._read_tactile()

    def _read_tactile(self):
        wp = self.wp
        self._tactile.zero_()
        if self.cpu_solver:
            return
        d = self.solver.mjw_data
        wp.launch(self._kernel, dim=int(d.contact.geom.shape[0]),
                  inputs=[d.nacon, d.contact.geom, d.contact.worldid, d.contact.efc_address, d.efc.force,
                          self._geom_code, self._tactile], device=self.device)

    def reset(self, q54=None, placements=None, articulation=None):
        """Initial state of the scene; ``q54`` the robot's joints (bank order), ``placements`` {body index:
        (xyz, xyzw)} of free or kinematic bodies, ``articulation`` {slot: joint position}."""
        q = self.initial_q.copy()
        if q54 is not None:
            q[self.coord] = q54
        for body, (p, quat) in (placements or {}).items():
            c = self.free_coord[body]
            q[c:c + 7] = [*p, *quat]
        for slot, value in (articulation or {}).items():
            q[self.art_coord[slot][0]] = value
        for st in (self.state, self.next_state):
            st.joint_q.assign(q)
            st.joint_qd.zero_()
        self.newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.newton.eval_fk(self.model, self.next_state.joint_q, self.next_state.joint_qd, self.next_state)
        # Joint targets are indexed by coordinate (Newton >= 1.5).
        target = q.astype(np.float32).copy()
        self.control.joint_target_q.assign(target)
        self.targets = q[self.coord].astype(float)
        self._tactile.zero_()
        self.steps = 0
        self._read()

    def step(self, targets54):
        """One 50 Hz tick toward absolute joint position targets (rad, bank order), clamped to limits."""
        t = np.clip(np.asarray(targets54, float), self.lower, self.upper)
        self.targets = t
        target = self.control.joint_target_q.numpy()
        target[self.coord] = t
        self.control.joint_target_q.assign(target)
        if self.graph is not None:
            self.wp.capture_launch(self.graph)
        else:
            self._tick()
        self.steps += 1
        self._read()

    def _read(self):
        self._q = self.state.joint_q.numpy()
        self._qd = self.state.joint_qd.numpy()
        self._body_q = None
        self._tact = None

    # ----------------------------------------------------------------- sensing (hardware signals)
    def joints(self):
        """Joint positions and velocities (rad, rad/s; bank order): the encoders."""
        return self._q[self.coord].astype(np.float32), self._qd[self.dof].astype(np.float32)

    def tactile(self):
        """float32[2, 16] summed normal force (N) per hand link (left, right) against any surface."""
        if self._tact is None:
            self._tact = np.maximum(self._tactile.numpy(), 0.).reshape(2, 16).astype(np.float32)
        return self._tact

    def body_q(self):
        if self._body_q is None:
            self._body_q = self.state.body_q.numpy()
        return self._body_q

    def link_pose(self, name):
        """A robot link's world pose (xyz, xyzw) from forward kinematics of the measured joints."""
        p = self.body_q()[self.body[name]]
        return p[:3].astype(float), p[3:].astype(float)

    # ----------------------------------------------------------------- SIMULATION-ONLY (judge, rendering)
    def object_pose(self, slot_body):
        """SIMULATION-ONLY: a scene body's pose (xyz, xyzw); never a control input."""
        p = self.body_q()[self.slot_body[slot_body]]
        return p[:3].astype(float), p[3:].astype(float)

    def pose_of(self, body):
        p = self.body_q()[body]
        return p[:3].astype(float), p[3:].astype(float)

    def articulation(self, slot):
        """SIMULATION-ONLY: the articulated object's joint position (rad or m)."""
        return float(self._q[self.art_coord[slot][0]])

    def body_velocity(self, body):
        return self.state.body_qd.numpy()[body].astype(float)

    def evaluation_contacts(self):
        """SIMULATION-ONLY: (Newton body a, Newton body b, normal force N) of live contacts, for the judge."""
        import mujoco
        g2s = self.solver.mjc_geom_to_newton_shape
        g2s = (g2s.numpy() if hasattr(g2s, "numpy") else np.asarray(g2s))[0]
        shape_body = self.model.shape_body.numpy()
        out = []
        if self.cpu_solver:
            m, d = self.solver.mj_model, self.solver.mj_data
            buf = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                mujoco.mj_contactForce(m, d, i, buf)
                a, b = (int(g2s[g]) for g in c.geom)
                ba = int(shape_body[a]) if a >= 0 else -1
                bb = int(shape_body[b]) if b >= 0 else -1
                out.append((ba, bb, float(buf[0])))
        else:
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
                    dims = md.contact.dim.numpy()[:nacon][mask]
                    addrs = md.contact.efc_address.numpy()[:nacon][mask]
                    efc_f = md.efc.force.numpy()[0]
                    pyramidal = (self.solver.mj_model.opt.cone == mujoco.mjtCone.mjCONE_PYRAMIDAL)
                    for g, dim, addr in zip(geoms, dims, addrs):
                        a0 = int(addr[0])
                        if a0 < 0:
                            fn = 0.0
                        elif pyramidal and dim > 1:
                            fn = float(efc_f[addr[:2 * (int(dim) - 1)]].sum())
                        else:
                            fn = float(efc_f[a0])
                        a, b = (int(g2s[int(x)]) for x in g)
                        ba = int(shape_body[a]) if a >= 0 else -1
                        bb = int(shape_body[b]) if b >= 0 else -1
                        out.append((ba, bb, fn))
        return out
