"""HALO bedroom extension. Only the reference player commands the frozen tracker."""
import mujoco as mj
import numpy as np

from .scoring import Evidence

TASKS = ("pick_place_local", "pick_place_box", "door_pick_place")
CAMERAS = {
    "camera_head": ([.104, .001, .478], [640, 400], 68., 22.),
    "camera_chest": ([.075, 0., .36], [424, 240], 58., 32.),
}
FAR = 60.
SIDES = ("left", "right")
WRISTS = tuple(side + "_wrist_yaw_link" for side in SIDES)
PADS = tuple(side + "_palm" for side in SIDES)


def sample(task, seed):
    rng = np.random.default_rng([210 + TASKS.index(task), seed])
    local = task == "pick_place_local"
    door = task == "door_pick_place"
    x, y = (6.47, 3.36) if door else (4.25, 2.35)
    delta = rng.uniform(.68, .73) if local else rng.uniform(1.22, 1.33)
    height = rng.uniform(.79, .81)
    mass = rng.uniform(.35, .55)
    layout = {"source_stand": {"pos": [x, y], "top": height},
              "target_stand": {"pos": [x, y + delta], "top": height},
              "target_pad": {"pos": [x, y + delta, height]},
              "carry_box": {"pos": [x, y, height + .10], "mass": mass}}
    start = [x - rng.uniform(.87, .92), y, .15 if local else 0.]
    if door:
        import chain
        first, start = chain.sample("door_goto", np.random.default_rng([100, seed]))
        layout["door"] = first["door"]
    return layout, start


def model(path, layout):
    """Build attachments before HaloEnv indexes the compiled bodies and geoms."""
    spec = mj.MjSpec.from_file(path)
    for name, (pos, resolution, fovy, pitch) in CAMERAS.items():
        a = np.deg2rad(pitch)
        spec.body("torso_link").add_camera(name=name, pos=pos, resolution=resolution, fovy=fovy,
                                            xyaxes=[0, -1, 0, np.sin(a), 0, np.cos(a)])

    box = mj.mjtGeom.mjGEOM_BOX
    active = "carry_box" in layout
    for wrist, pad, sign in zip(WRISTS, PADS, (1, -1)):
        spec.body(wrist).add_geom(name=pad, type=box, pos=[.11, -.032*sign, 0],
                                  size=[.055, .014, .055], density=0, mass=0, condim=4,
                                  friction=[1.4, .02, .002], solref=[.012, 1.],
                                  rgba=[.12, .16, .20, 1], contype=2 if active else 0, conaffinity=0)
    for i, name in enumerate(("source_stand", "target_stand")):
        stand = layout.get(name, {"pos": [FAR, 3*i], "top": .80})
        top, half = stand["top"], (.325 if i else .30)
        body = spec.worldbody.add_body(name=name, pos=[*stand["pos"], 0.])
        body.add_geom(name=name, type=box, pos=[0, 0, top-.02], size=[half, half, .02],
                      rgba=[.35, .40, .45, 1.], conaffinity=3 if active else 0, contype=int(active))
        body.add_geom(type=box, pos=[0, 0, (top-.04)/2], size=[.13, .13, (top-.04)/2],
                      rgba=[.27, .30, .33, 1.], contype=int(active), conaffinity=int(active))
        if i:
            pad = body.add_body(name="target_pad", pos=[0, 0, top])
            pad.add_geom(name="target_pad", type=box, size=[.18, .18, .002], contype=0, conaffinity=0,
                         rgba=[.05, .78, .82, 1.])
    cargo = layout.get("carry_box", {"pos": [FAR, 6, 1.], "mass": .45})
    body = spec.worldbody.add_body(name="carry_box", pos=cargo["pos"])
    # Keep the original solver dimensions for legacy tasks. Even a parked
    # free joint changes floating-point reductions during push contacts.
    if active:
        body.add_freejoint(name="carry_box_free")
    body.add_geom(name="carry_box", type=box, size=[.12, .12, .10], mass=cargo["mass"],
                  rgba=[.92, .40, .10, 1], condim=4, friction=[1.1, .02, .002], solref=[.012, 1],
                  contype=int(active), conaffinity=3 if active else 0)
    m = spec.compile()
    if active:
        # Elliptic Coulomb contacts with high tangential impedance limit slow
        # numerical slip under sustained squeeze. No kinematic attachments.
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 100.
    return m


class LocomanipEvidence(Evidence):
    def __init__(self, task):
        super().__init__()
        self.task = task
        self.limit = .12 if task == "pick_place_local" else .16
        self.bilateral = self.longest = self.settled = 0
        self.dropped = self.crossed = False
        self.left = self.right = 0.

    def bind(self, env):
        m = env.m
        self.box = m.geom("carry_box").id
        self.q = m.joint("carry_box_free").qposadr[0]
        self.v = m.joint("carry_box_free").dofadr[0]
        self.rest = env.layout["carry_box"]["pos"][2]
        self.target = np.array(env.layout["target_pad"]["pos"][:2])
        self.pairs = {m.geom(g).id: key for g, key in zip(
            (*PADS, "source_stand", "target_stand", "floor"),
            ("left_palm_box_N", "right_palm_box_N", "box_source_N", "box_target_N", "box_floor_N"))}
        self.forces = dict.fromkeys(self.pairs.values(), 0.)
        self.position(env.d)

    def position(self, d):
        self.xyz = d.qpos[self.q:self.q+3].copy()
        self.speed = float(np.linalg.norm(d.qvel[self.v:self.v+3]))
        self.error = float(np.linalg.norm(self.xyz[:2] - self.target))

    def sample(self, ctx):
        super().sample(ctx)
        env = ctx.env
        self.position(env.d)
        forces = dict.fromkeys(self.pairs.values(), 0.)
        buf = np.zeros(6)
        for i, c in enumerate(env.d.contact):
            if self.box not in c.geom:
                continue
            other = c.geom2 if c.geom1 == self.box else c.geom1
            if other in self.pairs:
                mj.mj_contactForce(env.m, env.d, i, buf)
                forces[self.pairs[other]] += float(abs(buf[0]))
        self.forces = forces
        left, right = forces["left_palm_box_N"], forces["right_palm_box_N"]
        self.left, self.right = max(self.left, left), max(self.right, right)
        self.dropped |= bool(forces["box_floor_N"] or self.xyz[2] <= .25)
        self.crossed |= bool(env.pose()[0] > 5.2)
        airborne = min(left, right) > 1 and not forces["box_source_N"] and self.xyz[2] >= self.rest + .04
        self.bilateral = self.bilateral + 1 if airborne else 0
        self.longest = max(self.longest, self.bilateral)
        placed = (not left and not right and forces["box_target_N"] > 1.
                  and self.speed < .08 and self.error <= self.limit)
        self.settled = self.settled + 1 if placed else 0

    def measures(self, layout, completed):
        lifted, placed = self.longest >= 10, self.settled >= 15
        valid = lifted and placed and not self.dropped and ("door" not in layout or self.crossed)
        return {**super().measures(layout, valid), **self.forces,
                "lifted": lifted, "dropped": self.dropped, "placed_on_target": placed,
                "airborne_bilateral_s": self.longest * .02, "target_error_m": self.error,
                "max_palm_left_N": self.left, "max_palm_right_N": self.right,
                "box_xyz": self.xyz.tolist(), "box_end_xyz": self.xyz.tolist(), "box_speed_mps": self.speed}


def heading(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class ArmIK:
    """Two coupled palm targets with damped Jacobians, in pelvis axes."""
    def __init__(self, ctx):
        from skills import ARMS

        self.m = m = ctx.env.m
        self.d = mj.MjData(m)
        self.d.qpos[:3] = 0.
        self.qadr, self.vadr = ctx.env.qadr[ARMS], ctx.env.vadr[ARMS]
        self.lo, self.hi = m.jnt_range[m.dof_jntid[self.vadr]].T
        self.q = np.array([-.2, -.2, .2, -.2, -.15, .15, -.4, -.4, 0, 0, .45, .45, 0, 0])
        self.wrists = [m.body(name).id for name in WRISTS]
        self.offsets = [m.geom(name).pos for name in PADS]
        self.jac = np.zeros((2, 3, m.nv))

    def solve(self, center, radius, rotation=np.eye(3)):
        m, d = self.m, self.d
        goals = center + np.outer([radius, -radius], rotation[:, 1])
        for _ in range(24):
            d.qpos[self.qadr] = self.q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            errors, rows = [], []
            for goal, wrist, offset in zip(goals, self.wrists, self.offsets):
                rot = d.xmat[wrist].reshape(3, 3)
                arm = rot @ offset
                jp, jr = self.jac
                mj.mj_jacBody(m, d, jp, jr, wrist)
                errors.extend((goal - d.xpos[wrist] - arm, .12 * np.cross(rot.T, rotation.T).sum(0)/2))
                rows.extend((jp[:, self.vadr] + np.cross(jr[:, self.vadr].T, arm).T, .12*jr[:, self.vadr]))
            jac = np.vstack(rows)
            delta = np.linalg.solve(jac.T @ jac + .0004*np.eye(14), jac.T @ np.concatenate(errors))
            self.q = np.clip(self.q + np.clip(delta, -.22, .22), self.lo+.02, self.hi-.02)
            if np.max(abs(delta)) < .0005:
                break
        return self.q.copy()


def arm_pose(ctx, center, radius, carry=False, high_clearance=False):
    ik = ArmIK(ctx)
    q = ik.solve(np.asarray(center), radius)
    if radius < .12:
        # Reference preload for the compliant arm chain: shoulder adduction
        # supplies squeeze, counter-rotate the wrists to keep the faces parallel.
        q[2:4] += [-.175, .175]
        q[4:6] += [-.105, .105]
        yaw = .29 if carry else .12
        q[12:14] += [-yaw, yaw]
        if carry:
            # Compensate for lateral roll and for shallow grips near full reach.
            q[:2] -= .415 if high_clearance else .285
    return np.clip(q, ik.lo+.02, ik.hi-.02)


def ramp(ctx, phase, q, ticks):
    from skills import ARMS

    ctx.set_phase(phase)
    start = ctx.player.s.over[1]
    for a in np.linspace(0., 1., ticks):
        ctx.player.overlay(ARMS, start + a*(q-start))
        ctx.tick()


def approach(ctx, xyz):
    from player import Command
    from seat_staging import _short_gait
    from skills import ARMS, to_idle, turn_to

    xy = xyz[:2]
    ctx.set_phase("align")
    ctx.hold(.4)
    turn_to(ctx, np.arctan2(*(xy - ctx.pose()[:2])[::-1]), tol=.015)
    # Raise the hands before entering the stand's footprint.
    ctx.player.overlay(ARMS, arm_pose(ctx, [.31, 0, .20], .25), seconds=.9)
    ctx.hold(1.25)
    ctx.set_phase("approach")
    gait = _short_gait(ctx, "walk")
    end, start = gait.loop_point()
    ctx.player.switch(gait, start, blend=16)
    for _ in range(220):
        x, y, yaw = ctx.pose()
        if np.linalg.norm(xy - [x, y]) <= .555:
            break
        if ctx.player.index >= end:
            ctx.player.switch(gait, start, 12)
        ctx.tick(Command(omega=float(np.clip(2*(np.arctan2(xy[1]-y, xy[0]-x)-yaw), -.45, .45))))
    to_idle(ctx, .65, 12)
    turn_to(ctx, np.arctan2(*(xy - ctx.pose()[:2])[::-1]), tol=.02)
    ctx.hold(.30)

    # The loaded turn needs the box centered on the pads. After braking,
    # residual sway can leave it beyond the 42 cm palm reach. Take a short
    # closing step with the hands still wide, allowing for coast into idle.
    if np.linalg.norm(xy - ctx.pose()[:2]) > .44:
        ctx.set_phase("close to stand")
        ctx.player.switch(gait, start, blend=16)
        for _ in range(25):
            if np.linalg.norm(xy - ctx.pose()[:2]) <= .425:
                break
            ctx.tick()
        to_idle(ctx, .65, 12)
        turn_to(ctx, np.arctan2(*(xy - ctx.pose()[:2])[::-1]), tol=.02)
        ctx.hold(.30)


def relative(ctx, xyz):
    p = ctx.env.pose()
    return (xyz - p[:3]) @ heading(p[3])


def pick_box(ctx, xyz, evidence):
    approach(ctx, xyz)
    dx, dy, dz = relative(ctx, xyz)
    grip = [np.clip(dx-.025, .335, .42), np.clip(dy, -.06, .06), dz+.062]
    ramp(ctx, "pre-grasp", arm_pose(ctx, grip, .22), 35)
    ctx.hold(.4)
    ramp(ctx, "squeeze", arm_pose(ctx, grip, .102), 35)
    ctx.hold(.36)
    # Extra height for lateral roll or a long reach after closing.
    high = evidence.task == "pick_place_local" or dx > .42
    carry = arm_pose(ctx, [.28, 0., dz+.13], .102, carry=True, high_clearance=high)
    ramp(ctx, "lift", carry, 45)
    ctx.hold(.5)
    return evidence.bilateral >= 10


def transport(ctx, xy, local):
    from player import Command, wrap
    from seat_staging import _short_gait
    from skills import to_idle, turn_to

    goal = xy - [.39, 0.]
    lateral = local and np.linalg.norm(goal - ctx.pose()[:2]) < 1.
    # Keep the walking line clear of the stand, then pivot to extend.
    if not lateral:
        goal[0] -= .025
        ctx.set_phase("turn with box")
        turn_to(ctx, np.arctan2(*(goal - ctx.pose()[:2])[::-1]))
    ctx.set_phase("sidestep" if lateral else "carry walk")
    gait = _short_gait(ctx, "side" if lateral else "carry")
    end, start = gait.loop_point()
    ctx.player.switch(gait, start, blend=20)
    for _ in range(220):
        x, y, yaw = ctx.pose()
        delta = goal - [x, y]
        if delta[1] < (.115 if lateral else .19):
            break
        if ctx.player.index >= end:
            ctx.player.switch(gait, start, 12)
        angle = 0. if lateral else np.arctan2(delta[1], delta[0])
        ctx.tick(Command(omega=float(np.clip(1.3*wrap(angle-yaw), -.45, .45))))
    to_idle(ctx, .85, blend=15)
    ctx.set_phase("align with pad")
    # The pelvis translates during a loaded pivot. Close the bearing loop
    # against the pad rather than turning to the original sight line.
    for _ in range(230):
        x, y, yaw = ctx.pose()
        error = wrap(np.arctan2(xy[1]-y, xy[0]-x)-yaw)
        if abs(error) < .035:
            break
        ctx.tick(Command(omega=float(np.clip(2.4*error, -.95, .95))))
    ctx.hold(.45)


def place_box(ctx, target, local, evidence):
    from seat_staging import _short_gait
    from skills import ARMS, to_idle

    transport(ctx, target[:2], local)
    dx, dy, dz = relative(ctx, target)
    x, y = np.clip(dx-.025, .34, .425), np.clip(dy, -.055, .055)
    ramp(ctx, "extend", arm_pose(ctx, [x, y, dz+.205], .102), 35)
    ramp(ctx, "lower", arm_pose(ctx, [x, y, dz+.145], .102), 28)
    ctx.hold(.30)
    ramp(ctx, "release", arm_pose(ctx, [x, y, dz+.17], .22), 35)
    ctx.hold(.35)
    ramp(ctx, "retract", arm_pose(ctx, [.28, 0., .22], .25), 35)
    # Step clear before lowering the hands past the stand's edge.
    gait = _short_gait(ctx, "back")
    ctx.player.switch(gait, gait.loop_point()[1], 15)
    for _ in range(70):
        if np.linalg.norm(target[:2] - ctx.pose()[:2]) > .65:
            break
        ctx.tick()
    to_idle(ctx, .45, blend=14)
    ctx.player.overlay(ARMS, None, seconds=.9)
    ctx.hold(1.15)
    return evidence.settled >= 15


def valid_goal(goal):
    if not isinstance(goal, dict):
        return False
    if goal.get("subtask") == "turn_to":
        yaw = goal.get("yaw_rad")
        return (goal.keys() == {"subtask", "yaw_rad"} and type(yaw) in (int, float)
                and -np.pi <= yaw <= np.pi)
    if goal.get("subtask") not in ("pick_box", "place_box"):
        return False
    if goal.keys() - {"subtask", "finish", "local", "box_xyz", "target_xyz"}:
        return False
    for key in ("local", "finish"):
        if key in goal and not isinstance(goal[key], bool):
            return False
    for key in ("box_xyz", "target_xyz"):
        if key in goal:
            xyz = goal[key]
            if not isinstance(xyz, list) or len(xyz) != 3:
                return False
            if not all(type(x) in (float, int) and -100 < x < 100 for x in xyz):
                return False
    return True


def stage(ctx, goal, evidence):
    name = goal["subtask"]
    if name == "turn_to":
        from player import wrap
        from skills import turn_to

        ctx.set_phase("visual scan")
        turn_to(ctx, goal["yaw_rad"], rate=.95, tol=.03, max_s=8.)
        ctx.hold(.45)
        yaw = float(ctx.pose()[2])
        return {"subtask": name, "yaw_rad": yaw, "success": bool(abs(wrap(yaw-goal["yaw_rad"])) < .15)}
    if name == "pick_box":
        xyz = np.asarray(goal.get("box_xyz", evidence.xyz))
        ok = pick_box(ctx, xyz, evidence)
    else:
        if not evidence.bilateral or ctx.player.s.over is None:
            return {"subtask": name, "success": False, "note": "no bilateral carry"}
        target = np.asarray(goal.get("target_xyz", ctx.env.layout["target_pad"]["pos"]))
        ok = place_box(ctx, target, goal.get("local", evidence.task == "pick_place_local"), evidence)
    return {"subtask": name, "success": ok, "box_xyz": evidence.xyz.tolist(),
            "target_error_m": evidence.error, "airborne_bilateral_s": evidence.longest * .02}


def execute(ctx, evidence):
    """Full-task action uses the same motions as independent stage actions."""
    from .campaign import execute_subtask

    attempts = []
    if evidence.task == "door_pick_place":
        attempts.append(execute_subtask(ctx, "sidewalk", evidence))
    for name in ("pick_box", "place_box"):
        if attempts and not attempts[-1]["success"]:
            break
        attempts.append(stage(ctx, {"subtask": name}, evidence))
    return attempts[-1]["success"], {"attempts": attempts}
