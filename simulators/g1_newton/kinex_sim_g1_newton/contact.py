"""Contact-rich primitives on hardware signals: press a spring button, pull a drawer by its handle, carry a
wide box between both palms.

Inputs are goals from onboard vision (a marker's centre and face normal), the
robot's forward kinematics and odometry, and the Inspire hands' normal-force
tactile packet (zones, centre of pressure, digit stall). No shear, no friction
ratio, no simulator object or joint state.

Palm geometry (wrist_yaw_link frame, both hands): the palm face lies at
y = +0.027 (right) / -0.027 (left), between x = 0.04 and 0.18 m; its centre
`PALM` is the contact point of a palm press and of a box squeeze.
"""
import numpy as np

from . import manipulation as M
from . import motion

PALM = np.array([.13, .027, 0.])
TIP = np.array([.25, 0., .015])   # straight index and middle fingertips (between them), wrist frame
FLAT = np.zeros(6)          # flat-palm press: fingers straight up, thumb alongside (curled fingers would
                            # fold forward past the palm face onto the button)
PRESS_CONTACT_N = 1.5      # palm normal force that marks first contact
PRESS_CONFIRM_N = 2.5      # palm normal force with the travel below: the button is down
PRESS_TRAVEL_M = .006      # palm advance after first contact (forward kinematics)
PRESS_STEP_M = .0025
PRESS_PUSH_M = .11         # command advance from 4 cm in front of the cap (the arm lags; the cap travels 12 mm)


def _palm(hand):
    hand.ik.pocket = M.mirror(PALM, hand.side)


def _press_rot(face):
    """Wrist rotation with the palm facing along ``face`` (heading frame): fingers up, palm normal forward."""
    R = M.heading(face)
    x, y = R @ [0., 0., 1.], R @ [1., 0., 0.]
    return np.column_stack([x, y, np.cross(x, y)])


def press(ctx, centre, normal, log=None, side="right"):
    """Press a button whose cap face is at ``centre`` and faces ``normal`` (toward the robot) with the
    straight index and middle fingertips, the wrist in the pick posture (fingers along the press axis): stand
    in front of it, bring the tips 4 cm off the cap, ramp the command forward, and confirm by force (finger
    normal force) and travel (the tips' advance after first contact, from forward kinematics). A palm press
    (fingers up, palm forward) was tried first: the arm cannot hold that wrist rotation at button height
    (measured 50 degrees off), and the tilted fingers reached the cap before the palm.
    Returns {success, contact_N, travel_m}."""
    log = log if log is not None else []
    centre, normal = np.asarray(centre, float), np.asarray(normal, float)
    n = normal[:2] / max(np.linalg.norm(normal[:2]), 1e-9)
    face = float(np.arctan2(-n[1], -n[0]))
    hand = M.Hand(ctx, side)
    hand.ik.pocket = M.mirror(TIP, side)
    lateral = M.mirror([0., -.12], side)[1]
    # The tips stop ~0.42 m ahead of the pelvis (the pick's grasp point is 0.40 ahead, 5 cm closer in).
    stance = centre[:2] - M.heading(face)[:2, :2] @ np.array([.42, lateral])
    ctx.set_phase("approach button")
    hand.reach("raise hand", M.ready(ctx, centre[2] - .15, side), 40, FLAT, refine=1)
    hand.offset[:] = 0.
    residual = M.arrive(ctx, stance, face, tolerance=.04)
    log.append({"press stance residual": round(residual, 3)})
    face = ctx.env.pose()[3]
    rot = M.heading(face)
    axis = M.heading(face)[:, 0]
    start = centre - axis * .04
    hand.reach("pre-press", start, 45, FLAT, rot=rot, refine=2)
    # Ramp the command forward (the compliant arm lags it by several centimetres); first contact is the
    # first palm-and-pad force above PRESS_CONTACT_N, travel the palm's advance after it.
    contact_at, travel, force = None, 0., 0.
    for k in range(int(PRESS_PUSH_M / PRESS_STEP_M)):
        hand.ramp("press", hand.pose(start + axis * PRESS_STEP_M * (k + 1), rot=rot, continuous=True), 5)
        samples = []
        for _ in range(3):
            ctx.tick()
            zones = ctx.env.tactile(side)["zones"]
            samples.append(sum(zones[z]["normal_N"] for z in ("index", "middle", "ring", "pinky", "palm")))
        force = max(samples)
        point = hand.ik.grasp()[0]
        if contact_at is None and force > PRESS_CONTACT_N:
            contact_at = point.copy()
            log.append({"press contact": round(force, 2), "k": k})
        if contact_at is not None:
            travel = float(axis @ (point - contact_at))
            if force > PRESS_CONFIRM_N and travel >= PRESS_TRAVEL_M:
                ctx.hold(.3)
                break
    clicked = contact_at is not None and force > PRESS_CONFIRM_N and travel >= PRESS_TRAVEL_M
    log.append({"press": {"force_N": round(force, 2), "travel_m": round(travel, 4), "confirmed": clicked}})
    ctx.set_phase("release button")
    hand.ramp("release button", hand.pose(start - axis * .04, rot=rot, continuous=True), 30)
    hand.ramp("retract", hand.pose(M.ready(ctx, centre[2] - .15, side)), 35, M.REST)
    ctx.player.overlay(hand.arms, None, seconds=.6)
    ctx.hold(.7)
    return {"success": bool(clicked), "contact_N": float(force), "travel_m": travel}


def pull_drawer(ctx, handle, surface_z, face=None, distance=.28, log=None):
    """Grasp a vertical drawer handle with the right hand's enveloping wrap (no lift), pull it ``distance``
    toward the robot (the arm draws back, then the robot steps back holding it), open the hand and withdraw.
    The grasp is confirmed on the tactile packet as for an object."""
    log = log if log is not None else []
    result = M.pick(ctx, handle, face=face, surface_z=surface_z, lift=0.)
    log.append({"handle grasp": {k: v for k, v in result.items() if k != "tactile"}})
    if not result["success"]:
        return {"success": False, "event": result["grasp_event"]}
    hand = ctx.dex
    yaw = ctx.env.pose()[3]
    axis = M.heading(yaw)[:, 0]
    grip = hand.ik.grasp()[0]
    arm = min(.12, distance)
    hand.reach("pull", grip - axis * arm, 60, yaw=yaw)
    held = ctx.env.tactile()["opposed_contact"]
    log.append({"pulled by arm": arm, "holding": held})
    if distance - arm > .04:
        M.step(ctx, -(distance - arm), yaw)
    held = ctx.env.tactile()["opposed_contact"]
    log.append({"stepped back": round(distance - arm, 3), "holding": held})
    # Let go: open, slide the hand back out to the right (the way it came in), then up and away.
    ctx.env.hand_force[:6] = M.FULL_FORCE
    point = hand.ik.grasp()[0]
    hand.fingers("open", np.r_[M.OPEN[:5], M.CLOSED[5]], .4)
    hand.fingers("open", np.r_[M.OPEN[:5], M.APPROACH_YAW], .3)
    hand.ramp("withdraw", hand.pose(point + M.heading(yaw) @ [-.02, M.SIDE, .01], yaw, continuous=True), 30)
    hand.ramp("withdraw", hand.pose(point + M.heading(yaw) @ [-.08, M.SIDE, .10], yaw), 25)
    hand.ramp("retract", hand.pose(M.ready(ctx, surface_z)), 35, M.REST)
    ctx.player.overlay(hand.arms, None, seconds=.6)
    ctx.hold(.7)
    ctx.dex = None
    return {"success": True, "pulled_m": distance, "held_through": bool(held)}


class Pair:
    """Both arms placing both palm centres at once (a two-palm squeeze)."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.right, self.left = M.Hand(ctx, "right"), M.Hand(ctx, "left")
        _palm(self.right)
        _palm(self.left)
        self.arms = self.right.arms

    TOE_IN = .30     # rad: palms turned in about the vertical, so the wrists stay outside the palm plane

    def pose(self, right_xyz, left_xyz, yaw):
        over = self.ctx.player.s.over
        q = np.empty(len(self.arms))
        for hand, xyz, sign in ((self.right, right_xyz, 1.), (self.left, left_xyz, -1.)):
            R = M.heading(yaw + sign * self.TOE_IN)
            start = over[1][hand.mine] if over is not None else M.NOMINAL
            target = np.asarray(xyz) + M.heading(self.ctx.env.pose()[3]) @ hand.offset
            q[hand.mine] = hand.ik.solve(target, R, start, continuous=over is not None)
        return q

    def ramp(self, phase, right_xyz, left_xyz, yaw, ticks, fingers=None):
        self.right.ramp(phase, self.pose(right_xyz, left_xyz, yaw), ticks,
                        None if fingers is None else fingers)
        if fingers is not None:
            self.ctx.env.hand_targets[6:12] = fingers

    def correct(self, right_xyz, left_xyz, ticks=12):
        for hand, xyz in ((self.right, right_xyz), (self.left, left_xyz)):
            hand.correct(xyz, ticks=ticks // 2)

    def contact(self):
        out = {}
        for side in ("right", "left"):
            z = self.ctx.env.tactile(side)["zones"]
            out[side] = z["palm"]["normal_N"] + sum(z[f]["normal_N"] for f in ("thumb", "index", "middle", "ring", "pinky"))
        return out


BOX_IN = .15         # squeeze: palm targets this far inside the box's end faces (the arm yields ~75 N/m)
BOX_OPEN = .07       # palms this far outside the end faces before the squeeze
BOX_LIFT = .08
BOX_HOLD_N = 10.     # each palm's normal force that holds the heaviest box (2.5 kg, friction ~1.2: 2 x 10 N);
                     # at 9.6 / 4.7 N the palms slid up the box ends and it never rose (Wave 2B smoke run)
BOX_FINGERS = np.array([.6, .6, .6, .6, 0., 0.])   # fingers hooked lightly over the end faces


def box_pick(ctx, centre, half_width, face, surface_z, log=None):
    """Squeeze a wide box between both palms: stand centred in front of it, bring the open palms to its
    end faces (``half_width`` either side of ``centre`` across the heading), press them in BOX_IN, confirm
    on both palms' normal force, lift."""
    log = log if log is not None else []
    centre = np.asarray(centre, float)
    pair = Pair(ctx)
    ctx.dex_pair = pair
    ctx.set_phase("approach box")
    stance = centre[:2] - M.heading(face)[:2, :2] @ [.36, 0.]
    for hand in (pair.right, pair.left):
        hand.offset[:] = 0.
    # Stand back from the table, raise both palms clear of it (hanging hands end up under the table edge),
    # then step straight in.
    back = stance - M.heading(face)[:2, 0] * M.BACK
    for attempt in range(3):
        M.arrive(ctx, back, face, lateral=.04)
        p = ctx.env.pose()
        lat0 = M.heading(p[3])[:, 1]
        up = M.body(ctx, [.22, 0., 0.])
        up[2] = surface_z + .14
        w0 = half_width + BOX_OPEN
        pair.ramp("raise palms", up - lat0 * w0, up + lat0 * w0, p[3], 50, np.zeros(6))
        ctx.set_phase("step in")
        # Straight steps only: an arrive's sidestep turns with both palms raised stalled (0.3-0.43 m
        # residuals); a small lateral error left here is taken up by the two-arm IK (the palm targets are
        # world points).
        error = M.heading(face)[:2, :2].T @ (stance - ctx.env.pose()[:2])
        M.step(ctx, float(error[0]), face)
        error = M.heading(face)[:2, :2].T @ (stance - ctx.env.pose()[:2])
        if abs(error[1]) <= .07 or attempt == 2:
            break
        # The short gait drifted sideways on the way in (measured 0.18 m): palms down, back out, again.
        log.append({"box step-in lateral": round(float(error[1]), 3), "retry": attempt + 1})
        ctx.set_phase("back out")
        M.step(ctx, -(float(error[0]) + M.BACK + .10), face)
        ctx.player.overlay(pair.arms, None, seconds=.6)
        ctx.hold(.6)
    residual = float(np.linalg.norm(stance - ctx.env.pose()[:2]))
    log.append({"box stance residual": round(residual, 3)})
    yaw = ctx.env.pose()[3]
    lat = M.heading(yaw)[:, 1]          # robot's left
    z = max(centre[2], surface_z + .05)
    # The palm centres 10 cm past the box's middle: the wrists (wider than the palm face) stay behind its
    # near face; at 4 cm both wrist links touched the box ends first.
    point = np.r_[centre[:2] + M.heading(yaw)[:2, 0] * .10, z]

    extra = {"right": 0., "left": 0.}       # added squeeze of a palm that pushed too weakly

    def at(offset, dz=0., squeeze=False):
        e = extra if squeeze else {"right": 0., "left": 0.}
        return (point - lat * (offset - e["right"]) + [0, 0, dz],
                point + lat * (offset - e["left"]) + [0, 0, dz])

    r, l = at(half_width + BOX_OPEN, .10)
    pair.ramp("raise palms", r, l, yaw, 50, M.OPEN * 0)
    for _ in range(2):
        pair.correct(r, l)
        pair.ramp("raise palms", r, l, yaw, 15)
    r, l = at(half_width + BOX_OPEN)
    pair.ramp("lower palms", r, l, yaw, 40)
    for _ in range(2):
        pair.correct(r, l)
        pair.ramp("lower palms", r, l, yaw, 15)
    r, l = at(half_width - BOX_IN)
    pair.ramp("squeeze", r, l, yaw, 50)
    ctx.env.hand_force[:] = .5
    pair.ramp("hook", r, l, yaw, 20, BOX_FINGERS)
    ctx.hold(.3)
    force = pair.contact()
    log.append({"squeeze N": {k: round(v, 1) for k, v in force.items()}})
    # Balance: a stance left off-centre extends one arm further and its palm pushes weakly (measured
    # 24 N / 4 N at 9 cm off); press each palm under BOX_HOLD_N 3 cm further in, at most three times.
    for _ in range(3):
        weak = [side for side, f in force.items() if f < BOX_HOLD_N]
        if not weak:
            break
        for side in weak:
            extra[side] += .03
        r, l = at(half_width - BOX_IN, squeeze=True)
        pair.ramp("squeeze", r, l, yaw, 25)
        ctx.hold(.3)
        force = pair.contact()
        log.append({"rebalanced N": {k: round(v, 1) for k, v in force.items()}, "extra_m": dict(extra)})
    # On the table, the box's friction takes part of one palm's push: confirm on the total and on contact
    # at both palms; the lift then loads both palms equally.
    if min(force.values()) < 1. or sum(force.values()) < BOX_HOLD_N:
        r, l = at(half_width + BOX_OPEN, .1)
        pair.ramp("open palms", r, l, yaw, 40, np.zeros(6))
        ctx.player.overlay(pair.arms, None, seconds=.6)
        ctx.hold(.6)
        ctx.dex_pair = None
        return {"success": False, "event": "SQUEEZE_NOT_CONFIRMED", "force_N": force}
    r, l = at(half_width - BOX_IN, BOX_LIFT, squeeze=True)
    pair.ramp("lift", r, l, yaw, 70)
    ctx.hold(.3)
    force = pair.contact()
    pair.hold_width, pair.surface_z, pair.height = half_width, surface_z, point[2] - surface_z
    pair.squeeze = BOX_IN + max(extra.values())
    log.append({"lifted N": {k: round(v, 1) for k, v in force.items()}})
    return {"success": bool(min(force.values()) > .75 * BOX_HOLD_N), "force_N": force}


def box_carry_pose(ctx, pair, height):
    """The box held in to the body for walking: 0.32 m ahead of the pelvis at ``height`` above it."""
    p = ctx.env.pose()
    yaw = p[3]
    lat = M.heading(yaw)[:, 1]
    point = M.body(ctx, [.30, 0., height])
    w = pair.hold_width - getattr(pair, "squeeze", BOX_IN)
    pair.ramp("carry", point - lat * w, point + lat * w, yaw, 60)


def box_place(ctx, target, face, log=None):
    """Carry the squeezed box to ``target`` (the mat centre), lower it there, open the palms, step back."""
    _, player, skills, _ = motion.load()
    log = log if log is not None else []
    pair = ctx.dex_pair
    target = np.asarray(target, float)
    w = pair.hold_width - getattr(pair, "squeeze", BOX_IN)
    rest_z = target[2] + pair.height
    ctx.set_phase("carry")
    stance = target[:2] - M.heading(face)[:2, :2] @ [.36, 0.]
    M.arrive(ctx, stance - M.heading(face)[:2, 0] * M.BACK, face, lateral=M.STAND_BACK_LATERAL)
    yaw = ctx.env.pose()[3]
    lat = M.heading(yaw)[:, 1]
    point = M.body(ctx, [.30, 0., 0.])
    point[2] = rest_z + .08
    pair.ramp("raise", point - lat * w, point + lat * w, yaw, 50)
    ctx.set_phase("step in")
    M.arrive(ctx, stance, face)
    yaw = ctx.env.pose()[3]
    lat = M.heading(yaw)[:, 1]
    point = np.r_[target[:2], rest_z + .06]
    pair.ramp("extend", point - lat * w, point + lat * w, yaw, 40)
    point = np.r_[target[:2], rest_z - .01]
    pair.ramp("lower", point - lat * w, point + lat * w, yaw, 50)
    ctx.hold(.3)
    pair.ramp("open palms", point - lat * (w + BOX_IN + BOX_OPEN), point + lat * (w + BOX_IN + BOX_OPEN), yaw, 30,
              np.zeros(6))
    up = point + [0, 0, .12]
    pair.ramp("withdraw", up - lat * (w + BOX_IN + BOX_OPEN), up + lat * (w + BOX_IN + BOX_OPEN), yaw, 30)
    ctx.env.hand_force[:] = 1.
    ctx.set_phase("step back")
    M.step(ctx, -.3, yaw)
    ctx.player.overlay(pair.arms, None, seconds=.9)
    ctx.hold(1.)
    ctx.dex_pair = None
    force = pair.contact()
    log.append({"released N": {k: round(v, 1) for k, v in force.items()}})
    return {"success": max(force.values()) < 1.}
