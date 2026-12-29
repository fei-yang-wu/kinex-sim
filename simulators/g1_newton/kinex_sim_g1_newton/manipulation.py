"""Right-hand enveloping power grasp: arm IK, finger programs, table pick and place, slip reflex.

Grasp geometry (right wrist_yaw_link frame): fingers along +x, palm normal +y,
finger stack along z (index +z, pinky -z), MCP joints at x = 0.178. HALO
seated the object 7 cm beyond the MCP joints (`GRASP = [.21, .062, 0]`), so
only the fingertips reached it and the fingers stayed nearly straight. Here
the object's axis sits at `POCKET`, 2.2 cm beyond the MCP joints and 2.3 cm
off the palm face: closed to their servo limit, the proximal and intermediate
phalanges wrap around it and the thumb, pre-rotated to oppose (yaw 1.3),
closes on its near side. A deeper pocket drives the object into the opposed
thumb (measured: 50-500 N interpenetration forces), so the wrap rather than
the palm carries the load.

Every input to these programs is either a goal the caller supplies (a point
on a table, a heading) or the robot's own measured state and hand packet
(`Episode.tactile`): no object pose, no shear, no friction ratio.
"""
import mujoco as mj
import numpy as np

from . import motion

POCKET = np.array([.195, .050, 0.])
OPEN = np.array([0., 0., 0., 0., 0., 1.3])
CLOSED = np.array([1.7, 1.7, 1.7, 1.7, .5, 1.3])
REST = np.zeros(6)
HI = np.array([1.7, 1.7, 1.7, 1.7, .5, 1.3])
# Per-digit force limit during the grip (N m; the RH56DFTP's per-finger force threshold). Thumb, index and
# middle squeeze at the servo limit; ring and pinky close into a light cage. The thumb opposes at the
# index-middle level (z = 0.01-0.03 m in the wrist frame), so full ring and pinky force would push the
# object's lower half past the thumb and spin it in the hand (measured: 11 deg at the close, 41 deg after a
# walk at full force; 4 and 10 deg with these limits).
GRIP_FORCE = np.array([.3, .4, 1., 1., 1., 1.])
FULL_FORCE = np.ones(6)
THUMB_FIRST_S = .5
SETTLE_FORCE = np.array([.08, .08, .12, .12, .15, .15])  # per-digit limits while a placed object settles
# (thumb yaw included: at full force, ramped from its blocked angle to opposition, it pushed a placed
# cylinder 8.5 cm sideways and tipped it over during the release; deterministic CPU trace, shelf seed 0)
SETTLE_S = .4
APPROACH_YAW = 0.     # thumb yaw while the open hand slides in; swung to CLOSED[5] (opposition) before the close
DT = .02
NOMINAL = np.zeros(7)
POSTURE = .002
ROTATION = .2
# Right-arm bounds: shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw (HALO's natural box).
NATURAL = np.array([[-1.6, -.9, -.9, -.6, -1.2, -1.2, -1.2], [.7, .25, .9, 1.6, 1.2, 1.2, 1.2]])
STANDOFF = np.array([.40, -.06])       # object relative to the pelvis at the grasp, heading axes
READY = np.array([.16, -.19, .16])     # grasp point relative to the pelvis: hand raised and clear
CLEARANCE = .12                        # ready grasp point above the support surface (arm sag ~5 cm)
CARRY = np.array([.34, -.10, .14])
STOW = np.array([.30, -.12, .12])
RAISE_SEAT = .015                      # grasp this far above the object's mid-height: the pinky clears the support
SIDE = -.14                            # the open hand slides in from this far right of the object
LIFT = .10
PRESS = -.015                          # lower this far below the grasp seat: the loaded arm sags ~1 cm short
RELEASE_DZ = -.012
UNLOAD_RISE, UNLOAD_MOVE = .004, .01   # measured grasp point rise / motion that ends the arm's unload at release
BACK = .25
OFFSET_CAP = .12                       # tracking correction bound: a loaded, raised arm sags up to ~13 cm
ATTEMPTS = 2               # grasp attempts (one re-aim)
ALIGN_TOLERANCE = .02      # measured pocket to goal before the close
HIGH_CLOSER = .03          # stance this much closer for grasp points high above the pelvis (0.06 put the
                           # shoulder at its roll limit on a 0.91 m table: no lift)
ALIGN_SETTLE_S = .4         # hold before each pre-close pocket check
PICK_STANCE_TOL = .045     # stance tolerance along the heading for a pick
OPENED_RAD = .3             # finger joint angle below which a finger counts as open
STAND_BACK_LATERAL = .15   # lateral tolerance at the stand-back point before a place (the step-in corrects)
ARRIVE_LIMIT = .15         # largest stance error (m) from which pick still reaches
DEBUG = bool(int(__import__("os").environ.get("G1_NEWTON_DEBUG", "0")))


def mirror(v, side):
    """A right-hand constant for ``side``: the left hand mirrors the lateral (y) component."""
    v = np.array(v, float)
    if side == "left":
        v[..., 1] *= -1
    return v


def natural(side):
    """Arm joint bounds; the left shoulder roll mirrors the right one's."""
    out = NATURAL.copy()
    if side == "left":
        out[:, 1] = -NATURAL[::-1, 1]
    return out


def other(side):
    return "left" if side == "right" else "right"


def heading(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


class HandIK:
    """One arm's damped least squares on the CPU kinematic mirror of the measured body."""

    def __init__(self, episode, side="right"):
        _, _, skills, _ = motion.load()
        self.episode, self.m, self.side = episode, episode.cpu, side
        self.d = mj.MjData(self.m)
        names = [episode.joint_names[i] for i in (skills.ARMS[1::2] if side == "right" else skills.ARMS[0::2])]
        joints = [self.m.joint(n) for n in names]
        self.qadr = np.array([j.qposadr[0] for j in joints])
        self.vadr = np.array([j.dofadr[0] for j in joints])
        lo, hi = self.m.jnt_range[[j.id for j in joints]].T
        bounds = natural(side)
        self.lo, self.hi = np.maximum(lo, bounds[0]), np.minimum(hi, bounds[1])
        self.wrist = self.m.body(f"{side}_wrist_yaw_link").id
        self.jac = np.zeros((2, 3, self.m.nv))
        self.pocket = mirror(POCKET, side)   # the grasp point in the wrist frame; after a grasp, the held object's

    def grasp(self, d=None):
        """World grasp pocket and wrist axes of a state (default: the measured one)."""
        d = self.episode.kinematics() if d is None else d
        rot = d.xmat[self.wrist].reshape(3, 3)
        return d.xpos[self.wrist] + rot @ self.pocket, rot.copy()

    def solve(self, xyz, rot, q, continuous=False):
        """``continuous``: seed from ``q`` only, so the solution stays on the current arm branch (a slide
        through Cartesian waypoints then moves the hand along the line between them)."""
        seeds = (q,) if continuous else (q, NOMINAL)
        best = min((self._solve(xyz, rot, seed) for seed in seeds), key=lambda r: r[0])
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
        d.qpos[:] = self.episode.kinematics().qpos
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
    """Arm overlay and finger targets of one hand for one grasp, kept between pick and place."""

    def __init__(self, ctx, side="right"):
        _, _, skills, _ = motion.load()
        self.ctx, self.episode, self.ik, self.arms = ctx, ctx.env, HandIK(ctx.env, side), skills.ARMS
        self.side = side
        # Overlay columns of this arm and of the other; hand servo indices (0-5 right, 6-11 left).
        self.mine, self.theirs = (slice(1, None, 2), slice(0, None, 2)) if side == "right" else \
            (slice(0, None, 2), slice(1, None, 2))
        self.h = slice(0, 6) if side == "right" else slice(6, 12)
        self.f4 = slice(self.h.start, self.h.start + 4)
        self.idle = ctx.lib["idle"].joints[:, skills.ARMS].mean(0)
        self.left = self.idle[self.theirs]
        self.offset = np.zeros(3)   # tracking correction, pelvis heading axes
        self.rot_offset = np.eye(3)  # orientation tracking correction (world), for orientation-held reaches
        self.reflex = {"slip_detected": False, "slip_arrests": 0, "last_event": None}

    def pose(self, xyz, yaw=None, rot=None, continuous=False):
        """Arm overlay placing the grasp point at world ``xyz`` with the wrist at heading ``yaw`` (finger
        stack vertical) or, if given, at the world rotation ``rot``."""
        ctx = self.ctx
        yaw = ctx.env.pose()[3] if yaw is None else yaw
        over = ctx.player.s.over
        start = over[1][self.mine] if over is not None else NOMINAL
        q = np.empty(len(self.arms))
        target = np.asarray(xyz) + heading(ctx.env.pose()[3]) @ self.offset
        wrist = heading(yaw) if rot is None else self.rot_offset @ rot
        # The other arm keeps its overlay when it holds something (bimanual); otherwise the idle posture.
        held = getattr(ctx, "dex_left" if self.side == "right" else "dex", None)
        q[self.theirs] = over[1][self.theirs] if (held is not None and over is not None) else self.left
        q[self.mine] = self.ik.solve(target, wrist, start, continuous)
        return q

    def slide(self, phase, start, xyz, ticks, yaw=None, steps=4):
        """Move the grasp point from ``start`` to ``xyz`` along the straight line, through ``steps``
        waypoints on one arm branch. A single joint-space ramp between distant IK solutions sweeps the hand
        along a curve: measured 7 cm sideways through the object on a high table."""
        start, xyz = np.asarray(start, float), np.asarray(xyz, float)
        for k in range(1, steps + 1):
            self.ramp(phase, self.pose(start + (xyz - start) * k / steps, yaw, continuous=True),
                      max(1, ticks // steps))

    def reach(self, phase, xyz, ticks, fingers=None, yaw=None, refine=0, rot=None, continuous=False):
        self.ramp(phase, self.pose(xyz, yaw, rot, continuous), ticks, fingers)
        for _ in range(refine):
            error = self.correct(xyz, rot=rot)
            if DEBUG:
                print(f"   reach {phase}: error {np.round(error, 3)} offset {np.round(self.offset, 3)}")
            self.ramp(phase, self.pose(xyz, yaw, rot, continuous), 15)
        if DEBUG:
            p = self.ctx.env.pose()
            point, rot = self.ik.grasp()
            ik_point = self.ik.grasp(self.ik.d)[0]
            print(f"   reach {phase} done: ik residual {np.round(np.asarray(xyz) + heading(p[3]) @ self.offset - ik_point, 3)} "
                  f"ik q {np.round(self.ik.d.qpos[self.ik.qadr], 2)} lo {np.round(self.ik.lo, 2)} hi {np.round(self.ik.hi, 2)}")
            q_now = self.episode.joints()[0][self.arms[self.mine]]
            print(f"   reach {phase} done: measured q {np.round(q_now, 2)} overlay {np.round(self.ctx.player.s.over[1][self.mine], 2)}")
            print(f"   reach {phase} done: residual {np.round(np.asarray(xyz) - point, 3)} "
                  f"in-wrist {np.round(rot.T @ (np.asarray(xyz) - point) + mirror(POCKET, self.side), 3)} pelvis {np.round(p, 3)}")

    def ramp(self, phase, q, ticks, fingers=None):
        ctx, episode = self.ctx, self.episode
        ctx.set_phase(phase)
        player = ctx.player
        if player.s.over is None or player.s.ow == 0:
            player.overlay(self.arms, q, seconds=ticks * DT)
            start = None
        else:
            start = player.s.over[1].copy()
        hand = episode.hand_targets[self.h].copy()
        for k in range(1, ticks + 1):
            a = k / ticks
            a = a * a * (3 - 2 * a)
            if start is not None:
                player.overlay(self.arms, start + a * (q - start))
            if fingers is not None:
                episode.hand_targets[self.h] = hand + a * (np.asarray(fingers) - hand)
            ctx.tick()

    def fingers(self, phase, target, seconds):
        self.ramp(phase, self.ctx.player.s.over[1], max(1, int(seconds / DT)), target)

    def release(self, xyz):
        """Stop squeezing, open the thumb, then the fingers, while the seat target keeps lowering.

        Every digit stays compliant (SETTLE_FORCE) until the four fingers read open (joint encoders, at most
        1 s), and the thumb's yaw is held at its measured angle throughout: a digit driven past the angle at
        which the object blocks it pushes the freed object over."""
        rot = getattr(self, "place_rot", None)
        # Unload the arm while the grip is still firm. The lower's corrections wind the tracking offset up
        # against the blocked seat (measured on the high shelf: command 5.5 cm below and 4.8 cm beside the
        # grasp point); once the digits soften, the wrist springs toward that command and drags the object's
        # top over. Command the measured grasp point (forward kinematics) and unwind the offset toward the
        # free-space one learned before the object touched down, in steps, until the hand starts to rise or
        # move (joint encoders): there the arm no longer presses. The free offset alone is stale at the seat's
        # posture (measured: it lifted a block 3.7 cm off the mat on the local table).
        point = self.ik.grasp()[0]
        start, free = self.offset.copy(), getattr(self, "free_offset", None)
        steps = 6 if free is not None else 0
        for k in range(1, steps + 1):
            self.offset[:] = start + (free - start) * k / steps
            self.ramp("release", self.pose(point, rot=rot, continuous=True), 5)
            now = self.ik.grasp()[0]
            if now[2] - point[2] > UNLOAD_RISE or np.linalg.norm(now - point) > UNLOAD_MOVE:
                self.offset[:] = start + (free - start) * (k - 1) / steps
                break
        self.ramp("release", self.pose(point, rot=rot, continuous=True), 8)
        held = self.episode.hand_joints()[0][self.h]
        # Go compliant: light per-digit force limits let a slightly tilted object settle flat on its base
        # before anything opens.
        self.episode.hand_force[self.h] = SETTLE_FORCE
        self.ramp("release", self.ctx.player.s.over[1], int(SETTLE_S / DT), held)
        for k, (target, ticks) in enumerate(((np.r_[held[:4], 0., held[5]], 8), (np.r_[OPEN[:5], held[5]], 12))):
            self.ramp("release", self.pose(point + [0., 0., RELEASE_DZ * (k + 1) / 2], rot=rot, continuous=True),
                      ticks, target)
        for _ in range(50):
            if self.episode.hand_joints()[0][self.f4].max() < OPENED_RAD:
                break
            self.ctx.tick()
        self.episode.hand_force[self.h] = FULL_FORCE

    def correct(self, xyz, ticks=12, rot=None):
        ctx = self.ctx
        error = np.zeros(3)
        for _ in range(ticks):
            ctx.tick()
            error += (np.asarray(xyz) - self.ik.grasp()[0]) / ticks
        if rot is not None:
            # Turn the commanded wrist rotation by the measured orientation error (at most 0.15 rad a step,
            # 0.4 rad in all).
            self.rot_offset = _limit(rot @ self.ik.grasp()[1].T, .15) @ self.rot_offset
            self.rot_offset = _limit(self.rot_offset, .4)
        step = heading(ctx.env.pose()[3]).T @ error
        self.offset += step * min(1., .05 / max(np.linalg.norm(step), 1e-9))
        self.offset *= min(1., OFFSET_CAP / max(np.linalg.norm(self.offset), 1e-9))
        return error


def _limit(R, angle):
    """The rotation R, scaled down to at most ``angle`` radians about the same axis."""
    theta = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1., 1.)))
    if theta <= angle or theta < 1e-9:
        return R
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(theta))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def grasp_confirmed(packet):
    """Thumb opposed to the fingers, and at least two closing digits blocked by contact."""
    blocked = [d for d in ("pinky", "ring", "middle", "index") if packet["digits"][d]["status"] == "stalled_contact"]
    return packet["opposed_contact"] and len(blocked) >= 2


class SlipMonitor:
    """HALO's 50 Hz slip reflex on hardware signals: grip force drop, fingers closing past their recent
    angles, or centre-of-pressure drift in the wrist frame. Each detection squeezes once, a bounded number
    of times."""

    DROP, COLLAPSE_RAD, COLLAPSE_DIGITS, DRIFT_M = .5, .12, 2, .012
    WINDOW, PERSIST, SETTLE, MAX_ARRESTS = 15, 3, 12, 3
    SQUEEZE = np.array([.10, .10, .10, .10, .04, 0.])

    def __init__(self, hand):
        self.hand, self.episode = hand, hand.episode
        self.history, self.wait, self.count, self.arrests = [], self.SETTLE, 0, 0

    def signals(self):
        packet = self.episode.tactile(self.hand.side)
        zones = packet["zones"]
        fingers = ("index", "middle", "ring", "pinky")
        grip = zones["thumb"]["normal_N"] + sum(zones[t]["normal_N"] for t in fingers)
        total = sum(zones[t]["normal_N"] for t in fingers)
        centre = (sum(zones[t]["normal_N"] * np.asarray(zones[t]["cop_wrist_m"]) for t in fingers
                      if zones[t]["cop_wrist_m"] is not None) / total) if total > 1e-6 else None
        return grip, [zones["thumb"]["cop_wrist_m"], centre], self.episode.hand_joints()[0][self.hand.f4].copy()

    def __call__(self):
        now = self.signals()
        if self.wait:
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
        reflex = self.hand.reflex
        reflex["slip_detected"] = self.count >= self.PERSIST
        if reflex["slip_detected"] and self.arrests < self.MAX_ARRESTS:
            h = self.hand.h
            self.episode.hand_targets[h] = np.minimum(self.episode.hand_targets[h] + self.SQUEEZE, HI)
            self.arrests += 1
            reflex["slip_arrests"] += 1
            reflex["last_event"] = "SLIP_ARRESTED"
            self.count, self.wait = 0, self.SETTLE


# ------------------------------------------------------------------ locomotion helpers (HALO's short gait)
def bearing(ctx, xy):
    x, y, _ = ctx.pose()
    return float(np.arctan2(xy[1] - y, xy[0] - x))


def walk_to(ctx, goal, face, stop=.10, max_ticks=3000):
    """Short-gait walk to a pelvis goal, then turn on the spot to ``face``."""
    guard = getattr(ctx, "guard", None)
    if guard is not None:
        # A program that watches the way ahead (nav.guarded_walk) walks instead.
        return guard(goal, face, stop)
    _, player, skills, _ = motion.load()
    goal = np.asarray(goal, float)
    if np.linalg.norm(goal - ctx.pose()[:2]) > stop + .04:
        motion.turn_to(ctx, bearing(ctx, goal), tol=.03)
        clip = motion.short_gait(ctx, "walk")
        end, start = clip.loop_point()
        ctx.player.switch(clip, start, blend=16)
        best = np.inf
        for _ in range(max_ticks):
            distance = float(np.linalg.norm(goal - ctx.pose()[:2]))
            if distance <= stop or distance > best + .05:
                break
            best = min(best, distance)
            if ctx.player.index >= end:
                ctx.player.switch(clip, start, 12)
            error = player.wrap(bearing(ctx, goal) - ctx.pose()[2])
            ctx.tick(player.Command(omega=float(np.clip(2. * error, -.45, .45))))
        skills.to_idle(ctx, .65, 12)
    motion.turn_to(ctx, face, tol=.02)
    ctx.hold(.3)


def arrive(ctx, goal, face, tolerance=.06, lateral=.10, retries=1):
    """`_arrive`, and when the stance is still out of reach (sidesteps beside a table overshoot), back off
    0.5 m along ``face`` and approach again with a straight walk."""
    residual = _arrive(ctx, goal, face, tolerance, lateral)
    for _ in range(retries):
        if residual <= ARRIVE_LIMIT:
            break
        ctx.set_phase("re-approach")
        step(ctx, -.5, face)
        residual = _arrive(ctx, goal, face, tolerance, lateral)
    return residual


def _arrive(ctx, goal, face, tolerance=.06, lateral=.10):
    """Reach a pelvis stance facing ``face``: walk to a point BACK behind it when far, then remove the
    sideways error by turning a quarter turn and stepping, and the remaining error along ``face`` with
    short steps. The clip bank's short gait drifts sideways over a few tenths of a metre, so the last
    approach is always straight along the heading."""
    _, _, skills, _ = motion.load()
    goal = np.asarray(goal, float)
    last = np.inf
    for _ in range(5):
        if np.linalg.norm(goal - ctx.pose()[:2]) > .45:
            # Far (also after a stepping turn walked backwards): walk, then correct.
            walk_to(ctx, goal - heading(face)[:2, 0] * BACK, face, stop=.10)
        face_to(ctx, face)
        error = heading(face)[:2, :2].T @ (goal - ctx.pose()[:2])
        if np.linalg.norm(error) > last - .01:
            break       # no progress: a sidestep's stepping turns overshoot as much as they correct
        last = float(np.linalg.norm(error))
        if DEBUG:
            print(f"   arrive: goal {np.round(goal, 3)} pose {np.round(ctx.pose(), 3)} error {np.round(error, 3)}")
        if abs(error[1]) > lateral:
            side = face + np.sign(error[1]) * np.pi / 2
            face_to(ctx, side)
            step(ctx, abs(error[1]), side)
        elif abs(error[0]) > tolerance:
            step(ctx, error[0], face)
        else:
            break
    face_to(ctx, face)
    residual = float(np.linalg.norm(goal - ctx.pose()[:2]))
    if DEBUG:
        print(f"   arrive end: pose {np.round(ctx.pose(), 3)} env {np.round(ctx.env.pose(), 3)} face {face:.3f}"
              f" residual {residual:.3f}")
    return residual


def face_to(ctx, face, tolerance=.04, tries=3):
    """Turn until the heading is within ``tolerance`` of ``face``. A turn on the spot (turn_to) can stop
    short or stall: final_rate03 sometimes holds its stance against the 15 degree heading lead (measured
    0.006 rad a try after a sidestep, holding an object). A stalled turn continues as a stepping turn:
    short backward steps with the yaw-rate command, which the tracker follows."""
    _, player, skills, _ = motion.load()
    for k in range(tries):
        error = player.wrap(face - ctx.pose()[2])
        if abs(error) < tolerance:
            return True
        motion.turn_to(ctx, face, tol=.02)
        ctx.hold(.2)
        after = player.wrap(face - ctx.pose()[2])
        if abs(after) > tolerance and abs(error) - abs(after) < .08:
            stepping_turn(ctx, face)
            after = player.wrap(face - ctx.pose()[2])
        if DEBUG:
            print(f"   face_to {face:.3f}: try {k} error {error:.3f} -> {after:.3f}")
    return abs(player.wrap(face - ctx.pose()[2])) < tolerance


def stepping_turn(ctx, face, seconds=2.5):
    _, player, skills, _ = motion.load()
    clip = motion.short_gait(ctx, "back")
    end, loop = clip.loop_point()
    ctx.player.switch(clip, loop, blend=16)
    for _ in range(int(seconds / DT)):
        error = player.wrap(face - ctx.pose()[2])
        if abs(error) < .08:
            break
        if ctx.player.index >= end:
            ctx.player.switch(clip, loop, 12)
        ctx.tick(player.Command(omega=float(np.clip(1.5 * error, -.45, .45))))
    skills.to_idle(ctx, .65, 12)
    motion.turn_to(ctx, face, tol=.02)
    ctx.hold(.2)


def step(ctx, distance, face):
    """Short-gait steps straight ahead (or back, if negative) along ``face``."""
    _, player, skills, _ = motion.load()
    if abs(distance) < .04:
        return
    start = ctx.pose()[:2].copy()
    axis = heading(face)[:2, 0]
    clip = motion.short_gait(ctx, "walk" if distance > 0 else "back")
    end, loop = clip.loop_point()
    ctx.player.switch(clip, loop, blend=16)
    for _ in range(300):
        if abs(axis @ (ctx.pose()[:2] - start)) >= abs(distance) - .05:
            break
        if ctx.player.index >= end:
            ctx.player.switch(clip, loop, 12)
        ctx.tick(player.Command(omega=float(np.clip(1.5 * player.wrap(face - ctx.pose()[2]), -.45, .45))))
    skills.to_idle(ctx, .65, 12)
    motion.turn_to(ctx, face, tol=.02)
    ctx.hold(.3)


def standoff(xyz, face, pelvis_z=.78, side="right", lateral=None):
    """Pelvis stance for a grasp point: 0.40 m behind it, closer for points high above the pelvis, where
    final_rate03 tracks an extended arm poorly (measured 14 cm short at 0.21 m above the pelvis).
    ``lateral``: the grasp point's offset to the robot's left (default: STANDOFF's, mirrored per side)."""
    high = float(np.clip((xyz[2] - pelvis_z - .10) / .10, 0., 1.))
    off = mirror(STANDOFF, side) if lateral is None else np.array([STANDOFF[0], lateral])
    return np.asarray(xyz[:2], float) - heading(face)[:2, :2] @ (off - [HIGH_CLOSER * high, 0.])


def ready(ctx, surface_z, side="right"):
    """The raised, clear hand pose: READY, or higher so the hand passes 12 cm over the support surface."""
    p = ctx.env.pose()
    r = mirror(READY, side)
    return body(ctx, np.r_[r[:2], max(r[2], surface_z + CLEARANCE - p[2])])


def body(ctx, rel):
    p = ctx.env.pose()
    return np.r_[p[:2], p[2]] + heading(p[3]) @ rel


# ------------------------------------------------------------------ programs
def holding(ctx, side):
    return getattr(ctx, "dex" if side == "right" else "dex_left", None)


def _keep(ctx, side, hand):
    if side == "right":
        ctx.dex = hand
    else:
        ctx.dex_left = hand


def pick(ctx, xyz, face=None, surface_z=None, object_yaw=None, side="right", lateral=None, lift=LIFT,
         stance=True):
    """Walk to the grasp stance facing ``face``, slide the open hand in level, wrap the object, lift.

    ``xyz``: the grasp point (the object's axis at mid-height); ``surface_z``: the supporting surface,
    from which the place program seats the object at the same height; ``object_yaw``: a box's heading as
    vision estimates it (None for round objects): the palm then meets the face nearest the robot's
    heading flat instead of on a corner. ``side``: the hand; ``lateral``: the grasp point's stance offset
    to the robot's left (two-object picks from one stance); ``lift``: 0 grasps without lifting (a handle);
    ``stance``: False keeps the current stance (the second hand of a bimanual pick)."""
    _, _, skills, _ = motion.load()
    xyz = np.asarray(xyz, float)
    hand = Hand(ctx, side)
    _keep(ctx, side, hand)
    h = hand.h
    surface_z = xyz[2] - .06 if surface_z is None else float(surface_z)
    xyz = xyz + [0., 0., RAISE_SEAT]
    hand.seat_height = float(xyz[2] - surface_z)
    pose = ctx.env.pose()
    rel = mirror(heading(pose[3])[:2, :2].T @ (xyz[:2] - pose[:2]), side)
    near = bool(.30 <= rel[0] <= .50 and -.16 <= rel[1] <= .04)
    if face is None:
        face = pose[3] if near else bearing(ctx, xyz)
    face = float(face)
    near = (near and abs(motion.load()[1].wrap(face - pose[3])) < .1) or not stance
    ctx.set_phase("align")
    ctx.hold(.3)
    hand.reach("raise hand", ready(ctx, surface_z, side), 45, OPEN, refine=1)
    hand.offset[:] = 0.
    ctx.set_phase("approach")
    if not near and arrive(ctx, standoff(xyz, face, pose[2], side, lateral), face,
                           tolerance=PICK_STANCE_TOL) > ARRIVE_LIMIT:
        # A stance this far off puts the goal outside the arm's reach: report instead of reaching.
        hand.reflex["last_event"] = "STANCE_NOT_REACHED"
        _keep(ctx, side, None)
        return {"success": False, "grasp_event": "STANCE_NOT_REACHED", "tactile": ctx.env.tactile(side),
                "attempts": 0}
    yaw = ctx.env.pose()[3]
    if object_yaw is not None:
        turns = np.round(motion.load()[1].wrap(yaw - object_yaw) / (np.pi / 2))
        yaw = float(object_yaw + turns * np.pi / 2)
    side_in = heading(yaw) @ mirror([0., SIDE, .015], side)
    approach = np.r_[OPEN[:5], APPROACH_YAW]
    # Correct the reach 6 cm above the slide height first: on a high table the extended arm first falls
    # ~13 cm short and ~5 cm low, and the hand base would land on the table top.
    hand.reach("pre-shape", xyz + side_in + [0., 0., .06], 40, approach, yaw, refine=2)
    for attempt in range(ATTEMPTS):
        if attempt:
            # Re-aim: open, park the thumb, back out to the slide-in point, slide in again with the
            # offset the first attempt learned.
            ctx.set_phase("re-aim")
            ctx.env.hand_force[h] = FULL_FORCE
            hand.fingers("reopen", np.r_[OPEN[:5], CLOSED[5]], .35)
            hand.fingers("park thumb", np.r_[OPEN[:5], APPROACH_YAW], .3)
            hand.ramp("back out", hand.pose(xyz + side_in, yaw), 30)
        hand.reach("pre-grasp", xyz + side_in, 25, np.r_[OPEN[:5], APPROACH_YAW], yaw=yaw, refine=1)
        # Optional stepped evaluation hook. Only the sensed support and commanded and
        # measured grasp-pocket poses cross this boundary. No judge or scene handles.
        guard = getattr(ctx, "grasp_guard", None)
        if guard is not None and not guard.reserve(xyz + side_in, xyz, hand.ik.grasp()[0], surface_z):
            _keep(ctx, side, None)
            return {"success": False, "grasp_event": "APPROACH_REJECTED", "attempts": attempt}
        hand.slide("align", xyz + side_in, xyz, 36, yaw)
        hand.reach("align", xyz, 10, yaw=yaw, refine=2, continuous=True)
        # Proprioceptive check before the close: the measured pocket within 2 cm of the goal (the
        # extended arm on a high table settles a few centimetres high).
        # Settle first: a high-table arm keeps rising for a few tenths of a second after a ramp (measured
        # 7.6 cm during the close), so a pocket measured at once can look aligned and not be.
        for _ in range(3):
            ctx.hold(ALIGN_SETTLE_S)
            error = xyz - hand.ik.grasp()[0]
            if np.linalg.norm(error) < ALIGN_TOLERANCE:
                break
            hand.correct(xyz)
            hand.ramp("align", hand.pose(xyz, yaw, continuous=True), 20)
        ctx.hold(.2)
        # Where the object sits in the hand: the goal point seen from the measured wrist, just before the
        # close.
        point, rot = hand.ik.grasp()
        if guard is not None and not guard.observe(point):
            _keep(ctx, side, None)
            return {"success": False, "grasp_event": "APPROACH_DEVIATED", "attempts": attempt}
        held = rot.T @ (xyz - point) + hand.ik.pocket
        # The wrist's measured world orientation around the upright object: the place reproduces it (turned
        # by the change of heading), so an object held at the hand's grasp tilt is set down upright.
        hand.grasp_rot, hand.grasp_yaw = rot.copy(), yaw
        if APPROACH_YAW != CLOSED[5]:
            hand.fingers("oppose", np.r_[OPEN[:5], CLOSED[5]], .3)
        ctx.env.hand_force[h] = GRIP_FORCE
        # Thumb first: it curls onto the object's near face while the fingers stay open, so the fingers then
        # squeeze the object against a placed thumb instead of shoving it into a straight one.
        if THUMB_FIRST_S > 0:
            hand.fingers("close", np.r_[OPEN[:4], CLOSED[4:]], THUMB_FIRST_S)
        hand.fingers("close", CLOSED, .5)
        ctx.hold(.3)
        packet = ctx.env.tactile(side)
        if DEBUG:
            point, _ = hand.ik.grasp()
            print(f"   close {attempt}: pocket error {np.round(xyz - point, 3)} zones "
                  f"{ {z: round(v['normal_N'], 1) for z, v in packet['zones'].items()} } digits "
                  f"{ {d: (round(float(np.degrees(v['q_rad'])), 0), v['status']) for d, v in packet['digits'].items()} }")
        if grasp_confirmed(packet):
            break
    else:
        hand.reflex["last_event"] = "GRASP_INSUFFICIENT_CONTACTS"
        ctx.env.hand_force[h] = FULL_FORCE
        hand.fingers("reopen", OPEN, .35)
        hand.ramp("retract", hand.pose(xyz + side_in, yaw), 30)
        hand.ramp("retract", hand.pose(ready(ctx, surface_z, side)), 35, OPEN)
        ctx.hold(.3)
        _keep(ctx, side, None)
        return {"success": False, "grasp_event": "GRASP_INSUFFICIENT_CONTACTS", "tactile": packet,
                "attempts": ATTEMPTS}
    hand.reflex["last_event"] = "GRASP_CONFIRMED"
    hand.ik.pocket = held
    if lift:
        hand.reach("lift", xyz + heading(yaw) @ [0., 0., lift], 70, yaw=yaw, refine=1)
    ctx.hold(.3)
    return {"success": bool(ctx.env.tactile(side)["opposed_contact"]), "grasp_event": "GRASP_CONFIRMED",
            "tactile": packet, "attempts": attempt + 1}


def stow(ctx, side="right", back=True):
    """Back away from the source table and bring the held object in to the body: done once after a pick,
    before any turn on the spot (an arm left over the table sweeps the object off it)."""
    hand = holding(ctx, side)
    if hand is None or getattr(hand, "stowed", False):
        return
    ctx.set_phase("back off")
    if back:
        step(ctx, -BACK, ctx.env.pose()[3])
    # Stow no lower than 4 cm of object clearance over the source surface: on a high table a fixed stow
    # height drags the object's base across the table edge.
    p = ctx.env.pose()
    low = getattr(hand, "surface_z", -np.inf) + hand_height(hand) + .04 - p[2]
    stowed = mirror(STOW, side)
    hand.reach("stow", body(ctx, np.r_[stowed[:2], max(stowed[2], low)]), 60, refine=1)
    hand.stowed = True


def place(ctx, target, face=None, relook=None, tilt=None, side="right", lateral=None, accept=.25, stance=True,
          release_check=None):
    """Carry the held object to ``target`` (a point on a surface), set it down upright and let go.
    ``relook``: optional callable returning a refined target (perception from the stand-back point) or None.
    ``tilt``: optional callable(pocket xyz) returning the held object's measured axis (vision) or None; the
    wrist turns by the axis' tilt before the object is lowered, so an object that rotated in the hand
    still lands on its base. ``side``/``lateral``: the hand and its stance offset as for `pick`; ``accept``:
    the largest correction a relook may make (a target that moved); ``stance``: False places from where
    the robot stands (the second hand of a bimanual place)."""
    _, player, skills, _ = motion.load()
    target = np.asarray(target, float)
    hand = holding(ctx, side)
    if hand is None:
        raise RuntimeError("place needs a held object (pick first)")
    face = ctx.env.pose()[3] if face is None else float(face)
    here = ctx.env.pose()
    rest = target + [0., 0., hand_height(hand)]
    goal = standoff(rest, face, here[2], side, lateral)
    moved = float(np.linalg.norm(goal - here[:2]))
    stow(ctx, side)
    ctx.set_phase("carry")
    ctx.on_tick = SlipMonitor(hand)
    try:
        if stance:
            arrive(ctx, goal - heading(face)[:2, 0] * BACK, face, lateral=STAND_BACK_LATERAL)
        if relook is not None:
            seen = relook()
            if seen is not None and np.linalg.norm(np.asarray(seen) - target) < accept:
                target = np.asarray(seen, float)
                rest = target + [0., 0., hand_height(hand)]
                goal = standoff(rest, face, here[2], side, lateral)
                if stance and np.linalg.norm(goal - heading(face)[:2, 0] * BACK - ctx.env.pose()[:2]) > .06:
                    arrive(ctx, goal - heading(face)[:2, 0] * BACK, face, lateral=STAND_BACK_LATERAL)
        lifted = np.r_[body(ctx, mirror([.30, -.10, 0.], side))[:2], rest[2] + LIFT]
        hand.reach("raise", lifted, 50, refine=1)
        for _ in range(2):          # the held object must clear the table edge before the step in
            if hand.ik.grasp()[0][2] >= rest[2] + .5 * LIFT:
                break
            hand.correct(lifted)
            hand.ramp("raise", hand.pose(lifted), 20)
    finally:
        ctx.on_tick = None
    if not ctx.env.tactile(side)["opposed_contact"]:
        # The hand no longer holds anything (normal-force contact on thumb and fingers is gone): stop
        # instead of setting down nothing, and open the hand.
        ctx.set_phase("object lost")
        hand.fingers("reopen", OPEN, .35)
        _keep(ctx, side, None)
        return {"success": False, "event": "OBJECT_LOST", "moved_m": moved}
    ctx.set_phase("step in")
    if stance:
        arrive(ctx, goal, face)
    yaw = ctx.env.pose()[3]
    upright = heading(yaw - hand.grasp_yaw) @ hand.grasp_rot
    hand.ramp("extend", hand.pose(rest + [0., 0., .06], yaw, upright), 30)
    if tilt is not None:
        for _ in range(2):
            ctx.hold(.2)
            axis = tilt(hand.ik.grasp()[0])
            if axis is None:
                break
            angle = float(np.degrees(np.arccos(np.clip(axis[2], -1., 1.))))
            if DEBUG:
                print(f"   held axis {np.round(axis, 3)} tilt {angle:.1f} deg")
            if angle < 3. or angle > 30.:
                break
            upright = _align(axis) @ hand.ik.grasp()[1]   # the wanted measured wrist rotation
            hand.ramp("level", hand.pose(rest + [0., 0., .06], yaw, upright), 20)
    if DEBUG:
        print(f"   extended: env {np.round(ctx.env.pose(), 3)} yaw used {yaw:.3f} face {face:.3f}")
    seat = rest + [0., 0., PRESS]
    # The tracking correction while the object is still in the air: release() returns to it.
    hand.free_offset = hand.offset.copy()
    hand.reach("lower", seat, 40, yaw=yaw, refine=2, rot=upright)
    hand.place_rot = upright
    ctx.hold(.25)
    if release_check is not None and not release_check(hand.ik.grasp()[0], rest):
        ctx.set_phase("hold release")
        return {"success": False, "event": "RELEASE_UNVERIFIED", "moved_m": moved}
    hand.release(seat)
    ctx.hold(.2)
    # Proprioception: wait (at most 0.8 s) until the four fingers have opened; a wrapped ring and pinky
    # still curled around the object tip it over as the hand backs away.
    for _ in range(40):
        if hand.episode.hand_joints()[0][hand.f4].max() < OPENED_RAD:
            break
        ctx.tick()
    point = hand.ik.grasp()[0]
    # The opposed thumb still touches the object's near face: slide the hand out along the palm normal
    # first (along the thumb), then back and up.
    # The opposed thumb rests on the object's back face (toward the wrist): back the hand off that face
    # first, so the thumb does not drag the freed object sideways, then slide out along the palm normal
    # and lift.
    # The wrist keeps the levelled rotation of the place for the first two moves (turning it back to the
    # heading frame while the fingers are still beside the object sweeps them into it).
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ mirror([-.03, -.006, .003], side), yaw, upright, True), 20)
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ mirror([-.04, -.11, .008], side), yaw, upright, True), 30)
    # Rise clear of the object's top before the wrist turns back to the heading frame: turning at object
    # height swept the fingers into freshly placed objects in the Wave 2 smoke runs (high shelf, moving pad).
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ mirror([-.05, -.12, .10], side), yaw, upright, True), 25)
    hand.ramp("withdraw", hand.pose(point + heading(yaw) @ mirror([-.08, -.14, .12], side), yaw), 25)
    hand.ramp("retract", hand.pose(ready(ctx, target[2], side)), 35, REST)
    if holding(ctx, other(side)) is not None:
        # The other hand still holds its object and places next from this stance: park this arm only.
        q = ctx.player.s.over[1].copy()
        q[hand.mine] = hand.idle[hand.mine]
        hand.ramp("park arm", q, 30)
        _keep(ctx, side, None)
        released = not any(z["active"] for z in ctx.env.tactile(side)["zones"].values())
        return {"success": released, "moved_m": moved}
    ctx.set_phase("step back")
    gait = motion.short_gait(ctx, "back")
    ctx.player.switch(gait, gait.loop_point()[1], 15)
    for _ in range(70):
        if np.linalg.norm(target[:2] - ctx.pose()[:2]) > .62:
            break
        ctx.tick(player.Command())
    skills.to_idle(ctx, .45, blend=14)
    _keep(ctx, side, None)
    if holding(ctx, other(side)) is None:
        ctx.player.overlay(hand.arms, None, seconds=.9)
    else:
        q = ctx.player.s.over[1].copy()
        q[hand.mine] = hand.idle[hand.mine]
        hand.ramp("park arm", q, 30)
    ctx.set_phase("release arm")
    ctx.hold(1.2)
    released = not any(z["active"] for z in ctx.env.tactile(side)["zones"].values())
    return {"success": released, "moved_m": moved}


def _align(a, b=(0., 0., 1.)):
    """The smallest rotation taking unit vector a onto b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v, c = np.cross(a, b), float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1 - c) / s ** 2


def hand_height(hand):
    """Grasp seat above the object's base: the seat the pick commanded (object half height), as remembered."""
    return getattr(hand, "seat_height", .06)
