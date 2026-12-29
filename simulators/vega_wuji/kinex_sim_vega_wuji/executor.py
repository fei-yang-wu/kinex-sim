"""VegaWujiDesktopExecutor: closed-loop desk manipulation from onboard RGB-D, joint encoders and tactile.

The executor runs inside the backend's program greenlet: ``tick(q54)`` hands one
50 Hz joint-target command to the simulator and returns after the step. Its
inputs are the robot's own signals only (``Sense``): joint positions, the
[2, 16] per-link normal force, the head camera's depth and its pose from
forward kinematics. No simulator object pose, contact identity or shear enters.

Primitives

  reach_pose        palm pose targets per arm (Newton LM IK), a smooth joint-space
                    path checked against the arm safety field (a lifted detour
                    when the straight path comes within ``SAFE_M`` of the trunk),
                    closed on the encoders until the arm settles.
  pre_grasp         a hand shape blended in over a set time.
  tactile_close     closes a hand's flexion joints beyond a shape until the
                    tactile channels report an opposed grasp (thumb and a finger,
                    or the palm), or a travel limit.
  press_until_click moves a palm along a direction until the fingertip channels
                    report the click force for a dwell, or a travel limit; then
                    backs off.
  bimanual_coord    tracks a retargeted demonstration on one or both arms in
                    lockstep, with a tactile grip regulator on each active hand,
                    and gates the contact phase on both hands' tactile contact.

Task programs use a demonstration of the task (the clip's recorded joint
targets), not as an open-loop replay: the head camera locates the object, the
demonstration whose layout is nearest is chosen, its palm path is shifted by
the remaining offset and re-solved by IK (``ik.ArmIK``), the arms approach
from a home pose along checked paths, and the hands close and press on tactile
feedback.
"""
import glob
import math
from functools import lru_cache

import numpy as np

from . import assets, layout, perception, render

SAFE_M = 0.0            # arm-to-trunk clearance the field must show (its cluster radius is already subtracted)
FLEX = {"thumb": ("thumb_cmc_flex", "thumb_mcp", "thumb_ip"),
        **{f: tuple(f"{f}{'_finger' if f != 'pinky' else ''}_{j}" for j in ("mcp_flex", "pip", "dip"))
           for f in ("index", "middle", "ring", "pinky")}}
CHANNELS = {f: (1 + 3 * i, 2 + 3 * i, 3 + 3 * i) for i, f in enumerate(layout.FINGERS)}   # per hand row
DISTAL = [CHANNELS[f][2] for f in layout.FINGERS]
SIDE_ROW = {"left": 0, "right": 1}


class Aborted(Exception):
    pass


def flex_indices(side):
    """Bank indices of a hand's flexion joints, per finger."""
    p = "l_" if side == "left" else "r_"
    return {f: [layout.NAMES.index(p + j) for j in joints] for f, joints in FLEX.items()}


@lru_cache(maxsize=1)
def home():
    """The home posture: each arm in the reference bank's idle pose (palm raised beside the torso), hands
    in their idle shape."""
    q = np.zeros(54)
    left = assets.clip_reference("0b3d18_f002340_press_button")["targets"][0]     # left arm idle
    right = assets.clip_reference("1e9952_f000788_press_button")["targets"][0]    # right arm idle
    q[list(layout.ARM_IDX["left"]) + list(layout.HAND_IDX["left"])] = left[list(layout.ARM_IDX["left"]) +
                                                                            list(layout.HAND_IDX["left"])]
    q[list(layout.ARM_IDX["right"]) + list(layout.HAND_IDX["right"])] = right[list(layout.ARM_IDX["right"]) +
                                                                              list(layout.HAND_IDX["right"])]
    return q


def smooth(s):
    s = np.clip(s, 0., 1.)
    return s * s * (3 - 2 * s)


class Demonstration:
    """A clip's demonstration: the recorded joint targets of the layout draw nearest an offset, with that
    draw's object offsets and contact force profile."""

    def __init__(self, clip, offset):
        z = np.load(assets.spectral38() / f"{clip}.npz")
        self.split = bool(z["split"])
        orig = assets.clip_reference(clip)
        draws = sorted(int(p.split(".")[-3]) for p in glob.glob(str(assets.spectral38() / f"{clip}.*.bc.npz")))
        ds, dg = z["ds"][:, :2], z["dg"][:, :2]
        off = np.asarray(offset, float)[:2]
        if draws:
            cost = [np.linalg.norm(off - ds[k]) + (np.linalg.norm(dg[k]) if self.split else 0.) for k in draws]
            k = draws[int(np.argmin(cost))]
            bc = np.load(assets.spectral38() / f"{clip}.{k}.bc.npz")
            self.q, self.force, self.draw = bc["target"].astype(float), bc["force"].astype(float), k
            self.ds, self.dg = np.r_[ds[k], 0.], np.r_[dg[k], 0.]
        else:
            self.q, self.force, self.draw = orig["targets"], np.zeros(len(orig["targets"])), None
            self.ds = self.dg = np.zeros(3)
        on = np.flatnonzero(self.force > 0.5)
        self.on, self.off = (int(on[0]), int(on[-1])) if len(on) else (0, len(self.q) - 1)
        self.T = len(self.q)

    def shift(self, t, offset):
        """Palm path shift (m) at frame t: the offset left after the chosen draw, moving to the goal's
        (fixed in the scene for split clips) between the first and the last contact."""
        start = np.asarray(offset, float) - self.ds
        if not self.split:
            return start
        goal = -self.dg
        s = smooth((t - self.on) / max(1, self.off - self.on))
        return (1 - s) * start + s * goal


class Sense:
    """The executor's window on the robot (hardware signals only)."""

    def __init__(self, sim):
        self.sim = sim

    def joints(self):
        return self.sim.episode.joints()

    def tactile(self):
        return self.sim.episode.tactile()

    def head_depth(self):
        """Depth image of the head camera and its optical frame (forward kinematics)."""
        return self.sim.depth_frame("camera_head"), self.sim.optical("camera_head")

    def robot_points(self):
        return self.sim.robot_points()


class VegaWujiDesktopExecutor:
    def __init__(self, sim, sense):
        self.sim, self.sense = sim, sense
        self.ik, self.field = sim.ik, sim.field
        self.command = np.asarray(sim.episode.targets, float).copy()
        self.log = []
        self.min_clearance = np.inf

    # ------------------------------------------------------------- plumbing
    def tick(self, q54):
        self.command = np.asarray(q54, float).copy()
        self.sim.command(self.command)

    def phase(self, name):
        self.sim.phase = name
        self.log.append((self.sim.steps, name))

    def hold(self, seconds):
        for _ in range(int(round(seconds * 50))):
            self.tick(self.command)

    def _check(self, q54, sides):
        c = self.field.clearance(q54, sides)
        self.min_clearance = min(self.min_clearance, *c.values())
        return min(c.values())

    def _path_safe(self, q0, q1, sides, n=12):
        """No pose along the joint-space path is closer to the trunk than SAFE_M, or than the closer of its
        two end poses (the field's sphere clusters are conservative: some demonstrated poses read below 0;
        such a goal is accepted, but the path to it must not go deeper)."""
        floor = min(SAFE_M, self._check(q0, sides), self._check(q1, sides)) - 0.005
        return min(self._check(q0 + (q1 - q0) * s, sides) for s in np.linspace(0, 1, n)) >= floor

    # ------------------------------------------------------------- primitives
    def reach_pose(self, goals, seconds=1.5, hands=None, settle=0.6, tol=0.03):
        """Move the arms to palm poses ``goals`` {side: (xyz, xyzw)} (or joint rows {side: q54}).
        Returns {"ok", "position_error_m"}."""
        q0 = self.command.copy()
        q1 = q0.copy()
        errors = {}
        for side, goal in goals.items():
            arm = list(layout.ARM_IDX[side])
            if isinstance(goal, np.ndarray) and goal.shape == (54,):
                q1[arm] = goal[arm]
                errors[side] = 0.
            else:
                sol, ep, _ = self.ik.solve(side, np.asarray(goal[0], float), np.asarray(goal[1], float), q1)
                q1[arm] = sol[arm]
                errors[side] = ep
        if hands is not None:
            for side, shape in hands.items():
                q1[list(layout.HAND_IDX[side])] = shape
        sides = tuple(goals)
        waypoints = [q1]
        if not self._path_safe(q0, q1, sides):
            # Detour: lift both palms 12 cm at the midpoint.
            mid = (q0 + q1) / 2
            for side in sides:
                p, quat = self.ik.palm(mid, side)
                mid, _, _ = self.ik.solve(side, p + [0, 0, .12], quat, mid)
            if self._path_safe(q0, mid, sides) and self._path_safe(mid, q1, sides):
                waypoints = [mid, q1]
            else:
                self.log.append((self.sim.steps, "reach_pose: no safe path"))
                return {"ok": False, "position_error_m": errors, "reason": "unsafe"}
        start = q0
        for wp in waypoints:
            n = max(2, int(round(seconds * 50 / len(waypoints))))
            for k in range(1, n + 1):
                self.tick(start + (wp - start) * smooth(k / n))
            start = wp
        arm = [i for s in sides for i in layout.ARM_IDX[s]]
        for _ in range(int(settle * 50)):
            q, _ = self.sense.joints()
            if np.max(np.abs(q[arm] - q1[arm])) < tol:
                break
            self.tick(q1)
        q, _ = self.sense.joints()
        return {"ok": bool(np.max(np.abs(q[arm] - q1[arm])) < 3 * tol), "position_error_m": errors}

    def pre_grasp(self, shapes, seconds=0.5):
        """Blend hand shapes {side: 20 joint angles} in."""
        q0 = self.command.copy()
        q1 = q0.copy()
        for side, shape in shapes.items():
            q1[list(layout.HAND_IDX[side])] = shape
        n = max(1, int(seconds * 50))
        for k in range(1, n + 1):
            self.tick(q0 + (q1 - q0) * smooth(k / n))

    def contact(self, side, threshold=0.4):
        """Opposed grasp contact of one hand from its 16 channels: thumb and a finger, or palm and a finger."""
        row = self.sense.tactile()[SIDE_ROW[side]]
        finger = {f: float(row[list(CHANNELS[f])].sum()) for f in layout.FINGERS}
        fingers = sum(finger[f] > threshold for f in layout.FINGERS[1:])
        thumb = finger["thumb"] > threshold
        palm = row[0] > threshold
        return (thumb and fingers >= 1) or (palm and fingers >= 2), finger, float(row.sum())

    def tactile_close(self, sides, rate=0.012, max_extra=0.45, threshold=0.4, timeout=1.5):
        """Close the flexion joints of each hand until it reports an opposed grasp; returns the added
        flexion per side (the grip bias the tracker keeps)."""
        extra = {s: 0. for s in sides}
        done = {s: False for s in sides}
        idx = {s: [i for f in layout.FINGERS for i in flex_indices(s)[f]] for s in sides}
        base = self.command.copy()
        for _ in range(int(timeout * 50)):
            for s in sides:
                if not done[s]:
                    done[s] = self.contact(s, threshold)[0]
                    if not done[s]:
                        extra[s] = min(max_extra, extra[s] + rate)
            if all(done.values()) or all(extra[s] >= max_extra for s in sides if not done[s]):
                break
            q = base.copy()
            for s in sides:
                q[idx[s]] = base[idx[s]] + extra[s]
            self.tick(q)
        for _ in range(5):          # squeeze a little past first contact
            for s in sides:
                if done[s]:
                    extra[s] = min(max_extra, extra[s] + rate)
            q = base.copy()
            for s in sides:
                q[idx[s]] = base[idx[s]] + extra[s]
            self.tick(q)
        return extra, done

    def press_until_click(self, side, direction, click_N=2.5, dwell=4, step=0.0015, max_travel=0.04,
                          back_off=0.03):
        """Press with the palm moving along ``direction`` until the fingertips report ``click_N`` for
        ``dwell`` ticks (the click), or ``max_travel``; then back off."""
        direction = np.asarray(direction, float)
        direction /= np.linalg.norm(direction)
        q = self.command.copy()
        p0, quat = self.ik.palm(q, side)
        row = SIDE_ROW[side]
        held, travel, peak = 0, 0., 0.
        while travel < max_travel:
            force = float(self.sense.tactile()[row][DISTAL].sum() + self.sense.tactile()[row][[2, 5, 8]].sum())
            peak = max(peak, force)
            held = held + 1 if force >= click_N else 0
            if held >= dwell:
                break
            travel += step
            q, _, _ = self.ik.solve(side, p0 + direction * travel, quat, q, iterations=15)
            self.tick(q)
        clicked = held >= dwell
        self.hold(0.2)
        n = 15
        for k in range(1, n + 1):
            q, _, _ = self.ik.solve(side, p0 + direction * (travel - (travel + back_off) * k / n), quat, q,
                                    iterations=15)
            self.tick(q)
        return {"clicked": clicked, "travel_m": travel, "peak_N": peak}

    def bimanual_coord(self, plan, demo, sides, gate=True, events=None):
        """Track ``plan`` (T, 54) on ``sides`` in lockstep, one row per tick. During the demonstration's
        contact window a regulator adds flexion to each active hand while its measured normal force is
        below the demonstration's (and eases it above 3x); at the first contact frame both hands must report
        contact (tactile_close) before the arms move on. ``events`` {frame: callable} run at their frame."""
        idx = {s: [i for f in layout.FINGERS for i in flex_indices(s)[f]] for s in sides}
        bias = {s: 0. for s in sides}
        events = dict(events or {})
        contact_ok = None
        for t in range(demo.T):
            if t in events:
                events.pop(t)(t)
            if gate and t == demo.on and sides:
                self.phase("tactile_close")
                for s in sides:
                    self.command[idx[s]] = plan[t][idx[s]]
                extra, done = self.tactile_close(sides)
                bias.update(extra)
                contact_ok = all(done.values())
                self.phase("bimanual_coord")
            q = plan[t].copy()
            inside = demo.on <= t <= demo.off
            want = max(0.8, 0.6 * demo.force[t]) if inside else 0.
            for s in sides:
                total = self.contact(s)[2]
                if inside and t > demo.on:
                    if total < want:
                        bias[s] = min(0.45, bias[s] + 0.004)
                    elif total > 3 * want + 4:
                        bias[s] = max(-0.1, bias[s] - 0.004)
                elif t > demo.off:
                    bias[s] = max(0., bias[s] - 0.02)
                q[idx[s]] = plan[t][idx[s]] + bias[s]
            self.tick(q)
        return {"contact": contact_ok, "bias": bias}

    # ------------------------------------------------------------- perception
    def locate(self, calibration_xy):
        depth, T = self.sense.head_depth()
        if getattr(self.sim, "approach_guard", None) is not None:
            # Estimate the static support in the desk map from this episode's original head depth.
            # No extra render passes, object poses or task judge input.
            d = np.where(np.isfinite(depth) & (depth > .05) & (depth < 3.), depth, 0.)
            points = perception.render.backproject(d, "camera_head", T)[d > 0]
            (x0, x1), (y0, y1) = perception.render.TABLE_XY
            x, y, z = points.T
            table = z[(x0 < x) & (x < x1) & (y0 < y) & (y < y1) & (np.abs(z - layout.TABLE_TOP_Z) < .015)]
            self.support_z = float(np.median(table)) if len(table) >= 100 else None
        found = perception.clusters(depth, "camera_head", T, self.sense.robot_points())
        shift, cluster = perception.locate(found, calibration_xy)
        return shift, cluster, found

    # ------------------------------------------------------------- task program
    def run(self, world, calibration):
        """The task program: look, plan, approach, manipulate, release, return home."""
        clip = world["clip"]
        self.phase("look")
        shift, cluster, found = self.locate(calibration["xy"])
        located = shift is not None
        offset = shift if located else np.zeros(3)
        self.log.append((self.sim.steps, f"located={located} offset={np.round(offset, 3).tolist()} "
                                           f"clusters={len(found)}"))
        self.phase("plan")
        demo = Demonstration(clip, offset)
        sides = [s for s in layout.SIDES if self._moves(demo, s)]
        plan = self.retarget(demo, sides, offset)
        start = plan[0]
        # Approach: hands pre-shaped half open, palms 8 cm above the first demonstrated pose, then down.
        self.phase("pre_grasp")
        shapes = {s: 0.5 * start[list(layout.HAND_IDX[s])] for s in sides}
        self.pre_grasp(shapes, 0.4)
        self.phase("reach_pose")
        above = {}
        for s in sides:
            p, quat = self.ik.palm(start, s)
            above[s] = (p + [0., 0., 0.08], quat)
        r1 = self.reach_pose(above, seconds=2.0)
        guard = getattr(self.sim, "approach_guard", None)
        if guard is not None:
            if self.support_z is None or not sides:
                return {"success": False, "reason": "missing support or approach"}
            # Check the chord for the lowest active palm. Native joint interpolation, detours
            # and the self-collision field still belong to reach_pose.
            primary = min(sides, key=lambda s: self.ik.palm(start, s)[0][2])
            commanded = self.ik.palm(self.command, primary)[0]
            goal = self.ik.palm(start, primary)[0]
            measured = self.ik.palm(self.sense.joints()[0], primary)[0]
            if not guard.reserve(commanded, goal, measured, self.support_z):
                return {"success": False, "reason": "approach rejected", "side": primary}
        r2 = self.reach_pose({s: start for s in sides}, seconds=1.0,
                             hands={s: start[list(layout.HAND_IDX[s])] for s in sides})
        if guard is not None and not guard.observe(self.ik.palm(self.sense.joints()[0], primary)[0]):
            return {"success": False, "reason": "palm alignment failed", "side": primary}
        events = {}
        result = {"located": located, "offset_m": offset.tolist(), "draw": demo.draw, "sides": sides,
                  "reach_ok": bool(r1["ok"] and r2["ok"])}
        if world["kind"] == "press":
            side = sides[0] if sides else "right"
            peak = int(np.argmax(demo.force)) if demo.force.max() > 0 else demo.T // 2

            def press(t, side=side):
                self.phase("press_until_click")
                p_now, _ = self.ik.palm(self.command, side)
                p_peak, _ = self.ik.palm(plan[min(demo.T - 1, t + 10)], side)
                direction = p_peak - p_now
                if np.linalg.norm(direction) < 0.005 or direction[2] > -0.002:
                    direction = np.array([0., 0., -1.])
                result["press"] = self.press_until_click(side, direction)
                self.phase("bimanual_coord")
            events[max(0, peak - 5)] = press
        self.phase("bimanual_coord")
        gate = world["kind"] in ("shake", "cap", "place", "rearrange")
        tracked = self.bimanual_coord(plan, demo, sides, gate=gate, events=events)
        result["grasp_contact"] = tracked["contact"]
        self.phase("release")
        end = self.command.copy()
        opened = {s: home()[list(layout.HAND_IDX[s])] for s in sides}
        self.pre_grasp(opened, 0.6)
        lift = {}
        for s in sides:
            p, quat = self.ik.palm(self.command, s)
            lift[s] = (p + [0., 0., 0.07], quat)
        self.reach_pose(lift, seconds=0.8)
        self.phase("home")
        self.reach_pose({s: home() for s in layout.SIDES}, seconds=2.0,
                        hands={s: home()[list(layout.HAND_IDX[s])] for s in layout.SIDES})
        self.phase("settle")
        self.hold(1.0)
        result["min_clearance_m"] = float(self.min_clearance)
        result["success"] = bool(result["reach_ok"] and (result.get("press", {}).get("clicked", True)) and
                                 (tracked["contact"] is not False))
        del end
        return result

    @staticmethod
    def _moves(demo, side):
        palm = demo.q[:, list(layout.ARM_IDX[side])]
        return float(np.abs(np.diff(palm, axis=0)).sum()) > 0.3

    def retarget(self, demo, sides, offset, stride=2):
        """The demonstration's rows with each active arm re-solved for the shifted palm path (Newton IK,
        warm-started frame to frame); idle arms and hands stay home."""
        h = home()
        plan = demo.q.copy()
        for s in layout.SIDES:
            if s not in sides:
                plan[:, list(layout.ARM_IDX[s]) + list(layout.HAND_IDX[s])] = h[list(layout.ARM_IDX[s]) +
                                                                                   list(layout.HAND_IDX[s])]
        for s in sides:
            arm = list(layout.ARM_IDX[s])
            keys = list(range(0, demo.T, stride)) + ([demo.T - 1] if (demo.T - 1) % stride else [])
            solved = {}
            for t in keys:
                # Seeded with the demonstrated row itself: the solve only absorbs the palm shift and keeps
                # the demonstrated elbow and wrist posture (a 7-DoF arm drifts in its null space otherwise).
                shift = demo.shift(t, offset)
                if np.linalg.norm(shift) < 1e-3:
                    solved[t] = demo.q[t][arm].copy()
                    continue
                p, quat = self.ik.palm(demo.q[t], s)
                q, _, _ = self.ik.solve(s, p + shift, quat, demo.q[t].copy(), iterations=12)
                solved[t] = q[arm].copy()
            for a, b in zip(keys[:-1], keys[1:]):
                for t in range(a, b + 1):
                    w = (t - a) / max(1, b - a)
                    plan[t, arm] = (1 - w) * solved[a] + w * solved[b]
            for t in range(0, demo.T, 10):
                self._check(plan[t], (s,))
        return plan
