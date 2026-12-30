"""Timed skills in one continuous LiveTake. No task, camera or evaluator dependencies."""
from collections import deque
import math

import numpy as np

from .planning import BLOCK, Steering, rotation, wrap

FIELDS = {"stand_hold": (), "walk_forward": (), "walk_backward": (), "sidestep": ("side",),
          "turn_in_place": ("yaw_rad",), "set_posture": ("level",), "follow_path": ("points",),
          "set_hands": ("upper", "fingers_rad")}


def sequence(goal, limits):
    """Reject malformed compositions before modifying any control state."""
    if not isinstance(goal, dict):
        raise ValueError("expected a skill or sequence")
    items = goal["sequence"] if set(goal) == {"sequence"} else [goal]
    if not isinstance(items, list) or not 1 <= len(items) <= 32:
        raise ValueError("expected 1 to 32 skills")
    for item in items:
        name = item.get("skill") if isinstance(item, dict) else None
        if not isinstance(name, str) or name not in FIELDS or set(item) - {"skill", "seconds", *FIELDS[name]}:
            raise ValueError(f"invalid skill or fields: {name}")
        seconds = item.get("seconds")
        if type(seconds) not in (float, int) or not .2 <= seconds <= 30 or abs(seconds * 5 - round(seconds * 5)) > 1e-6:
            raise ValueError("seconds must be a multiple of 0.2 in [0.2, 30]")
        if name == "turn_in_place" and (type(item.get("yaw_rad")) not in (float, int)
                                        or not abs(item["yaw_rad"]) <= min(math.pi, seconds * 1.45)):
            raise ValueError("yaw_rad exceeds 1.45 rad/s or pi radians")
        if name == "set_posture" and (type(item.get("level")) not in (float, int) or not 0 <= item["level"] <= 1):
            raise ValueError("level must be in [0, 1]")
        if name == "sidestep" and item.get("side") not in ("left", "right"):
            raise ValueError("expected left or right")
        if name == "follow_path":
            points = np.asarray(item.get("points"), float)
            if points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 256 or not np.isfinite(points).all():
                raise ValueError("expected 1 to 256 local [x,y] waypoints")
        if name == "set_hands":
            if not {"upper", "fingers_rad"}.intersection(item):
                raise ValueError("supply upper or fingers_rad")
            for key, bounds in (("upper", np.tile([-2., 2.], (8, 1))), ("fingers_rad", limits)):
                if key in item:
                    values = np.asarray(item[key], float)
                    if values.shape != (len(bounds),) or not ((bounds[:, 0] <= values) & (values <= bounds[:, 1])).all():
                        raise ValueError(f"{key} requires {len(bounds)} values within limits")
    return deque(items)


class Skills:
    def __init__(self, controller, fingers, limits):
        self.wbc, self.take, self.odom = controller, controller.take, controller.odom
        self.fingers, self.limits = fingers.copy(), limits
        self.upper = np.zeros(8)
        self.steering = None
        self.solves = self.stable = 0
        self.fallback = None
        self.idle()

    def idle(self):
        self.pending = deque()
        self.remaining = self.level = 0
        self.phase = "stand_hold"
        self.heading = math.radians(self.take.heading_deg)
        # Cancelling before plan expiry bypasses LiveTake's automatic slew to zero.
        # Release the locomotion edits while preserving the hand/upper-body hold.
        self.take.plan_amp = self.take.plan_heading = self.take.plan_posture = None
        self.take.amp_target[:8] = 0.
        self._gait(False)

    def start(self, goal):
        pending = sequence(goal, self.limits)
        self.pending, self.remaining = pending, 0
        self.solves, self.fallback = 0, None

    def _send(self, op, **args):
        # Reserve a queue command for a stop, including during short alternating gaits.
        if args.get("skill") != "idle":
            recent = sum(t > self.take.tick - 50 for t in self.take.calls)
            if recent >= self.take.spec.max_calls_per_s - 1:
                raise ValueError("too many skill transitions in one second")
        reply = self.take.command(op, args)
        if reply["status"] == "rejected":
            raise ValueError(reply["reason"])

    def _gait(self, walking):
        take = self.take
        target = "walk" if walking else "idle"
        if (take.queue[-1].skill.id if take.queue else take.current.skill.id) == target:
            return
        take.queue.clear()
        current = take.current.skill.id
        if current == target:
            return
        if walking and current == "idle":
            self._send("queue_skill", skill="walk_in")
        self._send("queue_skill", skill=target)

    def _begin(self):
        item = self.pending.popleft()
        self.phase = item["skill"]
        self.remaining = round(item["seconds"] * 50)
        self.heading = math.radians(self.take.heading_deg) + item.get("yaw_rad", 0.)
        self.level = item.get("level", 0.)
        self.stable = 0
        if self.phase == "set_hands":
            self.upper[:] = item.get("upper", self.upper)
            self.fingers[:] = item.get("fingers_rad", self.fingers)
        if self.phase == "follow_path":
            self.path = deque(np.asarray(item["points"], float) @ rotation(self.odom.yaw).T + self.odom.xyz[:2])
        if self.phase in ("walk_backward", "sidestep"):
            self.solves_at_start = self.solves
            unit = [-1., 0.] if self.phase == "walk_backward" else [0., 1. if item["side"] == "left" else -1.]
            self.destination = self.odom.xyz[:2] + rotation(self.odom.yaw) @ unit * .18 * item["seconds"]
            self.face = self.odom.yaw
        self._gait(self.phase in ("walk_forward", "follow_path"))

    def phase_result(self, step):
        result = dict(skill=self.phase, step=step, posture=self.take.posture,
                      odometry_m=self.odom.xyz.tolist(), yaw_rad=self.odom.yaw)
        if self.phase == "follow_path":
            self._advance_path()
            result["waypoints_remaining"] = len(self.path)
            if self.path:
                result["next_distance_m"] = float(np.linalg.norm(self.path[0] - self.odom.xyz[:2]))
        return result

    def _advance_path(self):
        while self.path and np.linalg.norm(self.path[0] - self.odom.xyz[:2]) < .12:
            self.path.popleft()

    def _steer(self, headings):
        odom = self.odom
        path = self.phase == "follow_path"
        if path:
            self._advance_path()
            if not self.path:
                self._gait(False)
                return np.zeros(8), headings
        target = self.path[0] if path else self.destination
        delta = rotation(-odom.yaw) @ (target - odom.xyz[:2])
        facing = math.atan2(delta[1], delta[0]) if path else wrap(self.face - odom.yaw)
        if len(odom.history) == 10 and self.fallback is None:
            try:
                if self.steering is None:
                    self.steering = Steering(self.wbc.bank)
                plan = self.steering.solve(odom.history, self.take, delta, facing, .75 if path else .18, path)
                self.solves += 1
                return plan
            except (ImportError, RuntimeError, OSError, FloatingPointError) as exc:
                self.fallback = str(exc)
        # Pure pursuit while filling history or after planner failure. No invented reverse/side clip.
        if path:
            start = math.radians(self.take.heading_deg)
            headings = start + np.arange(1, BLOCK + 1) * np.clip(facing / 25, -.029, .029)
        return np.zeros(8), headings

    def tick(self):
        if not self.remaining and self.pending:
            self._begin()
        if not self.remaining:
            return
        settled = (self.take.current.skill.id == "idle" and self.take.blend is None
                   and np.linalg.norm(self.odom.velocity[:2]) < .12 and self.odom.tilt < .18
                   and np.linalg.norm(self.wbc.sensors.gyro) < .5)
        self.stable = self.stable + 1 if settled else 0
        if self.remaining % BLOCK == 0:
            now = math.radians(self.take.heading_deg)
            ticks = np.arange(1, BLOCK + 1)
            headings = now + ticks * (self.heading - now) / self.remaining
            edits = np.zeros(8)
            if self.phase in ("walk_backward", "sidestep", "follow_path"):
                edits, headings = self._steer(headings)
            start = self.take.posture
            target = start if self.level > start and self.stable < 10 else self.level
            levels = start + np.clip(target - start, -.02 * ticks, .02 * ticks)
            amplitudes = np.tile(np.r_[edits, self.upper], (BLOCK, 1))
            self._send("set_plan", start_tick=self.take.tick, amplitudes=amplitudes,
                       heading_deg=np.degrees(headings), posture=levels)
        self.remaining -= 1
