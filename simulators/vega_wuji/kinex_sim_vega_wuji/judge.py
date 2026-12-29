"""SIMULATION-ONLY offline judge of the desk tasks (object poses, articulation positions, contact identities).

No program, executor or habit reads it: it scores an episode after the fact, as
the spectral38 evaluator scores object-trajectory tracking. Per task kind:

  press      the hand pressed the object with >= 2 N (robot-object normal force)
             and the object moved <= 3 cm
  shake      lifted >= 4 cm, carried >= 15 cm while lifted, and ends within 8 cm
             of the demonstration's final position (shifted by the layout offset)
  cap        lifted >= 1.5 cm and ends within 5 cm of the shifted final position
  drawer     the drawer closed >= 70 % of the demonstrated travel
  laptop     the lid closed >= 70 % of the demonstrated rotation
  place      lifted >= 3 cm, ends within 5 cm (xy) and 4 cm (z) of the demonstrated
             final position (the container stays: no shift), released
  rearrange  lifted >= 2 cm, ends within 5 cm (xy) of the demonstrated final
             position (fixed goal), released

Every kind also fails when the object leaves the table (falls below it).
"""
import numpy as np

from . import assets, layout


class Judge:
    def __init__(self, episode, world):
        self.ep, self.world = episode, world
        clip = world["clip"]
        scene = assets.scenes()["clips"][clip]
        self.kind = world["kind"]
        self.primary = scene["primary"]["body"]
        self.body = episode.slot_body[self.primary]
        self.art_slot = scene["articulation"]["slot"] if scene["articulation"] else None
        ref = assets.clip_reference(clip)
        offset = np.asarray(world["offset"], float)
        self.goal = ref["object"][-1, :3] + (0. if world["goal_static"] else offset)
        self.joint_goal = float(ref["joint"][-1])
        self.joint_init = float(scene["articulation"]["init"]) if scene["articulation"] else None
        self.start = episode.object_pose(self.primary)[0].copy()
        self.max_lift = 0.
        self.lifted_path = 0.
        self._last = self.start.copy()
        self.peak_robot_N = 0.
        self.fell = False
        self.ticks = 0
        self.robot = set(range(episode.robot_bodies))
        self.min_joint = self.joint_init

    def sample(self):
        p = self.ep.object_pose(self.primary)[0]
        lift = float(p[2] - self.start[2])
        self.max_lift = max(self.max_lift, lift)
        if lift > 0.02:
            self.lifted_path += float(np.linalg.norm(p - self._last))
        self._last = p.copy()
        if p[2] < layout.TABLE_TOP_Z - 0.10:
            self.fell = True
        if self.art_slot is not None:
            self.min_joint = min(self.min_joint, self.ep.articulation(self.art_slot))
        if self.ticks % 5 == 0 and self.kind in ("press", "place", "rearrange"):
            f = sum(force for a, b, force in self.ep.evaluation_contacts()
                    if (a in self.robot and b == self.body) or (b in self.robot and a == self.body))
            self.peak_robot_N = max(self.peak_robot_N, f)
        self.ticks += 1

    def released(self):
        return not any((a in self.robot and b == self.body) or (b in self.robot and a == self.body)
                       for a, b, f in self.ep.evaluation_contacts() if f > 0.05)

    def measures(self):
        p = self.ep.object_pose(self.primary)[0]
        err = p - self.goal
        out = {"sim_only": True, "kind": self.kind, "clip": self.world["clip"], "object_final": p.tolist(),
               "object_goal": self.goal.tolist(), "goal_error_xy_m": float(np.linalg.norm(err[:2])),
               "goal_error_z_m": float(abs(err[2])), "max_lift_m": self.max_lift,
               "lifted_path_m": self.lifted_path, "displacement_m": float(np.linalg.norm(p - self.start)),
               "fell": self.fell, "peak_robot_object_N": self.peak_robot_N}
        k = self.kind
        if k == "press":
            ok = self.peak_robot_N >= 2.0 and out["displacement_m"] <= 0.03
        elif k == "shake":
            ok = self.max_lift >= 0.04 and self.lifted_path >= 0.15 and float(np.linalg.norm(err)) <= 0.08
        elif k == "cap":
            ok = self.max_lift >= 0.015 and float(np.linalg.norm(err)) <= 0.05
        elif k in ("drawer", "laptop"):
            now = self.ep.articulation(self.art_slot)
            travel = self.joint_init - self.joint_goal
            closed = (self.joint_init - now) / travel if abs(travel) > 1e-6 else 0.
            out.update(joint_init=self.joint_init, joint_final=now, joint_goal=self.joint_goal, closed_fraction=closed)
            ok = closed >= 0.7
        elif k == "place":
            rel = self.released()
            out["released"] = rel
            ok = self.max_lift >= 0.03 and out["goal_error_xy_m"] <= 0.05 and out["goal_error_z_m"] <= 0.04 and rel
        elif k == "rearrange":
            rel = self.released()
            out["released"] = rel
            ok = self.max_lift >= 0.02 and out["goal_error_xy_m"] <= 0.05 and rel
        else:
            ok = False
        out["passed"] = bool(ok and not self.fell)
        return out
