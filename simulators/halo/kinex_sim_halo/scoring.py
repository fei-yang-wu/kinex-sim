"""Strict bedroom scoring, sampled after the tenth substep of every control tick."""
from collections import deque

import numpy as np


def hip_support(env):
    """Vertical cushion-top reaction on pelvis/hip links, including friction."""
    import mujoco

    seat = env.m.geom("chair_seat").id
    top = env.d.geom_xpos[seat, 2] + env.m.geom_size[seat, 2]
    force = 0.
    wrench = np.empty(6)
    for i, contact in enumerate(env.d.contact):
        a, b = contact.geom1, contact.geom2
        if a == seat and b in env.robot_geoms:
            robot, sign = b, 1
        elif b == seat and a in env.robot_geoms:
            robot, sign = a, -1
        else:
            continue
        body = env.m.body(env.m.geom_bodyid[robot]).name
        if body != "pelvis" and "_hip_" not in body:
            continue
        frame = contact.frame.reshape(3, 3)
        if sign * frame[0, 2] < np.cos(np.pi / 6) or abs(contact.pos[2] - top) > .02:
            continue
        mujoco.mj_contactForce(env.m, env.d, i, wrench)
        force += float(sign * (frame[:, 2] @ wrench[:3]))
    return force


class Evidence:
    def __init__(self):
        self.peaks = dict.fromkeys(("door", "wall", "table", "seat", "box", "chair"), 0.)
        self.support = deque(maxlen=50)
        self.seated = None
        self.fall = None
        self.contacts = {}

    def sample(self, ctx):
        self.contacts = {key: float(values[-1]) for key, values in ctx.contact.items()}
        for key, value in self.contacts.items():
            self.peaks[key] = max(self.peaks[key], value)
        self.support.append(hip_support(ctx.env) if self.contacts["seat"] else 0.)

    def finish_sit(self, ticks):
        # Last second of the actual sit, before the episode's final hold.
        self.seated = float(np.mean(self.support)) if ticks >= 50 and len(self.support) == 50 else None

    def measures(self, layout, completed):
        door = max(self.peaks["door"], self.peaks["wall"])
        table = self.peaks["table"]
        clear = ("door" not in layout or door < 1.) and ("table" not in layout or table < 1.)
        supported = "chair" not in layout or (self.seated is not None and self.seated >= 100.)
        return {"passed": bool(completed and self.fall is None and clear and supported),
                "falls": int(self.fall is not None), "fall_phase": self.fall,
                "door_or_wall_contact_max_N": door, "table_contact_max_N": table,
                "hip_top_mean_N": self.seated}
