"""HALO's frozen motion stack on the Newton episode: stock clips, the reference player and the skill programs.

The campaign modules are read in place from the operator's IsaacLab-Imitation
checkout (`assets.CAMPAIGN`) and imported once, with the import path scoped
to the load. `Context` replaces the campaign's MuJoCo-specific tick: it
re-anchors the reference on the measured pelvis, steps the Newton episode,
applies HALO's fall rule, and hands control back to the world's owner after
every tick when a program runs as a greenlet.
"""
from contextlib import contextmanager
from copy import copy
from functools import lru_cache
import sys

import numpy as np

from . import assets


class Preempted(Exception):
    """Raised inside a running program when `/g1/stop` asks for a standing hold."""


@contextmanager
def imports(base):
    path, disabled = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(base / assets.CAMPAIGN), str(base / "source/imitation_experiments")]
        yield
    finally:
        sys.path[:] = path
        sys.dont_write_bytecode = disabled


@lru_cache(maxsize=1)
def load():
    """(library, campaign modules): the stock clips HALO's skills use, keyed as in `skills.CLIPS`."""
    base = assets.root()
    with imports(base):
        import player
        import seat_staging
        import skills
        from stock import Stock

        stock = Stock()
        library = {key: player.Clip(stock.clip(name), name) for key, name in skills.CLIPS.items()}
    return library, player, skills, seat_staging


def context(episode, start_xy, start_yaw):
    """A skill context on a freshly reset episode, the robot standing at the idle clip's first frame."""
    library, player, skills, _ = load()

    class Context(skills.Ctx):
        controlled = False
        on_tick = None

        def tick(self, cmd=None):
            if self.controlled:
                from greenlet import getcurrent
                getcurrent().parent.switch()
            if self.preempt:
                raise Preempted(self.phase)
            cmd = cmd or player.Command()
            env = self.env
            pose = env.pose()
            self.player.anchor(pose[:2])
            lead = float(player.wrap(self.player.s.psi - pose[3]))
            if abs(lead) > skills.HEADING_LEAD:
                self.player.s.psi -= float(np.sign(lead) * min(abs(lead) - skills.HEADING_LEAD, np.radians(1.)))
            env.delta = None
            window = self.player.window(cmd)
            env.step(window)
            self.player.step(cmd)
            self.t += 1
            p = env.pose()
            tilt = env.tilt_deg()
            self.log["pose"].append(p)
            self.log["tilt"].append(tilt)
            self.low = self.low + 1 if (p[2] < .30 or tilt > 60) else 0
            if self.low >= 50:
                raise skills.Fall(self.phase)
            if self.on_tick is not None:
                self.on_tick()

    reference = player.Player._frame(player.Player(np.asarray(start_xy, float), float(start_yaw), library["idle"]).s)
    episode.reset(reference)
    ctx = Context(episode, library.copy(), "kin")
    ctx.preempt = False
    ctx.dex = ctx.dex_left = ctx.dex_pair = ctx.guard = None
    return ctx


def stand_hold(ctx, seconds=None, blend=10):
    """Blend the legs into the standing clip from wherever the gait is; arm overlay and fingers stay put."""
    _, _, skills, _ = load()
    ctx.set_phase("stand hold")
    ctx.player.switch(ctx.lib["idle"], 0, blend)
    ticks = int((seconds or 1e9) / .02)
    for _ in range(ticks):
        if ctx.player.done:
            ctx.player.switch(ctx.lib["idle"], 0, 10)
        ctx.tick()


def short_gait(ctx, family):
    return load()[3]._short_gait(ctx, family)


# Adapter capabilities for the local base planner. Nominal speeds are cost
# estimates, not measured velocities for a particular payload.
BASE_LIMITS = dict(radius_m=.40, forward_m_s=.40, lateral_m_s=.16, backward_m_s=.22, yaw_rad_s=.48,
                   forward_steer_rad=.20, max_step_m=.55, max_turn_rad=.80, settle_s=.4)


def turn_to(ctx, yaw, tol=.04, max_s=8.):
    """Use both planted-foot turns from BONES-SEED. Steer residual heading error."""
    _, player, skills, _ = load()
    if not getattr(ctx, "turn_clips", False):
        return skills.turn_to(ctx, yaw, tol=tol, max_s=max_s)
    budget = int(max_s / .02)
    while budget:
        start = ctx.pose()[2]
        error = float(player.wrap(yaw - start))
        if abs(error) < tol:
            return
        if abs(error) < .10:
            # Below a useful step angle, trim only the remaining few degrees.
            skills.turn_to(ctx, yaw, tol=tol, max_s=min(.6, budget * .02))
            return
        name = "idle_turn_270_001_A067" + ("_M" if error > 0 else "")
        if name not in ctx.lib:
            with imports(assets.root()):
                from stock import Stock
                # Keep the weight shift and both steps, trim the idle tails.
                ctx.lib[name] = player.Clip(Stock().clip(name)[76:204], name)
        source = ctx.lib[name]
        nominal = float(source.psi[-1] - source.psi[0])
        if nominal * error <= 0:
            raise ValueError("turn clip has the wrong handedness")
        fraction = min(1., error / nominal)
        # Scale the recorded yaw excursion, retaining its timing relative to
        # foot lift. The shared bank and the grasp overlay remain unchanged.
        turn = copy(source)
        turn.dpsi = source.dpsi * fraction
        turn.dp = source.dp * fraction
        turn.joints = source.joints[0] + (source.joints - source.joints[0]) * max(.5, fraction)
        ctx.player.switch(turn, 0, blend=12)
        for i in range(min(turn.n - 1, budget)):
            desired = start + fraction * (source.psi[i] - source.psi[0])
            correction = player.wrap(desired - ctx.pose()[2])
            ctx.tick(player.Command(omega=float(np.clip(2. * correction, -.35, .35))))
            budget -= 1
        if fraction < 1. or abs(error) - abs(player.wrap(yaw - ctx.pose()[2])) < .10:
            return


def cautious_walk(ctx, clip):
    """Shorten the loaded forward stride while preserving cycle time and lateral balance."""
    key = "approach_short_forward"
    if key not in ctx.lib:
        _, player, _, _ = load()
        xy = np.zeros((clip.n, 2))
        xy[1:] = np.cumsum(clip.dp[:-1], axis=0)
        xy[:, 0] *= .34
        idle = ctx.lib["idle"]
        # The source is already heading-neutral. Keep some swing for toe clearance.
        joints = idle.joints[0] + .55 * (clip.joints - idle.joints[0])
        z = idle.z[0] + .55 * (clip.z - idle.z[0])
        ctx.lib[key] = player.Clip(np.column_stack((xy, z, clip.tilt, joints)), key)
    return ctx.lib[key]


def sidestep(ctx, direction):
    """Cache a mirrored step-together clip per direction for continuous prefixes."""
    from .sidestep import frames

    key = "sidestep_" + direction
    if key not in ctx.lib:
        _, player, _, _ = load()
        data, period = frames(ctx.lib["idle"].joints[0], direction)
        clip = player.Clip(data, key)
        clip.loop_point = lambda: (period, 0)
        ctx.lib[key] = clip
    return ctx.lib[key]


def base_prefix(ctx, command):
    """Track one reserved turn or translation. Never substitute a turn for a lateral command."""
    _, player, skills, _ = load()
    gait, yaw = command["gait"], command["yaw_rad"]
    start = ctx.pose()
    target = np.asarray(command["end_xy_m"], float)
    if (not np.isfinite([*target, yaw]).all() or
            abs(player.wrap(yaw - start[2])) > BASE_LIMITS["max_turn_rad"] + 1e-6 or
            np.linalg.norm(target - start[:2]) > BASE_LIMITS["max_step_m"] + 1e-6):
        raise ValueError("base command exceeds local limits")
    ctx.set_phase("base " + gait)
    if gait == "turn":
        turn_to(ctx, yaw, tol=.04, max_s=3.)
        return
    lateral = gait in ("left", "right")
    clip = sidestep(ctx, gait) if lateral else short_gait(ctx, "back" if gait == "backward" else "walk")
    cautious = gait == "forward" and getattr(ctx, "approach_caution", False)
    if cautious:
        clip = cautious_walk(ctx, clip)
    end, loop = clip.loop_point()
    direction = yaw + {"forward": 0., "backward": np.pi, "left": np.pi / 2, "right": -np.pi / 2}[gait]
    axis = np.array([np.cos(direction), np.sin(direction)])
    offset = target - start[:2]
    if axis @ offset <= 0 or abs(axis[0] * offset[1] - axis[1] * offset[0]) > .01:
        raise ValueError("gait disagrees with translation")
    # A new reservation is not a new footstep. Retain the current frame
    # when extending the same gait, even when its steering target changes.
    if ctx.player.s.clip is not clip:
        ctx.player.switch(clip, loop, blend=16)
    keep = ctx.player.s.keep
    try:
        # Preserve weight transfer while removing the clip's forward translation.
        if lateral:
            ctx.player.s.keep = np.array([0., 1.])
        for _ in range(260 if lateral else 200):
            pose = ctx.pose()
            error = player.wrap(yaw - pose[2])
            moved = pose[:2] - start[:2]
            if (axis @ (target - pose[:2]) <= .035 or abs(error) > .30 or
                    abs(axis[0] * moved[1] - axis[1] * moved[0]) > .12):
                break
            if gait == "forward" and not cautious and getattr(ctx, "approach_caution", False):
                # Blend at the same gait phase rather than restarting a step.
                clip = cautious_walk(ctx, clip)
                end, loop = clip.loop_point()
                ctx.player.switch(clip, ctx.player.index, 10)
                cautious = True
            if ctx.player.index >= end:
                ctx.player.switch(clip, loop, 12)
            steering = player.Command(omega=float(np.clip(2. * error, -.45, .45)))
            ctx.tick(steering)
    finally:
        ctx.player.s.keep = keep
