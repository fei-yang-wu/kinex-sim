"""Visual navigation from the head camera's depth: an occupancy grid, A*, and guarded walking.

Every input is onboard: depth points of the head camera placed in the world
by the robot's forward kinematics and odometry (perception.obstacle_points),
and the pelvis pose from odometry. The grid starts unknown, and unknown cells
count as free (the robot plans optimistically and re-plans as it sees more).

  Grid.add(frame, pose)       mark seen obstacles (and clear seen floor)
  Grid.plan(start, goal)      A* on cells inflated by the robot's radius; returns pruned waypoints
  go(ctx, sense, grid, goal)  walk the plan waypoint by waypoint, looking and re-planning at each
  guarded_walk(...)           walk_to that checks the corridor ahead every few tenths of a second and
                              holds (stands still) while something stands in it
"""
import heapq

import numpy as np
from scipy import ndimage

from . import manipulation as M
from . import motion
from . import perception as P

CELL = .10
SIZE = 16.                 # grid side (m), centred where the grid is created
INFLATE = .36              # robot half width + margin
SEEN_HITS = 2              # depth hits that mark a cell occupied
LOOK_EVERY_S = .4          # obstacle checks while walking a guarded segment
STOP_AHEAD_M = 1.3         # hold if something stands in the corridor this close ahead
CLEAR_WAIT_S = 12.         # longest hold for a crossing obstacle


class Grid:
    def __init__(self, centre):
        self.origin = np.asarray(centre, float)[:2] - SIZE / 2
        n = int(SIZE / CELL)
        self.hits = np.zeros((n, n), np.int32)
        self.free = np.zeros((n, n), np.int32)

    def cell(self, xy):
        ij = np.floor((np.asarray(xy, float) - self.origin) / CELL).astype(int)
        return np.clip(ij, 0, self.hits.shape[0] - 1)

    def centre(self, ij):
        return self.origin + (np.asarray(ij, float) + .5) * CELL

    def add(self, frame, pelvis_xy, max_range=5.):
        pts = P.obstacle_points(frame, max_range=max_range, exclude=pelvis_xy)
        if len(pts):
            ij = self.cell(pts)
            np.add.at(self.hits, (ij[:, 0], ij[:, 1]), 1)
        floor = P.free_points(frame, max_range=max_range)
        if len(floor):
            ij = self.cell(floor)
            np.add.at(self.free, (ij[:, 0], ij[:, 1]), 1)

    def occupied(self):
        return (self.hits >= SEEN_HITS) & (self.hits * 4 >= self.free)

    def blocked(self, inflate=INFLATE):
        r = int(np.ceil(inflate / CELL))
        y, x = np.mgrid[-r:r + 1, -r:r + 1]
        disc = x * x + y * y <= (inflate / CELL) ** 2
        return ndimage.binary_dilation(self.occupied(), structure=disc)

    def reachable(self, start, inflate=INFLATE):
        """Cells connected to the start cell through unblocked cells (the start always passable)."""
        blocked = self.blocked(inflate)
        s = tuple(self.cell(start))
        blocked[s] = False
        labels, _ = ndimage.label(~blocked)
        return labels == labels[s]

    def plan(self, start, goal, inflate=INFLATE):
        """A* (8-connected) from start to goal xy. A goal inside an obstacle's margin or cut off is replaced
        by the reachable cell nearest to it. Returns world waypoints after line-of-sight pruning (the start
        excluded), or None when nothing is reachable."""
        blocked = self.blocked(inflate)
        s, g = tuple(self.cell(start)), tuple(self.cell(goal))
        blocked[s] = False
        reach = self.reachable(start, inflate)
        if not reach[g]:
            cells = np.argwhere(reach)
            if len(cells) <= 1:
                return None
            g = tuple(cells[np.argmin(np.linalg.norm(cells - np.array(g), axis=1))])
            goal = self.centre(g)
        n = blocked.shape[0]
        steps = [(1, 0, 1.), (-1, 0, 1.), (0, 1, 1.), (0, -1, 1.),
                 (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414)]
        cost = {s: 0.}
        parent = {s: None}
        heap = [(0., s)]
        g_arr = np.array(g)
        while heap:
            _, c = heapq.heappop(heap)
            if c == g:
                break
            for di, dj, w in steps:
                k = (c[0] + di, c[1] + dj)
                if not (0 <= k[0] < n and 0 <= k[1] < n) or blocked[k]:
                    continue
                new = cost[c] + w
                if new < cost.get(k, np.inf):
                    cost[k] = new
                    parent[k] = c
                    heapq.heappush(heap, (new + float(np.linalg.norm(np.array(k) - g_arr)), k))
        if g not in parent:
            return None
        path = []
        c = g
        while c is not None:
            path.append(c)
            c = parent[c]
        path = path[::-1]
        # Line-of-sight pruning on the blocked grid.
        out, i = [], 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not self._clear(blocked, path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        points = [self.centre(c) for c in out]
        if points:
            points[-1] = np.asarray(goal, float)[:2]
        return points

    @staticmethod
    def _clear(blocked, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 1
        for t in np.linspace(0, 1, n):
            i = int(round(a[0] + (b[0] - a[0]) * t))
            j = int(round(a[1] + (b[1] - a[1]) * t))
            if blocked[i, j]:
                return False
        return True


def look_around(ctx, sense, grid, angles=(0., .7, -.7)):
    """Add head-camera depth at the current heading and turned by ``angles`` (rad) to the grid."""
    start = ctx.env.pose()[3]
    for a in angles:
        if a:
            M.face_to(ctx, start + a, tolerance=.1, tries=1)
        grid.add(sense.frame(), ctx.env.pose()[:2])
    if any(angles):
        M.face_to(ctx, start, tolerance=.1, tries=1)


def go(ctx, sense, grid, goal, face=None, log=None, max_legs=12, guard=False, stop=.15, leg_m=1.6):
    """Walk to ``goal`` (pelvis xy) around seen obstacles: plan, walk at most ``leg_m`` along the plan,
    look, re-plan. Returns the remaining distance."""
    log = log if log is not None else []
    goal = np.asarray(goal, float)[:2]
    for leg in range(max_legs):
        here = ctx.env.pose()[:2]
        if np.linalg.norm(goal - here) <= stop + .05:
            break
        grid.add(sense.frame(), here)
        path = grid.plan(here, goal)
        if path is None or not len(path):
            log.append({"nav": "no path", "at": here.tolist()})
            break
        # The first waypoint more than 0.35 m away, cut to leg_m: then look again.
        while len(path) > 1 and np.linalg.norm(np.asarray(path[0]) - here) < .35:
            path = path[1:]
        target = np.asarray(path[0], float)
        offset = target - here
        if np.linalg.norm(offset) > leg_m:
            target = here + offset / np.linalg.norm(offset) * leg_m
        log.append({"nav leg": [round(float(v), 3) for v in target], "waypoints": len(path)})
        last = len(path) == 1 and np.linalg.norm(target - goal) < .05
        heading = float(np.arctan2(*(target - here)[::-1]))
        end_face = face if (last and face is not None) else heading
        if guard:
            guarded_walk(ctx, sense, target, end_face, stop=stop if last else .2, log=log)
        else:
            M.walk_to(ctx, target, end_face, stop=stop if last else .2)
    return float(np.linalg.norm(goal - ctx.env.pose()[:2]))


def guarded_walk(ctx, sense, goal, face, stop=.10, max_ticks=3000, log=None):
    """`manipulation.walk_to` with a depth corridor check every LOOK_EVERY_S: when something stands in the
    corridor within STOP_AHEAD_M (a person crossing), stop walking and hold until it has gone (at most
    CLEAR_WAIT_S), then walk on. Uses the head camera only."""
    _, player, skills, _ = motion.load()
    log = log if log is not None else []
    goal = np.asarray(goal, float)
    every = max(1, int(LOOK_EVERY_S / M.DT))
    if np.linalg.norm(goal - ctx.pose()[:2]) > stop + .04:
        motion.turn_to(ctx, M.bearing(ctx, goal), tol=.03)
        walking = False
        best = np.inf
        clip = motion.short_gait(ctx, "walk")
        end, start = clip.loop_point()
        waited = 0
        for k in range(max_ticks):
            distance = float(np.linalg.norm(goal - ctx.pose()[:2]))
            if distance <= stop or distance > best + .05:
                break
            if k % every == 0:
                here = ctx.env.pose()
                ahead = min(STOP_AHEAD_M, distance + .3)
                end_xy = here[:2] + (goal - here[:2]) / max(distance, 1e-6) * ahead
                hit = P.corridor_blocked(sense.frame(), here[:2], end_xy)
                if hit is not None and waited < CLEAR_WAIT_S / M.DT:
                    if walking:
                        ctx.set_phase("yield")
                        log.append({"yield": round(hit, 2), "at": here[:2].round(3).tolist(), "t": ctx.t})
                        skills.to_idle(ctx, .45, 10)
                        walking = False
                    for _ in range(every):
                        ctx.tick()
                    waited += every
                    continue
                if not walking:
                    ctx.set_phase("walk")
                    ctx.player.switch(clip, start, blend=16)
                    walking = True
            best = min(best, distance)
            if ctx.player.index >= end:
                ctx.player.switch(clip, start, 12)
            error = player.wrap(M.bearing(ctx, goal) - ctx.pose()[2])
            ctx.tick(player.Command(omega=float(np.clip(2. * error, -.45, .45))))
        if walking:
            skills.to_idle(ctx, .65, 12)
    motion.turn_to(ctx, face, tol=.02)
    ctx.hold(.3)
