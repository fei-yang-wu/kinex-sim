"""Task programs of all 14 tasks: one perception-driven executive per task.

Every program takes the robot context, the head camera (`tasks.Sense`) and the
instruction text. Goals come from onboard RGB-D (perception.py), forward
kinematics and odometry; reflexes from proprioception and the Inspire hands'
normal-force tactile packet. No program reads a simulator object pose, a
prop's joint state, a scenario trigger or the world description.
"""
import re

import numpy as np

from . import contact as C
from . import manipulation as M
from . import nav
from . import perception as P
from . import tasks as T

OBJECT_COLOURS = [c for c in P.COLOURS if c != "teal"]


def items(instruction):
    """(colour, shape) of each object the instruction names, in order."""
    text = instruction.lower()
    pattern = r"\b(" + "|".join(OBJECT_COLOURS) + r")\s+(cylinder|block|box)\b"
    return [(c, "block" if s == "box" else s) for c, s in re.findall(pattern, text)]


def _frame_object(frame, colour, shape):
    found = P.objects(frame, colour, shape)
    return found[0] if found else None


# ------------------------------------------------------------------ A. loco-manipulation
def single(ctx, sense, instruction, log):
    """pick-place-local, room-transfer, clutter-pick, shelf-height: one object to the teal mat."""
    return T.execute(ctx, sense, instruction, log)


# The open right hand around a grasp point, heading frame (x along the fingers, y to the robot's left): the
# fingers reach 12.5 cm past the point (wrapping its front on the close) and the hand slides in from
# M.SIDE on the right. Seen points in these zones are other objects the reach would hit.
REACH_ZONES = ((-.10, .15, -.20, -.025), (.03, .15, -.06, .06))


def _clear_face(frame, target, face0, log, spread=(0., .25, -.25, .5, -.5)):
    """The reach heading within +-0.5 rad of the table-edge heading ``face0`` with (nearly) the fewest
    seen points of other objects in REACH_ZONES, turning as little as possible."""
    centre = np.asarray(target["grasp"][:2], float)
    pts = P.points_near(frame, centre, target["surface_z"], radius=.30,
                        keep_out=max(target["size"]) / 2 + .03)
    scored = []
    for d in spread:
        rel = (pts - centre) @ M.heading(face0 + d)[:2, :2]      # columns: heading, left
        hits = sum(int(np.sum((rel[:, 0] > x0) & (rel[:, 0] < x1) & (rel[:, 1] > y0) & (rel[:, 1] < y1)))
                   for x0, x1, y0, y1 in REACH_ZONES)
        scored.append((hits, abs(d), float(face0 + d)))
    # The smallest turn whose zones are (nearly) as clear as the best: an oblique grasp holds less well.
    least = min(h for h, _, _ in scored)
    best = min(((h, a, f) for h, a, f in scored if h <= least + 3), key=lambda x: x[1])
    best = (best[0], best[2])
    log.append({"reach face": round(float(best[1]), 3), "edge face": round(float(face0), 3), "points in reach": best[0]})
    return best[1]


def _mat_edge_face(ctx):
    return lambda centre, frame: P.nearest_edge_face(frame, centre, M.bearing(ctx, centre))


def clutter(ctx, sense, instruction, log):
    """The target among distractors: same as `single`, but a candidate must also match the target's
    height (0.12 m, +-3 cm), so a tall distractor of a similar hue is not taken for it, and the reach
    heading turns (up to 0.5 rad) away from distractors the open hand would sweep."""
    colour, shape = items(instruction)[0]

    def find(frame):
        found = [o for o in P.objects(frame, colour, shape) if abs(o["height_m"] - P.SHAPES[shape]) < .03]
        return (found[0], frame) if found else None
    ctx.set_phase("look")
    seen = T._scan(ctx, sense, find)

    def face(target, frame):
        return _clear_face(frame, target, _edge_face(ctx, frame, target), log)
    return T.fetch_place(ctx, sense, colour, shape, "teal", log, seen=seen, face_of=face, find=find,
                         mat_face_of=_mat_edge_face(ctx))


def multi_table(ctx, sense, instruction, log):
    """Two objects from one table: the first to the teal mat, the second to the magenta mat. The second
    object's position is remembered from the first look (world coordinates from odometry and FK)."""
    (c1, s1), (c2, s2) = items(instruction)[:2]
    ctx.set_phase("look")
    seen = T._scan(ctx, sense, T._object(c1, s1))
    if seen is None:
        return {"success": False, "message": f"no {c1} {s1} in view", "log": log}
    second = _frame_object(seen[1], c2, s2)
    log.append({"second object seen": None if second is None else second["grasp"]})
    edge = dict(face_of=lambda o, f: _edge_face(ctx, f, o), mat_face_of=_mat_edge_face(ctx))
    first = T.fetch_place(ctx, sense, c1, s1, "teal", log, seen=seen, **edge)
    if not first["success"]:
        return {"success": False, "message": "first object", "log": log}
    # Back to the source table: walk to 1.2 m in front of the remembered second object and look again.
    ctx.set_phase("return")
    if second is not None:
        goal = np.asarray(second["grasp"][:2])
        offset = goal - ctx.env.pose()[:2]
        d = float(np.linalg.norm(offset))
        if d > 1.4:
            grid = nav.Grid(ctx.env.pose()[:2])
            nav.go(ctx, sense, grid, goal - offset / d * 1.2, face=float(np.arctan2(offset[1], offset[0])), log=log)
        M.face_to(ctx, M.bearing(ctx, goal), tolerance=.08, tries=2)
    seen = T._scan(ctx, sense, T._object(c2, s2))
    out = T.fetch_place(ctx, sense, c2, s2, "magenta", log, seen=seen, **edge)
    return {"success": bool(out["success"]), "log": log}


def bimanual_inspire(ctx, sense, instruction, log):
    """One object per hand: the right hand picks and stows its object, the left hand picks the other from its
    own stance; carry both; place both on the teal mat (right, then left)."""
    (cr, sr), (cl, sl) = items(instruction)[:2]
    ctx.set_phase("look")
    both = None
    for _ in range(2):
        seen = T._scan(ctx, sense, T._object(cr, sr))
        if seen is None:
            break
        left = _frame_object(seen[1], cl, sl)
        if left is not None:
            both = (seen[0], left, seen[1])
            break
    if both is None:
        return {"success": False, "message": "objects not in view", "log": log}
    right, left, frame = both
    mid = (np.asarray(right["grasp"]) + np.asarray(left["grasp"])) / 2
    face = T._face(ctx, frame, [*mid[:2], right["surface_z"]])
    lat = M.heading(face)[:2, 1]
    half = float(abs(lat @ (np.asarray(right["grasp"][:2]) - np.asarray(left["grasp"][:2]))) / 2)
    log.append({"objects": [right["grasp"], left["grasp"]], "half_spacing": half})
    # Each hand picks from its own stance (the single-hand pick); the first object is stowed in to the
    # body before the robot steps sideways to the second.
    r = M.pick(ctx, right["grasp"], face=face, surface_z=right["surface_z"],
               object_yaw=right["yaw"] if sr == "block" else None)
    log.append({"pick right": {k: v for k, v in r.items() if k != "tactile"}})
    if not r["success"]:
        return {"success": False, "message": "right pick", "log": log}
    M.stow(ctx, "right")
    # Back off further: from here the left stance is a normal walk-up, not a sidestep of turning in place
    # beside the table (stepping turns overshoot with an arm raised).
    M.step(ctx, -.30, face)
    # Tuck the held object out to the right side: stowed in front of the body it swept into the left
    # object when the robot walked up to the left stance (they ended 9 cm apart in the seed-0 smoke run).
    held = M.holding(ctx, "right")
    rel = M.heading(ctx.env.pose()[3]).T @ (held.ik.grasp()[0] - M.body(ctx, np.zeros(3)))
    held.reach("tuck", M.body(ctx, np.r_[.14, -.32, rel[2]]), 50, refine=1)
    # The left object again, as seen from here (the right pick may have nudged it).
    M.face_to(ctx, face, tolerance=.06, tries=2)
    again = _frame_object(sense.frame(), cl, sl)
    if again is not None and np.linalg.norm(np.asarray(again["grasp"][:2]) - left["grasp"][:2]) < .15:
        left = again
    log.append({"left object": left["grasp"]})
    l = M.pick(ctx, left["grasp"], face=face, surface_z=left["surface_z"],
               object_yaw=left["yaw"] if sl == "block" else None, side="left")
    log.append({"pick left": {k: v for k, v in l.items() if k != "tactile"}})
    if not l["success"]:
        return {"success": False, "message": "left pick", "log": log}
    M.stow(ctx, "left")
    # The right object back from the side tuck to its front stow for the carry: held out at the side it
    # slipped out during the mat search (Wave 2B smoke run).
    held.stowed = False
    M.stow(ctx, "right", back=False)
    ctx.set_phase("find mat")
    seen = T._scan(ctx, sense, T._mat)
    if seen is None:
        return {"success": False, "message": "no mat in view", "log": log}
    mat, frame = seen
    mat_face = T._face(ctx, frame, mat["centre"])
    lat = M.heading(mat_face)[:3, 1]
    centre = np.asarray(mat["centre"], float)
    if np.linalg.norm(centre[:2] - ctx.env.pose()[:2]) > T.NEAR_M:
        point = centre[:2] - M.heading(mat_face)[:2, 0] * 1.2
        M.walk_to(ctx, point, mat_face, stop=.15)
        seen = T._scan(ctx, sense, T._mat, looks=3)
        if seen is not None:
            centre = np.asarray(seen[0]["centre"], float)
    spread = .15
    a = M.place(ctx, centre - lat * spread, face=mat_face, side="right")
    log.append({"place right": a})
    b = M.place(ctx, centre + lat * spread, face=mat_face, side="left")
    log.append({"place left": b})
    return {"success": bool(a["success"] and b["success"]), "log": log}


def bimanual_box(ctx, sense, instruction, log):
    """A wide box between both palms: find it, squeeze, lift, carry to the teal mat, set it down."""
    colour = items(instruction.replace(" box", " block"))[0][0] if items(instruction.replace(" box", " block")) \
        else T.words(instruction)[0]
    ctx.set_phase("look")

    def find(frame):
        found = [o for o in P.objects(frame, colour) if o["height_m"] > .13]
        return (found[0], frame) if found else None
    seen = T._scan(ctx, sense, find)
    if seen is None:
        return {"success": False, "message": "no box in view", "log": log}
    box, frame = seen
    face = T._face(ctx, frame, [*box["grasp"][:2], box["surface_z"]])
    half = float(max(box["size"])) / 2
    log.append({"box": box["grasp"], "size": box["size"], "face": face})
    r = C.box_pick(ctx, box["grasp"], half, face, box["surface_z"], log)
    if not r["success"]:
        return {"success": False, "message": "squeeze", "log": log}
    M.step(ctx, -M.BACK, ctx.env.pose()[3])
    C.box_carry_pose(ctx, ctx.dex_pair, .0)
    ctx.set_phase("find mat")
    seen = T._scan(ctx, sense, T._mat)
    if seen is None:
        return {"success": False, "message": "no mat in view", "log": log}
    mat, frame = seen
    mat_face = T._face(ctx, frame, mat["centre"])
    out = C.box_place(ctx, mat["centre"], mat_face, log)
    return {"success": bool(out["success"]), "log": log}


# ------------------------------------------------------------------ B. visual navigation
def _edge_face(ctx, frame, target):
    point = [*target["grasp"][:2], target["surface_z"]]
    return P.nearest_edge_face(frame, point, M.bearing(ctx, point))


def _stance_point(target, frame, ctx, grid=None, backs=(1.0, .85, .7)):
    """The walk-up point behind the grasp stance at the nearest table edge: 1 m back from the object, or
    closer when that point lies in a seen obstacle (an occluding panel in front of the table)."""
    face = _edge_face(ctx, frame, target)
    axis = M.heading(face)[:2, 0]
    points = [np.asarray(target["grasp"][:2]) - axis * b for b in backs]
    if grid is not None:
        blocked = grid.blocked(.30)
        free = [p for p in points if not blocked[tuple(grid.cell(p))]]
        points = free or points
    return points[0], face


def search(ctx, sense, colour, shape, grid, log, rounds=5):
    """Look around; while the object is not in view, walk (planned around seen obstacles) toward the
    unvisited table top or the farthest seen free floor, and look again. Returns (object, frame) or None."""
    visited = [ctx.env.pose()[:2].copy()]
    for k in range(rounds):
        tops = []

        def find(frame):
            grid.add(frame, ctx.env.pose()[:2])
            tops.extend(P.tables(frame))
            return T._object(colour, shape)(frame)
        ctx.set_phase("search")
        seen = T._scan(ctx, sense, find)
        if seen is not None:
            return seen
        # The next viewpoint: the reachable seen floor farthest from every viewpoint so far (within 4.5 m),
        # preferring cells near a table top seen but not yet visited.
        here = ctx.env.pose()[:2]
        goal = None
        reach = grid.reachable(here) & (grid.free > 2)
        cells = grid.centre(np.argwhere(reach))
        if len(cells):
            score = np.min([np.linalg.norm(cells - v, axis=1) for v in visited], axis=0)
            score = np.where(np.linalg.norm(cells - here, axis=1) < 4.5, score, 0.)
            for centre, _ in tops:
                xy = np.asarray(centre[:2])
                if min(np.linalg.norm(xy - v) for v in visited) > 2.:
                    d = np.linalg.norm(cells - xy, axis=1)
                    score = score + np.where((d > .9) & (d < 1.5), 1., 0.)
            if score.max() > .8:
                goal = cells[int(np.argmax(score))]
        if goal is None:
            break
        log.append({"explore": [round(float(v), 2) for v in goal]})
        nav.go(ctx, sense, grid, goal, log=log, max_legs=3)
        visited.append(ctx.env.pose()[:2].copy())
    return None


def _approach_and_pick(ctx, sense, colour, shape, grid, seen, log):
    target, frame = seen
    stance, face = _stance_point(target, frame, ctx, grid)
    for _ in range(2):
        if np.linalg.norm(stance - ctx.env.pose()[:2]) <= .5:
            break
        ctx.set_phase("navigate")
        nav.go(ctx, sense, grid, stance, face=face, log=log)
        again = T._scan(ctx, sense, T._object(colour, shape), looks=3)
        if again is not None:
            target, frame = again
    face = _edge_face(ctx, frame, target)
    result = M.pick(ctx, target["grasp"], face=face, surface_z=target["surface_z"],
                    object_yaw=target["yaw"] if shape == "block" else None)
    log.append({"pick": {k: v for k, v in result.items() if k != "tactile"}})
    return result


def fetch(ctx, sense, instruction, log):
    """visnav-obstacle-slalom, visnav-search-and-fetch: find the object, walk to it around obstacles,
    pick it up and hold it."""
    colour, shape = items(instruction)[0]
    grid = nav.Grid(ctx.env.pose()[:2])
    seen = search(ctx, sense, colour, shape, grid, log)
    if seen is None:
        return {"success": False, "message": f"no {colour} {shape} found", "log": log}
    result = _approach_and_pick(ctx, sense, colour, shape, grid, seen, log)
    if not result["success"]:
        return {"success": False, "message": "grasp failed", "log": log}
    M.stow(ctx)
    ctx.set_phase("hold")
    ctx.hold(1.)
    return {"success": bool(ctx.env.tactile()["opposed_contact"]), "log": log}


def doorway(ctx, sense, instruction, log):
    """Remember the teal mat in this room, go through the doorway to find the object, pick it, come back
    through the doorway and place it on the mat."""
    colour, shape = items(instruction)[0]
    grid = nav.Grid(ctx.env.pose()[:2])
    ctx.set_phase("look")
    home = None

    def find_mat(frame):
        grid.add(frame, ctx.env.pose()[:2])
        return T._mat(frame)
    seen = T._scan(ctx, sense, find_mat)
    if seen is not None:
        home, home_from = seen[0], ctx.env.pose()[:2].copy()
        log.append({"mat": home["centre"]})
    seen = search(ctx, sense, colour, shape, grid, log, rounds=6)
    if seen is None:
        return {"success": False, "message": f"no {colour} {shape} found", "log": log}
    result = _approach_and_pick(ctx, sense, colour, shape, grid, seen, log)
    if not result["success"]:
        return {"success": False, "message": "grasp failed", "log": log}
    M.stow(ctx)
    ctx.set_phase("return")
    if home is None:
        return {"success": False, "message": "no mat seen", "log": log}
    centre = np.asarray(home["centre"], float)
    # 1.2 m in front of the mat, on the side it was first seen from.
    goal = centre[:2] - _unit(centre[:2] - home_from) * 1.2
    nav.go(ctx, sense, grid, goal, face=M.bearing(ctx, centre[:2]), log=log, max_legs=10)
    seen = T._scan(ctx, sense, T._mat, looks=3)
    if seen is not None:
        mat, frame = seen
        face = T._face(ctx, frame, mat["centre"])
        centre = np.asarray(mat["centre"], float)
    else:
        face = M.bearing(ctx, centre[:2])

    def relook():
        m = P.mat(sense.frame())
        return None if m is None else m["centre"]
    placed = M.place(ctx, centre, face=face, relook=relook)
    log.append({"place": placed})
    return {"success": bool(placed["success"]), "log": log}


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


# ------------------------------------------------------------------ C. asynchronous disturbances
def moving_target(ctx, sense, instruction, log, open_loop=False):
    """Room transfer onto a pad that may move: the place looks again from the stand-back point and accepts
    a pad shift of up to 0.7 m (re-planning the stance). ``open_loop`` places at the first-seen pad position
    (the synchronous baseline that misses a moved pad)."""
    colour, shape = items(instruction)[0]
    if open_loop:
        return T.fetch_place(ctx, sense, colour, shape, "teal", log, accept=0.)
    return T.fetch_place(ctx, sense, colour, shape, "teal", log, accept=.7)


def dynamic_obstacle(ctx, sense, instruction, log):
    """Room transfer with every walk guarded: the head camera checks the corridor ahead every 0.4 s and the
    robot holds while a person stands in it."""
    ctx.guard = lambda goal, face, stop: nav.guarded_walk(ctx, sense, goal, face, stop=stop, log=log)
    try:
        return T.execute(ctx, sense, instruction, log)
    finally:
        ctx.guard = None


# ------------------------------------------------------------------ D. contact-rich, articulated
def push_button(ctx, sense, instruction, log):
    """Find the magenta button, press it with the palm until force and travel confirm the click, then the
    local pick and place."""
    ctx.set_phase("look")

    def find(frame):
        m = P.marker(frame, "magenta", max_extent=.12)
        return (m, frame) if m is not None else None
    seen = T._scan(ctx, sense, find)
    if seen is None:
        return {"success": False, "message": "no button in view", "log": log}
    button = seen[0]
    log.append({"button": button})
    if np.linalg.norm(np.asarray(button["centre"][:2]) - ctx.env.pose()[:2]) > 1.2:
        n = _unit(np.asarray(button["normal"][:2]))
        M.walk_to(ctx, np.asarray(button["centre"][:2]) + n * .9, float(np.arctan2(-n[1], -n[0])), stop=.15)
        again = T._scan(ctx, sense, find, looks=3)
        if again is not None:
            button = again[0]
    for attempt in range(2):
        pressed = C.press(ctx, button["near"], button["normal"], log)
        if pressed["success"]:
            break
        # Not confirmed (a stance 10 cm off left the tips short): step back, look again, press again.
        M.step(ctx, -.25, ctx.env.pose()[3])
        again = T._scan(ctx, sense, find, looks=3)
        if again is not None:
            button = again[0]
    if not pressed["success"]:
        return {"success": False, "message": "button not confirmed", "log": log}
    M.step(ctx, -.25, ctx.env.pose()[3])
    colour, shape = items(instruction)[0]
    # The press leaves the robot at the console, often off a short end of the table: reach from the table
    # edge nearest the object (the heading closest to the bearing went in over a short end, 0.48 m deep).
    out = T.fetch_place(ctx, sense, colour, shape, "teal", log, face_of=lambda o, f: _edge_face(ctx, f, o),
                         mat_face_of=_mat_edge_face(ctx))
    return {"success": bool(out["success"]), "log": log}


def drawer(ctx, sense, instruction, log):
    """Find the lime drawer handle, pull the drawer open, then pick the object from the drawer and hold."""
    colour, shape = items(instruction)[0]
    ctx.set_phase("look")

    def find(frame):
        m = P.marker(frame, "lime", max_extent=.1)
        return (m, frame) if m is not None else None
    seen = T._scan(ctx, sense, find)
    if seen is None:
        return {"success": False, "message": "no handle in view", "log": log}
    handle, frame = seen
    centre = np.asarray(handle["centre"], float)
    surfaces = [t for t, _ in P.tables(frame) if centre[2] - .25 < t[2] < centre[2] - .03]
    surface = min(surfaces, key=lambda t: np.linalg.norm(np.asarray(t[:2]) - centre[:2])) if surfaces else \
        [*centre[:2], centre[2] - .09]
    face = P.support_face(frame, [*centre[:2], surface[2]], M.bearing(ctx, centre[:2]))
    log.append({"handle": handle, "surface": surface, "face": face})
    pulled = C.pull_drawer(ctx, centre, surface[2], face=face, distance=.25, log=log)
    if not pulled["success"]:
        return {"success": False, "message": "handle grasp", "log": log}
    # Room in front of the opened drawer for the pick stance.
    M.step(ctx, -.2, ctx.env.pose()[3])
    ctx.set_phase("look")
    seen = T._scan(ctx, sense, T._object(colour, shape), looks=3)
    if seen is None:
        return {"success": False, "message": f"no {colour} {shape} in the drawer", "log": log}
    target, frame = seen
    f = T._face(ctx, frame, [*target["grasp"][:2], target["surface_z"]])
    result = M.pick(ctx, target["grasp"], face=f, surface_z=target["surface_z"],
                    object_yaw=target["yaw"] if shape == "block" else None)
    log.append({"pick": {k: v for k, v in result.items() if k != "tactile"}})
    if not result["success"]:
        return {"success": False, "message": "grasp failed", "log": log}
    M.stow(ctx)
    ctx.hold(1.)
    return {"success": bool(ctx.env.tactile()["opposed_contact"]), "log": log}


PROGRAMS = {
    "pick_place_local": single, "locomanip_room_transfer": single, "locomanip_clutter_pick": clutter,
    "locomanip_shelf_height": single, "locomanip_multi_table": multi_table,
    "locomanip_bimanual_box": bimanual_box, "locomanip_bimanual_inspire": bimanual_inspire,
    "visnav_obstacle_slalom": fetch, "visnav_search_and_fetch": fetch, "visnav_doorway_fetch": doorway,
    "async_moving_target": moving_target, "async_dynamic_obstacle": dynamic_obstacle,
    "push_button_then_fetch": push_button, "drawer_open_pick": drawer,
}


def run(task, ctx, sense, instruction, log=None, **options):
    log = log if log is not None else []
    out = PROGRAMS[task](ctx, sense, instruction, log, **options)
    # Stand still after the last release so a placed object that rocks on its rim comes to rest.
    ctx.set_phase("settle")
    ctx.hold(1.)
    return out
