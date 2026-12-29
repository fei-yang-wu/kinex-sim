"""Seeded procedural worlds of the Wave 2 tasks (the Wave 1 tasks stay in `procedural._draw`, unchanged).

Same contract as `procedural`: a world is plain JSON-serialisable data, the
same (task, seed) always gives the same world, seeds 0-99 draw from the
development split and 1000-1099 from the held-out evaluation split
(`procedural.SPLITS`: room size, vMaterials, light, table heights, object
colours, clutter kinds).

Wave 2 adds three kinds of world element:

  props   bodies with their own joint: a sliding drawer tray (prismatic,
          damped), a spring-loaded push button (prismatic, spring and travel
          stop), a destination pad that the scenario moves (kinematic).
  events  scenario triggers run by the simulator, never read by a robot
          program: a pad shift once the robot carries, a pedestrian crossing
          the carry corridor once the robot comes near.
  goal    `kind` selects the offline judge (SIMULATION-ONLY).

Markers. Teal and magenta mats, a lime drawer handle and a magenta button cap
are the colours a program may be told to look for. Tasks that use magenta
draw no purple objects (warm evaluation light turns purple toward magenta),
the drawer task no yellow ones.
"""
import math

import numpy as np

from . import procedural as P

COLOUR_NAMES = {(.86, .22, .16): "red", (.95, .55, .10): "orange", (.20, .45, .85): "blue",
                (.55, .20, .70): "purple", (.12, .62, .35): "green", (.92, .80, .12): "yellow"}
TEAL, MAGENTA, LIME = [.04, .55, .62], [.85, .12, .55], [.55, .85, .10]
BUTTON_TRAVEL, BUTTON_CLICK = .012, .008
TRAY_PULL = .30


def colour_name(c):
    return COLOUR_NAMES.get(tuple(c), "coloured")


# ------------------------------------------------------------------ shared pieces
def _room(rng, spec, split):
    (l0, l1), (w0, w1), (h0, h1) = spec["room"]
    L, W, H = float(rng.uniform(l0, l1)), float(rng.uniform(w0, w1)), float(rng.uniform(h0, h1))
    floor = spec["floors"][rng.integers(len(spec["floors"]))]
    wall = spec["walls"][rng.integers(len(spec["walls"]))]
    table_material = spec["tables"][rng.integers(len(spec["tables"]))]
    walls = [
        dict(name="wall_south", pos=[L / 2, -P.WALL / 2, H / 2], half=[L / 2 + P.WALL, P.WALL / 2, H / 2]),
        dict(name="wall_north", pos=[L / 2, W + P.WALL / 2, H / 2], half=[L / 2 + P.WALL, P.WALL / 2, H / 2]),
        dict(name="wall_west", pos=[-P.WALL / 2, W / 2, H / 2], half=[P.WALL / 2, W / 2, H / 2]),
        dict(name="wall_east", pos=[L + P.WALL / 2, W / 2, H / 2], half=[P.WALL / 2, W / 2, H / 2]),
    ]
    for box in walls:
        box.update(role="wall", material=wall)
    light = dict(kelvin=float(rng.uniform(*spec["kelvin"])), sun_nits=float(rng.uniform(*spec["sun"])),
                 sun_azimuth=float(rng.uniform(-math.pi, math.pi)), ceiling_nits=float(rng.uniform(2600., 4200.)))
    return dict(L=L, W=W, H=H, floor=floor, wall=wall, table_material=table_material, walls=walls, light=light,
                split=split)


def _table(rng, spec, name, center, yaw, size=None, top=None):
    size = size or (float(rng.uniform(.9, 1.3)), float(rng.uniform(.6, .75)))
    top = float(rng.uniform(*spec["table_top"])) if top is None else float(top)
    return dict(name=name, center=[float(center[0]), float(center[1])], yaw=float(yaw), size=list(size), top=top)


def _inside(xy, room, margin):
    return margin < xy[0] < room["L"] - margin and margin < xy[1] < room["W"] - margin


def _fits(table, room, margin=P.CLEAR):
    r = math.hypot(*table["size"]) / 2 + margin
    return _inside(table["center"], room, r)


def _apart(tables, gap=1.0):
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if math.dist(a["center"], b["center"]) < (math.hypot(*a["size"]) + math.hypot(*b["size"])) / 2 + gap:
                return False
    return True


def _face_each_other(rng, a, b):
    """Turn both tables so their working (local -y) edges face each other."""
    gap = math.dist(a["center"], b["center"])
    for one, two in ((a, b), (b, a)):
        u = np.subtract(two["center"], one["center"]) / gap
        one["yaw"] = float(math.atan2(u[0], -u[1]) + rng.uniform(-.15, .15))


def _face_point(rng, table, xy):
    u = np.subtract(xy, table["center"])
    table["yaw"] = float(math.atan2(u[0], -u[1]) + rng.uniform(-.12, .12))


def _stand(table, xy, extra=.25):
    """The pelvis stand-back point in front of a point on a table."""
    return np.asarray(xy) - P._heading(table["yaw"]) @ [0., P.STANDOFF + extra]


def _clear_path(a, b, tables, room, margin=.4, boxes=()):
    n = int(math.dist(a, b) / .1) + 1
    for k in range(n + 1):
        p = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * k / n
        if not _inside(p, room, .45):
            return False
        if any(P._table_distance(p, t) < margin for t in tables):
            return False
        if any(_box_distance(p, box) < margin for box in boxes):
            return False
    return True


def _box_distance(p, box):
    local = P._heading(box.get("yaw", 0.)).T @ (np.asarray(p) - box["pos"][:2])
    d = np.abs(local) - np.asarray(box["half"][:2])
    return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d[0], d[1]), 0))


def _object(rng, name, table, along, depth, colour, kind=None, mass=None):
    kind = kind or ("cylinder" if rng.random() < .5 else "block")
    xy = P._surface_point(table, along, depth)
    obj = dict(name=name, kind=kind, **P.TARGETS[kind], color=list(colour),
               mass=float(rng.uniform(.2, .4) if mass is None else mass), table=table["name"])
    obj["half"] = list(obj["half"])
    obj["pos"] = [float(xy[0]), float(xy[1]), table["top"] + obj["half"][2] + .0005]
    obj["yaw"] = float(table["yaw"] + (rng.uniform(-.3, .3) if kind == "block" else 0.))
    return obj


def _mat(name, table, xy, colour, half=P.MAT):
    return dict(name=name, pos=[float(xy[0]), float(xy[1]), table["top"] + half[2]], half=list(half),
                yaw=table["yaw"], role="mat", table=table["name"], material="silicone", color=list(colour),
                colour="teal" if colour == TEAL else "magenta")


def _clutter(rng, spec, tables, keep, n, avoid=.28, colours=None):
    out = []
    for i in range(n):
        t = tables[rng.integers(len(tables))]
        c = P.CLUTTER[spec["clutter"][rng.integers(len(spec["clutter"]))]]
        xy = P._surface_point(t, float(rng.uniform(-t["size"][0] / 2 + .12, t["size"][0] / 2 - .12)),
                              float(rng.uniform(.35, t["size"][1] - .1)))
        if any(math.dist(xy, k) < avoid for k in keep):
            continue
        colour = colours[rng.integers(len(colours))] if colours else [float(v) for v in rng.uniform(.1, .9, 3)]
        out.append(dict(name=f"clutter{i}", kind="clutter", shape=c["shape"], half=list(c["half"]),
                        pos=[float(xy[0]), float(xy[1]), t["top"] + c["half"][2] + .0005],
                        yaw=float(rng.uniform(-math.pi, math.pi)), mass=float(rng.uniform(.3, .8)),
                        color=list(colour), table=t["name"]))
        keep = list(keep) + [xy]
    return out


def _walkers(rng, spec, room, tables, corridor, boxes=()):
    """Background mannequins on closed loops, clear of tables and of the robot's corridor."""
    out = []
    for i in range(int(rng.integers(spec["mannequins"][0], spec["mannequins"][1] + 1))):
        for _ in range(30):
            cx, cy = float(rng.uniform(1., room["L"] - 1.)), float(rng.uniform(1., room["W"] - 1.))
            hx, hy = float(rng.uniform(.4, 1.2)), float(rng.uniform(.3, .8))
            path = [[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]]
            pts = P._densify(path)
            if (all(_inside(p, room, .4) for p in pts)
                    and min(P._segment_distance(p, corridor) for p in pts) > 1.1
                    and all(P._table_distance(p, t) > .45 for p in pts for t in tables)
                    and all(_box_distance(p, b) > .45 for p in pts for b in boxes)):
                out.append(dict(name=f"mannequin{i}", path=path, speed=float(rng.uniform(.5, 1.1)),
                                phase=float(rng.uniform(0, 4)), height=float(rng.uniform(1.62, 1.86)),
                                color=[float(v) for v in rng.uniform(.25, .8, 3)]))
                break
    return out


def _start_facing(rng, table, xy, room, back=(1.0, 1.4)):
    R = P._heading(table["yaw"])
    start = np.asarray(xy) - R @ [0., float(rng.uniform(*back))]
    yaw = float(table["yaw"] + math.pi / 2 + rng.uniform(-.25, .25))
    return start, yaw


def _world(task, seed, room, tables, statics, objects, start, goal, instruction, mannequins=(), props=(),
           events=()):
    boxes = list(room["walls"]) + list(statics)
    for t in tables:
        boxes += P._table(t["name"], t["center"], t["yaw"], t["size"], t["top"], room["table_material"])
    return dict(task=task, seed=int(seed), split=room["split"],
                room=dict(size=[room["L"], room["W"], room["H"]], floor=room["floor"], wall=room["wall"]),
                tables=tables, static_boxes=boxes, objects=list(objects), mannequins=list(mannequins),
                props=list(props), events=list(events), light=room["light"],
                start=dict(xy=[float(v) for v in start[0]], yaw=float(start[1])), goal=goal,
                instruction=instruction)


def _what(obj):
    return f"{colour_name(obj['color'])} {'cylinder' if obj['kind'] == 'cylinder' else 'block'}"


def _two_tables(rng, spec, room, gap=(2.4, 5.0), sizes=(None, None), tops=(None, None)):
    tables = []
    for i in range(2):
        t = _table(rng, spec, f"table{i}", (0., 0.), 0., sizes[i], tops[i])
        r = math.hypot(*t["size"]) / 2 + P.CLEAR
        if room["L"] - 2 * r <= 0 or room["W"] - 2 * r <= 0:
            return None
        t["center"] = [float(rng.uniform(r, room["L"] - r)), float(rng.uniform(r, room["W"] - r))]
        tables.append(t)
    d = math.dist(tables[0]["center"], tables[1]["center"])
    if not gap[0] <= d <= gap[1] or not _apart(tables):
        return None
    _face_each_other(rng, *tables)
    return tables


def _transfer_layout(rng, spec, room, n_extra=(0, 2), gap=(2.4, 5.0), sizes=(None, None), tops=(None, None)):
    """Source and destination tables facing each other, a clear straight carry corridor, extra tables."""
    tables = _two_tables(rng, spec, room, gap, sizes, tops)
    if tables is None:
        return None
    for i in range(int(rng.integers(*n_extra)) if n_extra[1] > n_extra[0] else 0):
        t = _table(rng, spec, f"table{2 + i}", (0., 0.), float(rng.choice([0., math.pi / 2])))
        r = math.hypot(*t["size"]) / 2 + P.CLEAR
        t["center"] = [float(rng.uniform(r, room["L"] - r)), float(rng.uniform(r, room["W"] - r))]
        tables.append(t)
    if not _apart(tables):
        return None
    return tables


# ------------------------------------------------------------------ tasks
def multi_table(task, seed, spec, rng, room):
    """Two objects on table A; the first to the teal mat on B, the second to the magenta mat on C."""
    tables = []
    for i in range(3):
        t = _table(rng, spec, f"table{i}", (0., 0.), 0.)
        r = math.hypot(*t["size"]) / 2 + P.CLEAR
        t["center"] = [float(rng.uniform(r, room["L"] - r)), float(rng.uniform(r, room["W"] - r))]
        tables.append(t)
    a, b, c = tables
    if not _apart(tables) or not all(2.2 <= math.dist(a["center"], t["center"]) <= 5. for t in (b, c)):
        return None
    _face_point(rng, a, np.mean([b["center"], c["center"]], 0))
    _face_point(rng, b, a["center"])
    _face_point(rng, c, a["center"])
    colours = [col for col in spec["colors"] if COLOUR_NAMES[tuple(col)] != "purple"]
    order = rng.permutation(len(colours))[:2]
    first = _object(rng, "target_object", a, float(rng.uniform(-.25, -.12)), P.EDGE, colours[order[0]])
    second = _object(rng, "target_object2", a, float(rng.uniform(.12, .25)), P.EDGE, colours[order[1]])
    mats = [_mat("target_mat", b, P._surface_point(b, float(rng.uniform(-.12, .12)), P.EDGE), TEAL),
            _mat("target_mat2", c, P._surface_point(c, float(rng.uniform(-.12, .12)), P.EDGE), MAGENTA)]
    stands = [_stand(a, first["pos"][:2]), _stand(b, mats[0]["pos"][:2]), _stand(c, mats[1]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands):
        return None
    if not (_clear_path(stands[0], stands[1], tables, room) and _clear_path(stands[0], stands[2], tables, room)):
        return None
    start = _start_facing(rng, a, first["pos"][:2], room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables):
        return None
    objects = [first, second] + _clutter(rng, spec, [b, c], [m["pos"][:2] for m in mats], int(rng.integers(0, 3)))
    corridor = [start[0], stands[0], stands[1], stands[0], stands[2]]
    goal = dict(kind="sort", pairs=[["target_object", "target_mat"], ["target_object2", "target_mat2"]],
                source_table=a["name"])
    instruction = (f"Sort the objects on the table in front of you: put the {_what(first)} upright on the teal "
                   f"mat and the {_what(second)} upright on the magenta mat.")
    return _world(task, seed, room, tables, mats, objects, start, goal, instruction,
                  _walkers(rng, spec, room, tables, corridor))


def clutter_pick(task, seed, spec, rng, room):
    """A target among 3-5 distractors; the hand's slide lane (robot's right) and the front stay clear."""
    t = _table(rng, spec, "table0", (0., 0.), float(rng.choice([0., math.pi / 2, math.pi, -math.pi / 2])),
               size=(float(rng.uniform(1.15, 1.4)), float(rng.uniform(.65, .8))))
    r = math.hypot(*t["size"]) / 2 + P.CLEAR
    t["center"] = [float(rng.uniform(r, room["L"] - r)), float(rng.uniform(r, room["W"] - r))]
    t["yaw"] += float(rng.uniform(-.15, .15))
    names = [tuple(c) for c in spec["colors"]]
    colour = spec["colors"][rng.integers(len(names))]
    along = float(rng.uniform(-.25, -.05))
    target = _object(rng, "target_object", t, along, P.EDGE + .02, colour)
    side = 1. if rng.random() < .5 else -1.
    mat_along = along + .45 if along + .45 < t["size"][0] / 2 - .2 else along - .4
    mats = [_mat("target_mat", t, P._surface_point(t, mat_along, P.EDGE), TEAL)]
    # Other palette colours and neutral greys (an off-palette warm beige reads as orange after AgX).
    others = [c for c in spec["colors"] if tuple(c) != tuple(colour)] + [[.35, .35, .38], [.62, .62, .64]]
    distractors = []
    for i in range(int(rng.integers(3, 6))):
        for _ in range(40):
            # Around the target: behind it or to the robot's left (local -x); the slide lane is local +x.
            dx, dy = float(rng.uniform(-.26, .02)), float(rng.uniform(-.02, .26))
            if dx > -.09 and dy < .10:
                continue
            xy = P._surface_point(t, along + dx, P.EDGE + .02 + dy)
            local = P._heading(t["yaw"]).T @ (xy - np.asarray(t["center"]))
            if abs(local[0]) > t["size"][0] / 2 - .06 or abs(local[1]) > t["size"][1] / 2 - .06:
                continue
            if any(math.dist(xy, d["pos"][:2]) < .11 for d in distractors) or math.dist(xy, mats[0]["pos"][:2]) < .3:
                continue
            kind = ["box", "cylinder", "tall_cylinder"][rng.integers(3)]
            c = P.CLUTTER[kind]
            col = others[rng.integers(len(others))]
            distractors.append(dict(name=f"distractor{i}", kind="clutter", shape=c["shape"], half=list(c["half"]),
                                    pos=[float(xy[0]), float(xy[1]), t["top"] + c["half"][2] + .0005],
                                    yaw=float(rng.uniform(-math.pi, math.pi)), mass=float(rng.uniform(.3, .6)),
                                    color=list(col), table=t["name"]))
            break
    if len(distractors) < 3:
        return None
    start = _start_facing(rng, t, target["pos"][:2], room)
    if not _inside(start[0], room, .5):
        return None
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"],
                distractors=[d["name"] for d in distractors], source_table=t["name"], target_table=t["name"])
    instruction = (f"Pick up the {_what(target)} from among the clutter without knocking the other objects over, "
                   f"and place it upright on the teal mat on the same table.")
    return _world(task, seed, room, [t], mats, [target] + distractors, start, goal, instruction,
                  _walkers(rng, spec, room, [t], [start[0], target["pos"][:2]]))


def bimanual_box(task, seed, spec, rng, room):
    """A wide, heavy box: both palms squeeze its ends; carried to the other table's teal mat."""
    tables = _transfer_layout(rng, spec, room, n_extra=(0, 1), gap=(2.2, 4.2),
                              sizes=((float(rng.uniform(1.0, 1.3)), .7), (float(rng.uniform(1.0, 1.3)), .7)))
    if tables is None:
        return None
    a, b = tables[:2]
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    half = [float(rng.uniform(.17, .20)), float(rng.uniform(.10, .12)), float(rng.uniform(.08, .10))]
    xy = P._surface_point(a, float(rng.uniform(-.1, .1)), .18)
    box = dict(name="target_object", kind="box", shape="box", half=half, color=list(colour),
               mass=float(rng.uniform(1.5, 2.5)), table=a["name"],
               pos=[float(xy[0]), float(xy[1]), a["top"] + half[2] + .0005], yaw=float(a["yaw"]))
    mat_half = (.26, .20, .002)
    mats = [_mat("target_mat", b, P._surface_point(b, float(rng.uniform(-.1, .1)), .22), TEAL, mat_half)]
    stands = [_stand(a, xy), _stand(b, mats[0]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands) or not _clear_path(*stands, tables, room):
        return None
    start = _start_facing(rng, a, xy, room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables[1:]):
        return None
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"], bimanual=True,
                source_table=a["name"], target_table=b["name"])
    instruction = (f"Lift the wide {colour_name(colour)} box with both hands, carry it to the other table and set "
                   f"it down on the teal mat.")
    return _world(task, seed, room, tables, mats, [box], start, goal, instruction,
                  _walkers(rng, spec, room, tables, [start[0], *stands]))


def bimanual_inspire(task, seed, spec, rng, room):
    """Two objects, one per hand: both Inspire hands pick, carry together, place on one long teal mat."""
    tables = _transfer_layout(rng, spec, room, n_extra=(0, 1), gap=(2.2, 4.2),
                              sizes=((float(rng.uniform(1.1, 1.3)), .7), (float(rng.uniform(1.1, 1.3)), .7)))
    if tables is None:
        return None
    a, b = tables[:2]
    picks = rng.permutation(len(spec["colors"]))[:2]
    centre = float(rng.uniform(-.06, .06))
    spread = float(rng.uniform(.20, .23))
    # Local +x is the robot's right when it faces the table.
    right = _object(rng, "target_object", a, centre + spread, P.EDGE, spec["colors"][picks[0]])
    left = _object(rng, "target_object2", a, centre - spread, P.EDGE, spec["colors"][picks[1]])
    mat_half = (.36, .14, .002)
    mats = [_mat("target_mat", b, P._surface_point(b, float(rng.uniform(-.06, .06)), P.EDGE + .02), TEAL, mat_half)]
    middle = P._surface_point(a, centre, P.EDGE)
    stands = [_stand(a, middle), _stand(b, mats[0]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands) or not _clear_path(*stands, tables, room):
        return None
    start = _start_facing(rng, a, middle, room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables[1:]):
        return None
    goal = dict(kind="sort", pairs=[["target_object", "target_mat"], ["target_object2", "target_mat"]],
                bimanual=True, source_table=a["name"], target_table=b["name"])
    instruction = (f"Pick up the {_what(right)} with the right hand and the {_what(left)} with the left hand, carry "
                   f"both to the other table and place them upright on the teal mat.")
    return _world(task, seed, room, tables, mats, [right, left], start, goal, instruction,
                  _walkers(rng, spec, room, tables, [start[0], *stands]))


def shelf_height(task, seed, spec, rng, room):
    """Source and destination shelves at different heights in 0.72-0.96 m (at least 0.12 m apart)."""
    low, high = float(rng.uniform(.72, .80)), float(rng.uniform(.88, .96))
    tops = (low, high) if rng.random() < .5 else (high, low)
    sizes = tuple((float(rng.uniform(.9, 1.2)), float(rng.uniform(.5, .6))) for _ in range(2))
    tables = _transfer_layout(rng, spec, room, n_extra=(0, 2), sizes=sizes, tops=tops)
    if tables is None:
        return None
    a, b = tables[:2]
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", a, float(rng.uniform(-.15, .05)), P.EDGE, colour)
    mats = [_mat("target_mat", b, P._surface_point(b, float(rng.uniform(-.15, .15)), P.EDGE), TEAL)]
    stands = [_stand(a, target["pos"][:2]), _stand(b, mats[0]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands) or not _clear_path(*stands, tables, room):
        return None
    start = _start_facing(rng, a, target["pos"][:2], room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables[1:]):
        return None
    objects = [target] + _clutter(rng, spec, tables, [target["pos"][:2], mats[0]["pos"][:2]], int(rng.integers(1, 3)))
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"],
                source_table=a["name"], target_table=b["name"], heights=[a["top"], b["top"]])
    instruction = (f"Pick up the {_what(target)} from the {'high' if a['top'] > b['top'] else 'low'} shelf and "
                   f"place it upright on the teal mat on the {'low' if a['top'] > b['top'] else 'high'} shelf.")
    return _world(task, seed, room, tables, mats, objects, start, goal, instruction,
                  _walkers(rng, spec, room, tables, [start[0], *stands]))


def _obstacle(name, xy, yaw, kind, material):
    half = {"column": [.16, .16, .9], "crate": [.25, .2, .4], "cabinet": [.32, .2, .55]}[kind]
    return dict(name=name, pos=[float(xy[0]), float(xy[1]), half[2]], half=half, yaw=float(yaw), role="obstacle",
                material=material, kind=kind)


def obstacle_slalom(task, seed, spec, rng, room):
    """Start at one end of the room, the target table at the other, 3-5 staggered obstacles between."""
    L, W = room["L"], room["W"]
    y0 = float(rng.uniform(1.6, W - 1.6))
    start_xy = np.array([.9, y0])
    t = _table(rng, spec, "table0", (L - 1.05, float(np.clip(y0 + rng.uniform(-.8, .8), 1.4, W - 1.4))), 0.,
               size=(float(rng.uniform(.9, 1.1)), .65))
    _face_point(rng, t, (0., t["center"][1]))     # the working edge faces -x (the start)
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", t, float(rng.uniform(-.1, .1)), P.EDGE, colour)
    obstacles = []
    span = (start_xy[0] + 1.0, t["center"][0] - 1.35)
    n = min(int(rng.integers(3, 6)), int((span[1] - span[0]) / .65) + 1)
    if n < 3:
        return None
    flip = 1 if rng.random() < .5 else -1
    for i in range(n):
        x = span[0] + (span[1] - span[0]) * i / (n - 1) + float(rng.uniform(-.1, .1))
        # Alternate sides of the straight line from the start to the table: a slalom.
        line_y = y0 + (t["center"][1] - y0) * (x - start_xy[0]) / (t["center"][0] - start_xy[0])
        y = line_y + flip * (1 if i % 2 == 0 else -1) * float(rng.uniform(.1, .4))
        kind = ["column", "crate", "cabinet"][rng.integers(3)]
        obstacles.append(_obstacle(f"obstacle{i}", (x, float(np.clip(y, .5, W - .5))), float(rng.uniform(-.4, .4)),
                                   kind, room["table_material"]))
    for i, a in enumerate(obstacles):
        for b in obstacles[i + 1:]:
            if math.dist(a["pos"][:2], b["pos"][:2]) < .15 + math.hypot(*a["half"][:2]) + math.hypot(*b["half"][:2]):
                return None
    # The straight line is blocked (the task needs a detour) but a planner path exists (checked by the
    # 0.35 m-inflated grid the robot's planner uses, on the true layout).
    blocked = not _clear_path(start_xy, _stand(t, target["pos"][:2]), [t], room, .3, obstacles)
    if not blocked or not _grid_path(room, [t], obstacles, start_xy, _stand(t, target["pos"][:2])):
        return None
    start = (start_xy, float(rng.uniform(-.2, .2)))
    goal = dict(kind="fetch", object="target_object", source_table=t["name"], obstacles=[o["name"] for o in obstacles])
    instruction = (f"Walk around the obstacles to the table at the far end of the room and fetch the {_what(target)} "
                   f"(pick it up and hold it).")
    return _world(task, seed, room, [t], obstacles, [target], start, goal, instruction)


def search_and_fetch(task, seed, spec, rng, room):
    """The target's table lies 60-140 degrees off the start heading, partly behind an occluding panel."""
    L, W = room["L"], room["W"]
    start_xy = np.array([float(rng.uniform(2.2, L - 2.2)), float(rng.uniform(2.0, W - 2.0))])
    yaw0 = float(rng.uniform(-math.pi, math.pi))
    side = 1. if rng.random() < .5 else -1.
    off = side * math.radians(float(rng.uniform(70., 130.)))
    dist = float(rng.uniform(2.0, 2.8))
    centre = start_xy + dist * np.array([math.cos(yaw0 + off), math.sin(yaw0 + off)])
    t = _table(rng, spec, "table0", centre, 0.)
    _face_point(rng, t, start_xy)
    if not _fits(t, room, .55):
        return None
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", t, float(rng.uniform(-.12, .12)), P.EDGE, colour)
    # A distractor table in the initial view, without the target.
    d_centre = start_xy + float(rng.uniform(1.8, 2.4)) * np.array([math.cos(yaw0), math.sin(yaw0)])
    d = _table(rng, spec, "table1", d_centre, 0.)
    _face_point(rng, d, start_xy)
    tables = [t, d]
    if not _fits(d, room, .55) or not _apart(tables, .8):
        return None
    # Occluding panel across the straight line, half-way to the target table and shifted to one side: it
    # hides the target from the start and blocks the direct path (the robot walks around it).
    mid = (start_xy + np.asarray(t["center"])) / 2
    normal = np.array([-math.sin(yaw0 + off), math.cos(yaw0 + off)])
    panel_xy = mid + normal * float(rng.uniform(.15, .35)) * (1 if rng.random() < .5 else -1)
    panel = dict(name="occluder", pos=[float(panel_xy[0]), float(panel_xy[1]), .8], half=[.6, .04, .8],
                 yaw=float(yaw0 + off + math.pi / 2), role="obstacle", material=room["table_material"], kind="panel")
    if not _inside(panel_xy, room, .7) or any(P._table_distance(panel_xy, x) < .5 for x in tables):
        return None
    stand = _stand(t, target["pos"][:2])
    if not _inside(stand, room, .5) or not _grid_path(room, tables, [panel], start_xy, stand):
        return None
    others = [c for c in spec["colors"] if tuple(c) != tuple(colour)]
    objects = [target] + _clutter(rng, spec, [d], [], int(rng.integers(1, 3)), colours=others)
    goal = dict(kind="fetch", object="target_object", source_table=t["name"], off_axis_deg=math.degrees(off))
    instruction = f"Find the {_what(target)} somewhere in the room and fetch it (pick it up and hold it)."
    return _world(task, seed, room, tables, [panel], objects, (start_xy, yaw0), goal, instruction)


def doorway_fetch(task, seed, spec, rng, room):
    """A partition wall with a 0.95-1.15 m doorway splits the room; fetch the target from the far zone and
    place it on the teal mat in the start zone."""
    L, W, H = room["L"], room["W"], room["H"]
    x_wall = float(rng.uniform(.45, .55)) * L
    door_w = float(rng.uniform(.95, 1.15))
    door_y = float(rng.uniform(1.2 + door_w / 2, W - 1.2 - door_w / 2))
    thick = .06
    statics = [
        dict(name="partition_a", pos=[x_wall, (door_y - door_w / 2) / 2, H / 2],
             half=[thick, (door_y - door_w / 2) / 2, H / 2], role="wall", material=room["wall"]),
        dict(name="partition_b", pos=[x_wall, (door_y + door_w / 2 + W) / 2, H / 2],
             half=[thick, (W - door_y - door_w / 2) / 2, H / 2], role="wall", material=room["wall"])]
    home = _table(rng, spec, "table0", (float(rng.uniform(1.3, x_wall - 1.4)), float(rng.uniform(1.4, W - 1.4))), 0.)
    far = _table(rng, spec, "table1", (float(rng.uniform(x_wall + 1.5, L - 1.2)), float(rng.uniform(1.4, W - 1.4))), 0.)
    for t in (home, far):
        if not _fits(t, room, .55) or abs(t["center"][0] - x_wall) < math.hypot(*t["size"]) / 2 + .7:
            return None
    door = np.array([x_wall, door_y])
    _face_point(rng, home, door + [-1.2, 0.])
    _face_point(rng, far, door + [1.2, 0.])
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", far, float(rng.uniform(-.12, .12)), P.EDGE, colour)
    mats = [_mat("target_mat", home, P._surface_point(home, float(rng.uniform(-.12, .12)), P.EDGE), TEAL)]
    start_xy = np.array([float(rng.uniform(.8, x_wall - .8)), float(rng.uniform(.8, W - .8))])
    tables = [home, far]
    if any(P._table_distance(start_xy, t) < .7 for t in tables):
        return None
    walls = statics
    stands = [_stand(far, target["pos"][:2]), _stand(home, mats[0]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands):
        return None
    if not (_grid_path(room, tables, walls, start_xy, stands[0]) and _grid_path(room, tables, walls, stands[0], stands[1])):
        return None
    yaw = float(math.atan2(door_y - start_xy[1], x_wall - start_xy[0]) + rng.uniform(-.6, .6))
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"],
                source_table=far["name"], target_table=home["name"], door=[x_wall, door_y, door_w])
    instruction = (f"Go through the doorway into the other room, fetch the {_what(target)} and bring it back: "
                   f"place it upright on the teal mat on the table in this room.")
    return _world(task, seed, room, tables, statics + mats, [target], (start_xy, yaw), goal, instruction)


def moving_target(task, seed, spec, rng, room):
    """Room transfer; while the robot carries, the destination pad slides 0.35-0.55 m along its table."""
    sizes = ((float(rng.uniform(.9, 1.3)), float(rng.uniform(.6, .75))), (float(rng.uniform(1.6, 1.8)), .7))
    tables = _transfer_layout(rng, spec, room, n_extra=(0, 2), gap=(2.8, 5.0), sizes=sizes)
    if tables is None:
        return None
    a, b = tables[:2]
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", a, float(rng.uniform(-.15, .05)), P.EDGE, colour)
    shift = float(rng.uniform(.35, .55)) * (1 if rng.random() < .5 else -1)
    along = -shift / 2 + float(rng.uniform(-.05, .05))
    if abs(along) + abs(shift) / 2 > b["size"][0] / 2 - .22:
        return None
    pad_xy = P._surface_point(b, along, P.EDGE)
    end_xy = P._surface_point(b, along + shift, P.EDGE)
    pad = dict(name="target_mat", kind="pad", joint=dict(type="kinematic"), role="mat", colour="teal",
               pos=[float(pad_xy[0]), float(pad_xy[1]), b["top"] + P.MAT[2]], yaw=b["yaw"], table=b["name"],
               parts=[dict(pos=[0., 0., 0.], half=list(P.MAT), look="silicone", color=TEAL)])
    stands = [_stand(a, target["pos"][:2]), _stand(b, pad_xy), _stand(b, end_xy)]
    if not all(_inside(s, room, .5) for s in stands) or not _clear_path(stands[0], stands[1], tables, room):
        return None
    start = _start_facing(rng, a, target["pos"][:2], room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables[1:]):
        return None
    # Mid-carry: once the robot has carried the object 1.0 m from where it lifted it.
    event = dict(kind="shift", prop="target_mat", trigger=dict(away=1.0),
                 delta=[float(end_xy[0] - pad_xy[0]), float(end_xy[1] - pad_xy[1])], duration_s=1.6, delay_s=0.)
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=pad["pos"], moving_mat=True,
                shift_m=abs(shift), source_table=a["name"], target_table=b["name"])
    instruction = (f"Pick up the {_what(target)}, carry it to the other table and place it upright on the teal pad "
                   f"(the pad may move).")
    objects = [target] + _clutter(rng, spec, [a], [target["pos"][:2]], int(rng.integers(0, 2)))
    return _world(task, seed, room, tables, [], objects, start, goal, instruction,
                  _walkers(rng, spec, room, tables, [start[0], *stands]), props=[pad], events=[event])


def dynamic_obstacle(task, seed, spec, rng, room):
    """Room transfer; mid-carry a pedestrian crosses the corridor at walking speed."""
    tables = _transfer_layout(rng, spec, room, n_extra=(0, 1), gap=(3.4, 5.4))
    if tables is None:
        return None
    a, b = tables[:2]
    colour = spec["colors"][rng.integers(len(spec["colors"]))]
    target = _object(rng, "target_object", a, float(rng.uniform(-.15, .05)), P.EDGE, colour)
    mats = [_mat("target_mat", b, P._surface_point(b, float(rng.uniform(-.15, .15)), P.EDGE), TEAL)]
    stands = [_stand(a, target["pos"][:2]), _stand(b, mats[0]["pos"][:2])]
    if not all(_inside(s, room, .5) for s in stands) or not _clear_path(*stands, tables, room):
        return None
    u = (stands[1] - stands[0]) / np.linalg.norm(stands[1] - stands[0])
    n = np.array([-u[1], u[0]]) * (1 if rng.random() < .5 else -1)
    # The crossing lies late on the carry, 0.6-0.75 m before the place stance (at most 40 % of the way):
    # the robot starts the carry walk next to the pick stance, so a mid-way crossing was only ~1.1 m ahead
    # when it began walking and the pedestrian reached the corridor together with the robot.
    span = float(np.linalg.norm(stands[1] - stands[0]))
    cross = stands[1] - u * min(float(rng.uniform(.6, .75)), .4 * span)
    reach = 1.7
    # The pedestrian waits 1.2 m to the side of the corridor and walks 1.7 m past it.
    path = [(cross - n * 1.2).tolist(), (cross + n * reach).tolist()]
    if not all(_inside(p, room, .35) for p in path) or any(
            P._table_distance(p, t) < .45 for p in P._densify(path + path[::-1]) for t in tables):
        return None
    start = _start_facing(rng, a, target["pos"][:2], room)
    if not _inside(start[0], room, .5) or any(P._table_distance(start[0], t) < .6 for t in tables[1:]):
        return None
    walker = dict(name="crosser", path=path, speed=float(rng.uniform(.7, 1.0)), phase=0., once=True,
                  height=float(rng.uniform(1.65, 1.85)), color=[float(v) for v in rng.uniform(.3, .8, 3)])
    event = dict(kind="cross", mannequin="crosser", trigger=dict(near=[float(v) for v in cross],
                                                                 radius=2.0, moving=True, toward=True,
                                                                 away=0.5))
    goal = dict(kind="place", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"], pedestrian="crosser",
                source_table=a["name"], target_table=b["name"])
    instruction = (f"Pick up the {_what(target)}, carry it across the room and place it upright on the teal mat on "
                   f"the other table. People may cross your path.")
    return _world(task, seed, room, tables, mats, [target], start, goal, instruction, [walker], events=[event])


def push_button(task, seed, spec, rng, room):
    """A console with a spring-loaded magenta push button; after the click, fetch the target to the mat."""
    L, W = room["L"], room["W"]
    t = _table(rng, spec, "table0", (float(rng.uniform(2., L - 2.)), float(rng.uniform(2., W - 2.))),
               float(rng.choice([0., math.pi / 2, math.pi, -math.pi / 2])))
    t["yaw"] += float(rng.uniform(-.12, .12))
    if not _fits(t, room):
        return None
    colours = [c for c in spec["colors"] if COLOUR_NAMES[tuple(c)] != "purple"]
    colour = colours[rng.integers(len(colours))]
    along = float(rng.uniform(-.15, .0))
    target = _object(rng, "target_object", t, along, P.EDGE, colour)
    mats = [_mat("target_mat", t, P._surface_point(t, along + .32, P.EDGE), TEAL)]
    # The console stands 1.3-1.8 m to the side of the table's working edge, facing the same way.
    R = P._heading(t["yaw"])
    side = 1. if rng.random() < .5 else -1.
    c_xy = np.asarray(t["center"]) + R @ [side * (t["size"][0] / 2 + float(rng.uniform(1.0, 1.4))), -.05]
    c_yaw = t["yaw"]
    half = [.25, .15, float(rng.uniform(.46, .50))]
    console = dict(name="console", pos=[float(c_xy[0]), float(c_xy[1]), half[2]], half=half, yaw=float(c_yaw),
                   role="obstacle", material=room["table_material"], kind="console")
    if not _inside(c_xy, room, .7):
        return None
    # Button on the console's front (local -y) face, its axis along local +y (pressed toward the console).
    height = float(rng.uniform(.96, 1.02))
    front = np.asarray(c_xy) + R @ [float(rng.uniform(-.08, .08)), -half[1]]
    cap = .02
    button = dict(name="button", kind="button", role="button", colour="magenta",
                  pos=[float(front[0]), float(front[1]), height], yaw=float(c_yaw),
                  joint=dict(type="prismatic", axis_local=[0., 1., 0.], lower=0., upper=BUTTON_TRAVEL, stiffness=400.,
                             damping=4., click=BUTTON_CLICK),
                  mass=.05,
                  # The cap rests 14 mm in front of the console face; full travel leaves 2 mm. The dark bezel
                  # is drawn only (it moves with the cap, which hides the gap).
                  parts=[dict(pos=[0., -.014 - cap / 2, 0.], half=[.03, cap / 2, .03], color=MAGENTA, look="marker"),
                         dict(pos=[0., -.007, 0.], half=[.022, .007, .022], color=[.2, .2, .22], look="marker",
                              visual=True)])
    start = _start_facing(rng, dict(yaw=c_yaw), front, room, back=(1.1, 1.4))
    if not _inside(start[0], room, .5) or P._table_distance(start[0], t) < .6:
        return None
    stand = _stand(t, target["pos"][:2])
    if not _inside(stand, room, .5) or _box_distance(stand, console) < .45:
        return None
    goal = dict(kind="button_fetch", object="target_object", mat="target_mat", mat_xyz=mats[0]["pos"],
                button="button", source_table=t["name"], target_table=t["name"])
    instruction = (f"Press the magenta button on the console until it clicks, then pick up the {_what(target)} and "
                   f"place it upright on the teal mat on the table.")
    return _world(task, seed, room, [t], [console] + mats, [target], start, goal, instruction, props=[button])


def drawer_pick(task, seed, spec, rng, room):
    """A cabinet whose top carries a sliding drawer tray (prismatic, damped) pushed back out of reach; pull it
    open by its lime handle, then pick the object standing in the tray."""
    L, W = room["L"], room["W"]
    yaw = float(rng.choice([0., math.pi / 2, math.pi, -math.pi / 2]) + rng.uniform(-.12, .12))
    c_xy = np.array([float(rng.uniform(1.8, L - 1.8)), float(rng.uniform(1.8, W - 1.8))])
    top = float(rng.uniform(.72, .80))
    size = (.8, .8)
    cab = dict(name="cabinet", center=[float(c_xy[0]), float(c_xy[1])], yaw=yaw, size=list(size), top=top)
    R = P._heading(yaw)
    carcass = dict(name="cabinet_body", pos=[float(c_xy[0]), float(c_xy[1]), top / 2], half=[size[0] / 2, size[1] / 2, top / 2],
                   yaw=yaw, role="table_top", material=room["table_material"])
    tray_half = [.30, .23, .0075]
    lip = .02
    back0 = .12                                   # tray front this far behind the cabinet's front edge, closed
    tray_centre = c_xy + R @ [0., -size[1] / 2 + back0 + tray_half[1]]
    z0 = top + tray_half[2] + .003            # 3 mm clear of the cabinet top: the slide carries the tray
    parts = [dict(pos=[0., 0., 0.], half=tray_half, look="table"),
             dict(pos=[0., -tray_half[1] + .008, lip / 2 + tray_half[2]], half=[tray_half[0], .008, lip / 2], look="table"),
             dict(pos=[0., tray_half[1] - .008, lip / 2 + tray_half[2]], half=[tray_half[0], .008, lip / 2], look="table"),
             dict(pos=[-tray_half[0] + .008, 0., lip / 2 + tray_half[2]], half=[.008, tray_half[1], lip / 2], look="table"),
             dict(pos=[tray_half[0] - .008, 0., lip / 2 + tray_half[2]], half=[.008, tray_half[1], lip / 2], look="table"),
             # Lime vertical handle bar on two standoffs, 4.5 cm in front of the front lip: room for the fingers
             # to wrap behind it between the standoffs (12 cm apart).
             dict(pos=[0., -tray_half[1] - .045, .09], half=[.012, .012, .07], color=LIME, look="marker",
                  shape="cylinder"),
             dict(pos=[0., -tray_half[1] - .022, .022], half=[.008, .022, .008], color=[.25, .25, .27], look="marker"),
             dict(pos=[0., -tray_half[1] - .022, .158], half=[.008, .022, .008], color=[.25, .25, .27], look="marker")]
    tray = dict(name="drawer", kind="drawer", role="drawer", colour="lime",
                pos=[float(tray_centre[0]), float(tray_centre[1]), z0], yaw=yaw, mass=2.0,
                joint=dict(type="prismatic", axis_local=[0., -1., 0.], lower=0., upper=TRAY_PULL + .02, stiffness=0.,
                           damping=12., friction=1.), parts=parts)
    colours = [c for c in spec["colors"] if COLOUR_NAMES[tuple(c)] != "yellow"]
    colour = colours[rng.integers(len(colours))]
    kind = "cylinder" if rng.random() < .5 else "block"
    # On the robot's right half of the tray (local +x): the right-hand pick needs no sidestep after the pull.
    obj_local = np.array([float(rng.uniform(.08, .12)), -tray_half[1] + .13])
    xy = tray_centre + R @ obj_local
    obj = dict(name="target_object", kind=kind, **P.TARGETS[kind], color=list(colour), mass=float(rng.uniform(.2, .35)),
               table="drawer", pos=[float(xy[0]), float(xy[1]), z0 + tray_half[2] + P.TARGETS[kind]["half"][2] + .0005],
               yaw=float(yaw + (rng.uniform(-.3, .3) if kind == "block" else 0.)))
    obj["half"] = list(obj["half"])
    handle = tray_centre + R @ [0., -tray_half[1] - .045]
    start = _start_facing(rng, cab, handle, room, back=(1.1, 1.4))
    if not _inside(start[0], room, .5):
        return None
    goal = dict(kind="drawer_fetch", object="target_object", drawer="drawer", open_m=.20, source_table="drawer")
    instruction = (f"Pull the drawer open by its lime handle, then pick up the {_what(obj)} from the drawer and "
                   f"hold it.")
    world = _world(task, seed, room, [], [carcass], [obj], start, goal, instruction, props=[tray])
    world["tables"] = [cab]          # the cabinet top is the working surface the robot faces
    return world


def _grid_path(room, tables, boxes, a, b, inflate=.35, cell=.1):
    """Is there a path for a disc of radius ``inflate`` from a to b on a 0.1 m grid (generation-time check)?"""
    nx, ny = int(room["L"] / cell) + 1, int(room["W"] / cell) + 1
    xs, ys = np.meshgrid((np.arange(nx) + .5) * cell, (np.arange(ny) + .5) * cell, indexing="ij")
    pts = np.stack([xs, ys], -1).reshape(-1, 2)
    free = (pts[:, 0] > inflate) & (pts[:, 0] < room["L"] - inflate) & (pts[:, 1] > inflate) & (pts[:, 1] < room["W"] - inflate)
    for t in tables:
        free &= np.array([P._table_distance(p, t) > inflate for p in pts])
    for box in boxes:
        free &= np.array([_box_distance(p, box) > inflate for p in pts])
    free = free.reshape(nx, ny)
    start = tuple(np.clip((np.asarray(a) / cell).astype(int), 0, [nx - 1, ny - 1]))
    end = tuple(np.clip((np.asarray(b) / cell).astype(int), 0, [nx - 1, ny - 1]))
    free[start] = free[end] = True
    seen, stack = {start}, [start]
    while stack:
        i, j = stack.pop()
        if (i, j) == end:
            return True
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            k = (i + di, j + dj)
            if 0 <= k[0] < nx and 0 <= k[1] < ny and free[k] and k not in seen:
                seen.add(k)
                stack.append(k)
    return False


GENERATORS = {
    "locomanip_multi_table": multi_table,
    "locomanip_clutter_pick": clutter_pick,
    "locomanip_bimanual_box": bimanual_box,
    "locomanip_bimanual_inspire": bimanual_inspire,
    "locomanip_shelf_height": shelf_height,
    "visnav_obstacle_slalom": obstacle_slalom,
    "visnav_search_and_fetch": search_and_fetch,
    "visnav_doorway_fetch": doorway_fetch,
    "async_moving_target": moving_target,
    "async_dynamic_obstacle": dynamic_obstacle,
    "push_button_then_fetch": push_button,
    "drawer_open_pick": drawer_pick,
}


def draw(task, seed, split, spec, rng):
    room = _room(rng, spec, split)
    return GENERATORS[task](task, seed, spec, rng, room)
