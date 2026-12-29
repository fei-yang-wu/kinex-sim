"""Seeded procedural indoor worlds: the same (task, seed) always gives the same world.

Splits. Seeds 0-99 are the development split, seeds 1000-1099 the unseen
evaluation split. The evaluation split draws from held-out ranges and sets:
room size, vMaterials 2 floor and wall materials, lighting colour
temperature and intensity, furniture and clutter combinations, table heights,
object colours, and mannequin routes. Nothing the evaluation split draws is
in the development split's support (`SPLITS`).

A world is plain data (JSON-serialisable): `physics.Episode` turns it into
Newton shapes and bodies, `render.Stage` into an OpenUSD stage. Every
mannequin walks a closed route at constant speed (`physics.mannequin_pose`),
so its position is a function of time alone.
"""
import math

import numpy as np

TASKS = ("pick_place_local", "locomanip_room_transfer",          # Wave 1: keep first (RNG key = index)
         "locomanip_multi_table", "locomanip_clutter_pick", "locomanip_bimanual_box", "locomanip_bimanual_inspire",
         "locomanip_shelf_height", "visnav_obstacle_slalom", "visnav_search_and_fetch", "visnav_doorway_fetch",
         "async_moving_target", "async_dynamic_obstacle", "push_button_then_fetch", "drawer_open_pick")
TABLE_TOP = .04            # table top thickness
LEG = .03                  # half width of a table leg
WALL = .10                 # wall thickness
EDGE = .15                 # object and mat centre from the near table edge
STANDOFF = .40             # pelvis to object along the heading at the grasp
CLEAR = .65                # free space around a table for walking
MAT = (.16, .16, .002)     # target mat half extents

V = "vMaterials_2"
SPLITS = {
    "dev": dict(
        seeds=range(0, 100), room=((6.5, 8.2), (5.0, 6.2), (2.7, 2.95)), table_top=(.72, .84),
        floors=[("Wood/Wood_Tiles_Oak_Mountain.mdl", "Wood_Tiles_Oak_Mountain"),
                ("Wood/Wood_Tiles_Ash.mdl", "Wood_Tiles_Ash"),
                ("Wood/Laminate_Oak.mdl", "Laminate_Oak"),
                ("Concrete/Concrete_Polished.mdl", "Concrete_Polished_Matte")],
        walls=[("Plaster/Plaster_Wall.mdl", "Plaster_Wall"),
               ("Paint/Paint_Eggshell.mdl", "Paint_Eggshell"),
               ("Concrete/Concrete_Wall_Even.mdl", "Concrete_Wall_Even")],
        tables=[("Wood/Wood_Tiles_Walnut.mdl", "Wood_Tiles_Walnut"),
                ("Wood/Wood_Tiles_Beech.mdl", "Wood_Tiles_Beech")],
        kelvin=(4800., 6000.), sun=(1800., 2800.), clutter=("box", "cylinder"),
        colors=[(.86, .22, .16), (.95, .55, .10), (.20, .45, .85)], mannequins=(0, 1)),
    "eval": dict(
        seeds=range(1000, 1100), room=((8.4, 9.6), (6.3, 7.2), (2.95, 3.2)), table_top=(.84, .92),
        floors=[("Stone/Terrazzo.mdl", "Terrazzo_Dry_Matt"),
                ("Wood/Wood_Tiles_Pine.mdl", "Wood_Tiles_Pine_Chevron"),
                ("Ceramic/Ceramic_Tiles_Glazed_Square.mdl", "Ceramic_Tiles_Glazed_Square"),
                ("Carpet/Carpet_Woven.mdl", "Carpet_Woven")],
        walls=[("Plaster/Stucco.mdl", "Stucco"),
               ("Masonry/Facade_Brick_Grey.mdl", "Facade_Brick_Bright"),
               ("Paint/Chalk_Paint.mdl", "Chalk_Paint_Moonlight")],
        tables=[("Wood/Wood_Tiles_Poplar.mdl", "Wood_Tiles_Poplar"),
                ("Stone/Granite_Polished.mdl", "Granite_Polished")],
        kelvin=(3000., 4200.), sun=(3000., 4200.), clutter=("box", "cylinder", "tall_cylinder", "slab"),
        colors=[(.55, .20, .70), (.12, .62, .35), (.92, .80, .12)], mannequins=(1, 2)),
}
TARGETS = {"cylinder": dict(shape="cylinder", half=(.032, .032, .060)),
           "block": dict(shape="box", half=(.030, .026, .060))}
CLUTTER = {"box": dict(shape="box", half=(.045, .035, .04)), "cylinder": dict(shape="cylinder", half=(.04, .04, .05)),
           "tall_cylinder": dict(shape="cylinder", half=(.028, .028, .09)), "slab": dict(shape="box", half=(.07, .05, .015))}


def split_of(seed):
    for name, spec in SPLITS.items():
        if seed in spec["seeds"]:
            return name
    raise ValueError(f"seed {seed} is outside the dev (0-99) and unseen eval (1000-1099) splits")


def _heading(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _table(name, center, yaw, size, top, material):
    """A table as static boxes: top and four legs, in world coordinates."""
    sx, sy = size
    R = _heading(yaw)
    boxes = [dict(name=f"{name}_top", pos=[*center, top - TABLE_TOP / 2], half=[sx / 2, sy / 2, TABLE_TOP / 2],
                  yaw=yaw, role="table_top", material=material)]
    h = (top - TABLE_TOP) / 2
    for k, (i, j) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
        xy = np.asarray(center) + R @ [i * (sx / 2 - LEG - .02), j * (sy / 2 - LEG - .02)]
        boxes.append(dict(name=f"{name}_leg{k}", pos=[*xy, h], half=[LEG, LEG, h], yaw=yaw, role="table_leg",
                          material=material))
    return boxes


def _surface_point(table, along, depth):
    """World xy of a point on a table: `along` from the centre on its long axis, `depth` from its near edge."""
    R = _heading(table["yaw"])
    near = -table["size"][1] / 2 + depth
    return np.asarray(table["center"]) + R @ [along, near]


def generate(task, seed):
    if task not in TASKS:
        raise ValueError(f"unknown task {task}")
    split = split_of(seed)
    spec = SPLITS[split]
    rng = np.random.default_rng([7919, TASKS.index(task), seed])
    if task in TASKS[:2]:
        draw = _draw
    else:
        from .worlds import draw
    for attempt in range(400):
        world = draw(task, seed, split, spec, rng)
        if world is not None:
            world["attempts"] = attempt + 1
            return world
    raise RuntimeError(f"no valid layout for {task} seed {seed}")


def _draw(task, seed, split, spec, rng):
    (l0, l1), (w0, w1), (h0, h1) = spec["room"]
    L, W, H = float(rng.uniform(l0, l1)), float(rng.uniform(w0, w1)), float(rng.uniform(h0, h1))
    floor = spec["floors"][rng.integers(len(spec["floors"]))]
    wall = spec["walls"][rng.integers(len(spec["walls"]))]
    table_material = spec["tables"][rng.integers(len(spec["tables"]))]
    boxes = [
        dict(name="wall_south", pos=[L / 2, -WALL / 2, H / 2], half=[L / 2 + WALL, WALL / 2, H / 2], role="wall"),
        dict(name="wall_north", pos=[L / 2, W + WALL / 2, H / 2], half=[L / 2 + WALL, WALL / 2, H / 2], role="wall"),
        dict(name="wall_west", pos=[-WALL / 2, W / 2, H / 2], half=[WALL / 2, W / 2, H / 2], role="wall"),
        dict(name="wall_east", pos=[L + WALL / 2, W / 2, H / 2], half=[WALL / 2, W / 2, H / 2], role="wall"),
    ]
    for box in boxes:
        box["material"] = wall
    n_tables = int(rng.integers(1, 5))
    if task == "locomanip_room_transfer":
        n_tables = max(n_tables, 2)
    tables = []
    for i in range(n_tables):
        size = (float(rng.uniform(.9, 1.3)), float(rng.uniform(.6, .75)))
        top = float(rng.uniform(*spec["table_top"]))
        yaw = float(rng.choice([0., math.pi / 2, math.pi, -math.pi / 2]) + rng.uniform(-.15, .15))
        r = math.hypot(*size) / 2 + CLEAR
        center = [float(rng.uniform(r, L - r)), float(rng.uniform(r, W - r))]
        tables.append(dict(name=f"table{i}", center=center, yaw=yaw, size=size, top=top))
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            if math.dist(a["center"], b["center"]) < (math.hypot(*a["size"]) + math.hypot(*b["size"])) / 2 + 1.0:
                return None
    source = tables[0]
    target_table = tables[0] if task == "pick_place_local" else tables[1]
    if task == "locomanip_room_transfer":
        gap = math.dist(source["center"], target_table["center"])
        if not 2.4 <= gap <= 5.0:
            return None
        # The two working sides (each table's local -y edge) face each other across the room, so the
        # carry is one straight walk; a +-0.15 rad jitter keeps the layouts from being axis-aligned.
        for a, b in ((source, target_table), (target_table, source)):
            u = np.subtract(b["center"], a["center"]) / gap
            a["yaw"] = float(math.atan2(u[0], -u[1]) + rng.uniform(-.15, .15))
    kind = "cylinder" if rng.random() < .5 else "block"
    color = spec["colors"][rng.integers(len(spec["colors"]))]
    along = float(rng.uniform(-.15, .05))
    obj_xy = _surface_point(source, along, EDGE)
    if task == "pick_place_local":
        offset = float(rng.choice([-1, 1]) * rng.uniform(.28, .36))
        mat_xy = _surface_point(source, along + offset, EDGE)
        if abs(along + offset) > source["size"][0] / 2 - .2:
            return None
    else:
        mat_xy = _surface_point(target_table, float(rng.uniform(-.15, .15)), EDGE)
    target = dict(name="target_object", kind=kind, **TARGETS[kind], color=list(color),
                  mass=float(rng.uniform(.2, .4)), table=source["name"])
    target["pos"] = [*obj_xy, source["top"] + target["half"][2] + .0005]
    target["yaw"] = float(source["yaw"] + (rng.uniform(-.3, .3) if kind == "block" else 0.))
    mat = dict(name="target_mat", pos=[*mat_xy, target_table["top"] + MAT[2]], half=list(MAT),
               yaw=target_table["yaw"], role="mat", table=target_table["name"],
               material="silicone", color=[.04, .55, .62])
    # The robot starts facing the source table, 1.0-1.4 m from its near edge.
    R = _heading(source["yaw"])
    back = float(rng.uniform(1.0, 1.4))
    start_xy = obj_xy - R @ [0., back]
    start_yaw = float(source["yaw"] + math.pi / 2 + rng.uniform(-.25, .25))
    if not (.5 < start_xy[0] < L - .5 and .5 < start_xy[1] < W - .5):
        return None
    for t in tables[1:]:
        if math.dist(start_xy, t["center"]) < math.hypot(*t["size"]) / 2 + .6:
            return None
    # The carry corridor (pelvis stand-back points at both tables) clears every table by 0.4 m.
    if task == "locomanip_room_transfer":
        ends = [np.asarray(xy) - _heading(t["yaw"]) @ [0., STANDOFF + .25]
                for xy, t in ((obj_xy, source), (mat_xy, target_table))]
        for end in ends:
            if not (.5 < end[0] < L - .5 and .5 < end[1] < W - .5):
                return None
        n = int(math.dist(*ends) / .1) + 1
        if any(_table_distance(ends[0] + (ends[1] - ends[0]) * k / n, t) < .4 for k in range(n + 1) for t in tables):
            return None
    objects = [target]
    statics = boxes + [mat]
    for t in tables:
        statics += _table(t["name"], t["center"], t["yaw"], t["size"], t["top"], table_material)
    # Clutter on tables, clear of the target object and mat.
    for i in range(int(rng.integers(1, 4))):
        t = tables[rng.integers(len(tables))]
        c = CLUTTER[spec["clutter"][rng.integers(len(spec["clutter"]))]]
        xy = _surface_point(t, float(rng.uniform(-t["size"][0] / 2 + .12, t["size"][0] / 2 - .12)),
                            float(rng.uniform(.35, t["size"][1] - .1)))
        if min(math.dist(xy, obj_xy), math.dist(xy, mat_xy)) < .28:
            continue
        objects.append(dict(name=f"clutter{i}", kind="clutter", shape=c["shape"], half=list(c["half"]),
                            pos=[*xy, t["top"] + c["half"][2] + .0005], yaw=float(rng.uniform(-math.pi, math.pi)),
                            mass=float(rng.uniform(.3, .8)), color=[float(v) for v in rng.uniform(.1, .9, 3)],
                            table=t["name"]))
    # Mannequins walk rectangular loops clear of the tables, the start and the transfer corridor.
    corridor = [start_xy, obj_xy, mat_xy]
    mannequins = []
    for i in range(int(rng.integers(spec["mannequins"][0], spec["mannequins"][1] + 1))):
        for _ in range(30):
            cx, cy = float(rng.uniform(1., L - 1.)), float(rng.uniform(1., W - 1.))
            hx, hy = float(rng.uniform(.4, 1.2)), float(rng.uniform(.3, .8))
            path = [[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]]
            pts = _densify(path)
            if (all(.4 < p[0] < L - .4 and .4 < p[1] < W - .4 for p in pts)
                    and min(_segment_distance(p, corridor) for p in pts) > 1.1
                    and all(_table_distance(p, t) > .45 for p in pts for t in tables)):
                mannequins.append(dict(name=f"mannequin{i}", path=path, speed=float(rng.uniform(.5, 1.1)),
                                       phase=float(rng.uniform(0, 4)), height=float(rng.uniform(1.62, 1.86)),
                                       color=[float(v) for v in rng.uniform(.25, .8, 3)]))
                break
    light = dict(kelvin=float(rng.uniform(*spec["kelvin"])), sun_nits=float(rng.uniform(*spec["sun"])),
                 sun_azimuth=float(rng.uniform(-math.pi, math.pi)), ceiling_nits=float(rng.uniform(2600., 4200.)))
    return dict(task=task, seed=int(seed), split=split, room=dict(size=[L, W, H], floor=floor, wall=wall),
                tables=tables, static_boxes=statics, objects=objects, mannequins=mannequins, light=light,
                start=dict(xy=[float(v) for v in start_xy], yaw=start_yaw),
                goal=dict(object="target_object", mat="target_mat", mat_xyz=mat["pos"],
                          source_table=source["name"], target_table=target_table["name"]),
                instruction=_instruction(task, target, color))


def _instruction(task, target, color):
    names = {(.86, .22, .16): "red", (.95, .55, .10): "orange", (.20, .45, .85): "blue", (.55, .20, .70): "purple",
             (.12, .62, .35): "green", (.92, .80, .12): "yellow"}
    what = f"{names.get(tuple(color), 'coloured')} {'cylinder' if target['kind'] == 'cylinder' else 'block'}"
    if task == "pick_place_local":
        return f"Pick up the {what} with the right hand and place it upright on the teal mat on the same table."
    return f"Pick up the {what}, carry it across the room, and place it upright on the teal mat on the other table."


def _densify(path, step=.25):
    out = []
    for a, b in zip(path, path[1:] + path[:1]):
        n = max(1, int(math.dist(a, b) / step))
        out += [[a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n] for k in range(n)]
    return out


def _segment_distance(p, polyline):
    p = np.asarray(p)
    best = np.inf
    for a, b in zip(polyline, polyline[1:]):
        a, b = np.asarray(a), np.asarray(b)
        t = np.clip((p - a) @ (b - a) / max((b - a) @ (b - a), 1e-9), 0, 1)
        best = min(best, float(np.linalg.norm(p - a - t * (b - a))))
    return best


def _table_distance(p, table):
    local = _heading(table["yaw"]).T @ (np.asarray(p) - table["center"])
    d = np.abs(local) - np.asarray(table["size"]) / 2
    return float(np.linalg.norm(np.maximum(d, 0)) + min(max(d[0], d[1]), 0))
