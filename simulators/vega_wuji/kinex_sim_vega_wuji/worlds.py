"""The seven desk tasks and their seeded layouts (no heavy imports).

Each task draws one of its source clips (OakInk2 recordings retargeted to the Vega
and packed in the spectral38 bank) and perturbs the clip's scene with
``rng = np.random.default_rng(seed)``:

  dev          seeds 0..99       object offset up to 2.5 cm, the development
                                 tabletops (walnut, beech), 0-1 distractor
  unseen_eval  seeds 1000..1099  object offset up to 4 cm, unseen tabletops
                                 (poplar, granite, laminate oak, terrazzo),
                                 1-3 distractors

The offset moves the task object (a free object, or an articulated object's
kinematic base); static scene furniture stays. Distractors are simple props of
the physics pool placed on free table space, clear of the object and of the
demonstration's hand path. The layout is a pure function of (task, seed).
"""
import math

import numpy as np

from . import assets

SPLITS = {"dev": range(0, 100), "unseen_eval": range(1000, 1100)}

TASKS = {
    "press_button": dict(
        clips=("0b3d18_f002340_press_button", "1e9952_f000788_press_button"), kind="press",
        instruction="Press the button on the desk with one fingertip until it clicks, then let go."),
    "shake_container": dict(
        clips=("599af4_f000824_shake_lab_container", "751fb6_f012760_shake_lab_container"), kind="shake",
        instruction="Pick up the lab container, shake it, and set it down."),
    "cap_uncap": dict(
        clips=("7ed08a_f000388_uncap", "9e4618_f001132_cap"), kind="cap",
        instruction="Take the cap off the bottle, or put it back on, with both hands."),
    "push_drawer": dict(
        clips=("a2b162_f004520_push_in_drawer", "f05585_f002248_push_in_drawer"), kind="drawer",
        instruction="Push the open drawer closed."),
    "close_laptop": dict(
        clips=("4635d4_f000660_close_laptop_lid", "6c4203_f001120_close_laptop_lid"), kind="laptop",
        instruction="Close the laptop lid."),
    "place_inside": dict(
        clips=("592b80_f001296_place_inside", "f05585_f001372_place_inside"), kind="place",
        instruction="Pick up the object and place it inside the container."),
    "bimanual_rearrange": dict(
        clips=("b5fa37_f000904_rearrange", "c8c4e4_f000952_rearrange"), kind="rearrange",
        instruction="Rearrange the objects on the desk to their places."),
}
CATALOG = {name: "vega_wuji/" + name.replace("_", "-") for name in TASKS}
OFFSET_M = {"dev": 0.025, "unseen_eval": 0.04}
DISTRACTORS = {"dev": (0, 1), "unseen_eval": (1, 3)}
TABLE_FREE = ((-0.08, 0.52), (-0.80, 0.30))      # where distractors may stand (table top, env frame)


def split_of(seed):
    for name, seeds in SPLITS.items():
        if int(seed) in seeds:
            return name
    raise ValueError(f"seed {seed} is in no split: dev 0..99, unseen_eval 1000..1099")


def task_object(clip):
    """(slot body, articulation slot or None) of the clip's primary object."""
    scene = assets.scenes()["clips"][clip]
    art = scene["articulation"]
    return scene["primary"]["body"], (art["slot"] if art else None)


def generate(task, seed, hand_path=None, static_boxes=()):
    """The layout of (task, seed): clip, object offset, distractor poses, tabletop, articulation init.

    ``hand_path`` (N, 2) is the demonstration's palm path (xy) to keep distractors off, ``static_boxes``
    the scene furniture's xy boxes ((x0, x1), (y0, y1)) to keep them off as well."""
    spec = TASKS[task]
    split = split_of(seed)
    rng = np.random.default_rng(int(seed))
    clip = spec["clips"][int(rng.integers(len(spec["clips"])))]
    scene = assets.scenes()["clips"][clip]
    radius = OFFSET_M[split] * math.sqrt(float(rng.uniform()))
    angle = float(rng.uniform(-math.pi, math.pi))
    offset = [radius * math.cos(angle), radius * math.sin(angle), 0.]
    from . import render
    tops = render.DEV_TABLETOPS if split == "dev" else render.UNSEEN_TABLETOPS
    tabletop = int(tops[int(rng.integers(len(tops)))])
    lo, hi = DISTRACTORS[split]
    count = int(rng.integers(lo, hi + 1))
    primary = scene["slots"][scene["primary"]["slot"]]["root_pos"]
    keep = [np.asarray(primary[:2]) + offset[:2]]
    if scene["secondary"]:
        keep.append(np.asarray(scene["slots"][scene["secondary"]["slot"]]["root_pos"][:2]))
    distractors = []
    for _ in range(count):
        for _attempt in range(60):
            xy = np.array([rng.uniform(*TABLE_FREE[0]), rng.uniform(*TABLE_FREE[1])])
            if min(np.linalg.norm(xy - k) for k in keep) < 0.17:
                continue
            if hand_path is not None and len(hand_path) and np.min(np.linalg.norm(hand_path - xy, axis=1)) < 0.14:
                continue
            if any(b[0][0] - .06 < xy[0] < b[0][1] + .06 and b[1][0] - .06 < xy[1] < b[1][1] + .06
                   for b in static_boxes):
                continue
            distractors.append({"xy": xy.tolist(), "yaw": float(rng.uniform(-math.pi, math.pi))})
            keep.append(xy)
            break
    articulation = None
    if scene["articulation"]:
        articulation = {scene["articulation"]["slot"]: float(scene["articulation"]["init"])}
    return {"task": task, "seed": int(seed), "split": split, "clip": clip, "kind": spec["kind"],
            "instruction": spec["instruction"], "offset": offset, "tabletop": tabletop,
            "distractors": distractors, "articulation": articulation, "hands": list(scene["hands"]),
            "goal_static": bool(_split_goal(clip))}


def _split_goal(clip):
    """True when the clip's goal is fixed in the scene (place-inside, rearrange: the bank's ``split`` flag);
    otherwise the whole demonstration moves with the object."""
    z = np.load(assets.spectral38() / f"{clip}.npz")
    return bool(z["split"])


def static_boxes(clip):
    """xy boxes ((x0, x1), (y0, y1)) of the scene's static furniture (``/Scene/Stage/Static`` children)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(assets.scene_usd(clip)))
    cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
    root = stage.GetPrimAtPath("/Scene/Stage/Static")
    out = []
    for prim in (root.GetChildren() if root.IsValid() else ()):
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = r.GetMin(), r.GetMax()
        out.append(((float(lo[0]), float(hi[0])), (float(lo[1]), float(hi[1]))))
    return out
