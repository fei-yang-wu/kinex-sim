"""Perception-driven task programs: look with the head camera, pick, find the mat, place.

Every goal comes from onboard sensing (perception.py: head RGB-D, camera FK,
odometry) and every reflex from proprioception and the hand's normal-force
tactile packet. The instruction names the object's colour and shape. Nothing
here reads a simulator object pose.
"""
import numpy as np

from . import manipulation as M
from . import motion
from . import perception as P

SCAN_STEP = np.radians(55.)      # turn between looks while searching
SCAN_LOOKS = 7
EXPLORE_M = 1.4                  # stand-off from a table top explored for the mat
NEAR_M = 1.6                     # a mat farther than this is re-seen from closer before the place


def words(instruction):
    text = instruction.lower().replace(",", " ").replace(".", " ").split()
    colour = next((c for c in P.COLOURS if c in text and c != "teal"), None)
    shape = "cylinder" if "cylinder" in text else "block"
    return colour, shape


class Sense:
    """Head-camera frames for a program, rendered on request (no simulated time passes)."""

    def __init__(self, sim):
        self.sim = sim

    def frame(self, camera="camera_head"):
        rgb, depth = self.sim.sensor_frame(camera, steps=4)
        k = self.sim.renderer.intrinsics(camera)
        T = self.sim.renderer.onboard_pose(self.sim.episode, camera)
        return P.Frame(rgb, depth, k["fx"], k["fy"], k["cx"], k["cy"], T)


def _scan(ctx, sense, find, looks=SCAN_LOOKS):
    """Look; if nothing is found, turn by SCAN_STEP (alternating sides around the start heading) and look
    again."""
    start = ctx.env.pose()[3]
    order = [0] + [s * k for k in range(1, looks) for s in (1, -1)]
    for k in order[:looks]:
        if k:
            M.face_to(ctx, start + k * SCAN_STEP, tolerance=.08, tries=2)
        result = find(sense.frame())
        if result is not None:
            return result
    return None


def _object(colour, shape):
    def find(frame):
        found = P.objects(frame, colour, shape)
        return (found[0], frame) if found else None
    return find


def _mat(frame, colour="teal"):
    m = P.mat(frame, colour)
    return (m, frame) if m is not None else None


def _mat_of(colour):
    return lambda frame: _mat(frame, colour)


def _explore(ctx, sense, tops, source, log, tries=2, colour="teal", detector=None):
    """A far mat covers only a pixel row or two: walk to within EXPLORE_M of each other table top seen while
    scanning (nearest first, the source table excluded) and look again."""
    here = ctx.env.pose()[:2]
    places = []
    for centre, _ in tops:
        xy = np.asarray(centre[:2])
        if np.linalg.norm(xy - np.asarray(source[:2])) < 1. or any(np.linalg.norm(xy - p) < .8 for p in places):
            continue
        places.append(xy)
    places.sort(key=lambda xy: np.linalg.norm(xy - here))
    for xy in places[:tries]:
        ctx.set_phase("explore")
        offset = xy - ctx.env.pose()[:2]
        distance = float(np.linalg.norm(offset))
        log.append({"explore": xy.tolist()})
        if distance > EXPLORE_M + .2:
            M.walk_to(ctx, xy - offset / distance * EXPLORE_M, float(np.arctan2(offset[1], offset[0])), stop=.15)
        else:
            M.face_to(ctx, float(np.arctan2(offset[1], offset[0])), tolerance=.08, tries=2)
        seen = _scan(ctx, sense, detector or _mat_of(colour), looks=3)
        if seen is not None:
            return seen
    return None


def _face(ctx, frame, point):
    return P.support_face(frame, point, M.bearing(ctx, point))


def execute(ctx, sense, instruction, log=None):
    """The full task: pick the instructed object and set it upright on the teal mat."""
    colour, shape = words(instruction)
    return fetch_place(ctx, sense, colour, shape, "teal", log)


def fetch_place(ctx, sense, colour, shape, mat_colour="teal", log=None, seen=None, accept=.25, face_of=None,
                find=None, mat_face_of=None):
    """Find (or take ``seen``: (object, frame)), pick, find the mat of ``mat_colour``, place. ``face_of``:
    optional callable(object, frame) giving the reach heading; ``find``: optional object finder for the
    relook after a failed grasp."""
    log = log if log is not None else []
    if seen is None:
        ctx.set_phase("look")
        seen = _scan(ctx, sense, _object(colour, shape))
    if seen is None:
        return {"success": False, "message": f"no {colour} {shape} in view", "log": log}
    target, frame = seen
    mat = P.mat(frame, mat_colour)
    log.append({"look": {"object": target, "mat": mat}})
    face_of = face_of or (lambda o, f: _face(ctx, f, [*o["grasp"][:2], o["surface_z"]]))
    find = find or _object(colour, shape)
    face = face_of(target, frame)
    result = None
    for attempt in range(2):
        result = M.pick(ctx, target["grasp"], face=face, surface_z=target["surface_z"],
                        object_yaw=target["yaw"] if shape == "block" else None)
        log.append({"pick": {k: v for k, v in result.items() if k != "tactile"}})
        if result["success"]:
            break
        seen = _scan(ctx, sense, find, looks=3)
        if seen is None:
            break
        target, frame = seen
        log.append({"relook object": target})
        face = face_of(target, frame)
    if not result or not result["success"]:
        return {"success": False, "message": "grasp failed", "log": log}
    M.stow(ctx)
    ctx.set_phase("find mat")
    if mat is None:
        tops = []

        def find_mat(frame):
            tops.extend(P.tables(frame))
            return _mat(frame, mat_colour)
        seen = _scan(ctx, sense, find_mat)
        if seen is None:
            seen = _explore(ctx, sense, tops, target["grasp"], log, colour=mat_colour)
        if seen is None:
            return {"success": False, "message": "no mat in view", "log": log}
        mat, frame = seen
    mat_face = (mat_face_of or (lambda c, f: _face(ctx, f, c)))(mat["centre"], frame)
    log.append({"mat": mat, "face": mat_face})

    def relook():
        m = P.mat(sense.frame(), mat_colour)
        if m is None:
            return None
        log.append({"relook": m})
        return m["centre"]

    if np.linalg.norm(np.asarray(mat["centre"][:2]) - ctx.env.pose()[:2]) > NEAR_M:
        # Far: walk to 1.2 m from the mat, facing it, and look again before planning the place.
        ctx.set_phase("approach mat")
        point = np.asarray(mat["centre"][:2]) - M.heading(mat_face)[:2, 0] * 1.2
        M.walk_to(ctx, point, mat_face, stop=.15)
        seen = _scan(ctx, sense, _mat_of(mat_colour), looks=3)
        if seen is not None:
            mat, frame = seen
            mat_face = (mat_face_of or (lambda c, f: _face(ctx, f, c)))(mat["centre"], frame)
    def tilt(pocket):
        axis, pixels = P.held_axis(sense.frame(), colour, pocket)
        log.append({"held_axis": None if axis is None else axis.tolist(), "pixels": pixels})
        return axis

    placed = M.place(ctx, mat["centre"], face=mat_face, relook=relook, tilt=tilt, accept=accept)
    log.append({"place": placed})
    return {"success": bool(placed["success"]), "log": log}


def skill(ctx, sense, goal):
    """One execute_skill goal of the primitive kind (goals in world metres, as perception gives them)."""
    name = goal["skill"]
    ctx.set_phase(name)
    if name == "look":
        frame = sense.frame()
        return {"success": True, "objects": P.objects(frame, goal["colour"], goal.get("shape")),
                "mat": P.mat(frame)}
    if name == "pick":
        result = M.pick(ctx, goal["xyz"], face=goal.get("face"), surface_z=goal.get("surface_z"),
                        object_yaw=goal.get("object_yaw"))
        return {k: v for k, v in result.items() if k != "tactile"}
    if name == "place":
        return M.place(ctx, goal["xyz"], face=goal.get("face"))
    if name == "walk_to":
        M.walk_to(ctx, goal["xy"], goal.get("face", M.bearing(ctx, goal["xy"])))
        return {"success": True, "pose": ctx.env.pose().tolist()}
    if name == "turn_to":
        ok = M.face_to(ctx, float(goal["yaw"]))
        return {"success": bool(ok), "pose": ctx.env.pose().tolist()}
    if name == "stand":
        motion.stand_hold(ctx, float(goal.get("seconds", 1.)))
        return {"success": True}
    raise ValueError(f"unknown skill {name}")
