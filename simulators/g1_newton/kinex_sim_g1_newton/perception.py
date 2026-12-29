"""Onboard visual perception from one RGB-D frame: hardware signals only.

Inputs are what the real G1 has: an 8-bit colour image and a registered
depth image (metres to the image plane) of an onboard camera, its pinhole
intrinsics, and the camera's world pose from the robot's own forward
kinematics and odometry. No simulator object pose, contact or label enters.

Geometry first, colour second:

  1. Surface normals from depth. Horizontal pixels at table height that form
     large regions are table tops.
  2. Pixels standing 0.5-25 cm above an adjacent table top form object
     clusters.
  3. Each cluster's median hue names its colour (nearest palette hue, taken
     after the AgX display transform). Teal table-top pixels form the mat.

Hue is used because it survives the scene's lighting: a warm 3000 K or a cool
6000 K room shifts hue far less than it shifts chromaticity, and no
automatic white balance is assumed.

  objects(frame, colour, shape)  -> [{grasp, top, surface_z, height_m, yaw, pixels, hue_deg}]
  mat(frame)                     -> {centre, yaw, pixels} or None
  support_face(frame, point, approach) -> heading facing the table edge at point
"""
import numpy as np
from scipy import ndimage

# The instruction's colour words and their sRGB albedos (procedural.SPLITS colours, the mat's teal).
COLOURS = {"red": (.86, .22, .16), "orange": (.95, .55, .10), "blue": (.20, .45, .85), "purple": (.55, .20, .70),
           "green": (.12, .62, .35), "yellow": (.92, .80, .12), "teal": (.04, .55, .62)}
# Marker colours a program may be told to look for (mats, a drawer handle, a button cap). They are not object
# colours: `name_hue` names objects from COLOURS only, so a purple object under warm light is never "magenta".
MARKERS = {"magenta": (.85, .12, .55), "lime": (.55, .85, .10)}
SHAPES = {"block": .12, "cylinder": .12}   # the target's height (m); clutter is 0.03-0.18 m tall
TABLE_Z = (.5, 1.2)                        # table-top heights the robot works at
# Nearest palette hue, at most this far: warm eval lighting turns purple 15-40 degrees toward magenta.
HUE_TOL_DEG, MIN_SATURATION, MIN_PIXELS = 45., .25, 20
# The mat is the one thin saturated patch lying on a table top, so geometry separates it from objects and a
# wide hue window is safe: under warm evaluation light at 2.8 m its hue was measured at 160 degrees (25 off
# the palette's teal).
MAT_HUE_TOL_DEG, MAT_RISE_M = 35., .015
MAT_TABLE_SPAN_M, MAT_FRACTION = .45, .8   # the table top around a mat: at least this wide; mat share at most


class Frame:
    """One RGB-D frame with its camera model and pose (camera-to-world, MuJoCo/USD camera axes:
    x right, y up, looking along -z)."""

    def __init__(self, rgb, depth, fx, fy, cx, cy, T):
        self.rgb, self.depth = np.asarray(rgb), np.asarray(depth, float)
        self.fx, self.fy, self.cx, self.cy, self.T = fx, fy, cx, cy, np.asarray(T, float)
        h, w = self.depth.shape
        v, u = np.mgrid[0:h, 0:w]
        d = np.where(np.isfinite(self.depth) & (self.depth > .05), self.depth, np.nan)
        cam = np.stack([(u + .5 - cx) / fx * d, -(v + .5 - cy) / fy * d, -d], -1)
        self.points = cam @ self.T[:3, :3].T + self.T[:3, 3]   # world xyz per pixel (nan without depth)
        self.valid = np.isfinite(d)
        # Normals from neighbouring points (central differences); nz near 1 is a horizontal surface.
        dx = np.roll(self.points, -1, 1) - np.roll(self.points, 1, 1)
        dy = np.roll(self.points, -1, 0) - np.roll(self.points, 1, 0)
        n = np.cross(dx, dy)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        toward = self.T[:3, 3] - self.points
        n *= np.where((n * toward).sum(-1, keepdims=True) < 0, -1., 1.)   # normals face the camera
        self.normals = n
        self.nz = np.abs(n[..., 2])
        self.hue, self.sat = hue_saturation(self.rgb)


def hue_saturation(rgb):
    x = np.asarray(rgb, float) / 255.
    hi, lo = x.max(-1), x.min(-1)
    delta = np.maximum(hi - lo, 1e-9)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    hue = np.where(hi == r, ((g - b) / delta) % 6, np.where(hi == g, (b - r) / delta + 2, (r - g) / delta + 4))
    return hue * 60., (hi - lo) / np.maximum(hi, 1e-9)


_HUES = None


def palette_hues():
    """Each palette colour's hue as the camera pipeline shows it: lit at a typical indoor level, then the
    AgX display transform (which compresses saturation and bends hue slightly)."""
    global _HUES
    if _HUES is None:
        from .render import agx_display, srgb_to_linear
        _HUES = {}
        for name, value in {**COLOURS, **MARKERS}.items():
            d = agx_display((srgb_to_linear(value) * 2.)[None, None])
            _HUES[name] = float(hue_saturation(d)[0][0, 0])
    return _HUES


def name_hue(hue):
    """The nearest palette colour of a hue and the angular distance to it (degrees)."""
    hues = palette_hues()
    distance = {n: abs((hue - h + 180.) % 360. - 180.) for n, h in hues.items() if n in COLOURS}
    best = min(distance, key=distance.get)
    return best, distance[best]


def table_tops(frame, min_pixels=400):
    """Labels of large horizontal regions at table height, and their heights."""
    z = frame.points[..., 2]
    flat = frame.valid & (frame.nz > .97) & (z > TABLE_Z[0]) & (z < TABLE_Z[1])
    labels, n = ndimage.label(flat)
    tops = {}
    for k in range(1, n + 1):
        m = labels == k
        if m.sum() >= min_pixels:
            tops[k] = float(np.median(z[m]))
    return labels, tops


def _clusters(frame):
    """Pixels standing on a table top: above its height, next to it in the image, and above its outline."""
    labels, tops = table_tops(frame)
    z = frame.points[..., 2]
    out = []
    for k, top_z in tops.items():
        region = labels == k
        near = ndimage.binary_dilation(region, iterations=25) & ~region
        xy = frame.points[region][:, :2]
        lo, hi = xy.min(0) - .02, xy.max(0) + .02
        inside = ((frame.points[..., 0] > lo[0]) & (frame.points[..., 0] < hi[0])
                  & (frame.points[..., 1] > lo[1]) & (frame.points[..., 1] < hi[1]))
        above = near & frame.valid & inside & (z > top_z + .005) & (z < top_z + .25)
        segs, n = ndimage.label(ndimage.binary_opening(above))
        for j in range(1, n + 1):
            m = segs == j
            if m.sum() >= MIN_PIXELS:
                out.append((m, top_z))
    return out


def min_area_yaw(xy):
    """Heading of the minimum-area bounding rectangle of planar points, in [-pi/4, pi/4)."""
    xy = np.asarray(xy, float) - np.mean(xy, 0)
    best, yaw = np.inf, 0.
    for a in np.radians(np.arange(-45., 45., 1.)):
        c, s = np.cos(a), np.sin(a)
        p = xy @ np.array([[c, -s], [s, c]])
        area = np.ptp(p[:, 0]) * np.ptp(p[:, 1])
        if area < best:
            best, yaw = area, float(a)
    return yaw


def rectangle_centre(xy):
    """Centre of the minimum-area rectangle of planar points (2nd-98th percentile extents)."""
    xy = np.asarray(xy, float)
    yaw = min_area_yaw(xy)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    p = xy @ R
    return R @ ((np.percentile(p, 2, 0) + np.percentile(p, 98, 0)) / 2)


def cluster_hue(frame, m):
    """Robust hue of a cluster: the circular median over its more saturated half. Shaded side faces and
    reflections of the table in them are the less saturated pixels."""
    sat = frame.sat[m]
    keep = sat >= max(MIN_SATURATION, float(np.percentile(sat, 50)))
    if keep.sum() < MIN_PIXELS // 2:
        return None
    angles = np.radians(frame.hue[m][keep])
    mean = np.angle(np.mean(np.exp(1j * angles)))
    deviation = np.angle(np.exp(1j * (angles - mean)))
    return float(np.degrees(mean + np.median(deviation)) % 360.)


def _own_pixels(frame, m, hue):
    """The pixels of a cluster that carry its colour: saturated and within HUE_TOL_DEG of its hue, small
    holes (specular highlights) closed, largest connected piece. A geometric cluster can join two touching
    objects in the image (an object in front of a taller grey one: the cluster's top was the grey top)."""
    own = m & (frame.sat > MIN_SATURATION) & (np.abs((frame.hue - hue + 180.) % 360. - 180.) < HUE_TOL_DEG)
    own = ndimage.binary_closing(own, iterations=3) & m
    segs, n = ndimage.label(own)
    if n == 0:
        return None
    sizes = ndimage.sum(own, segs, range(1, n + 1))
    own = segs == 1 + int(np.argmax(sizes))
    return own if own.sum() >= MIN_PIXELS else None


def points_near(frame, centre_xy, surface_z, radius=.35, keep_out=.05):
    """Seen points standing on the support around an object (other objects), xy only: within ``radius``
    of ``centre_xy``, 1-30 cm above ``surface_z``, outside the object's own ``keep_out`` disk."""
    pts = frame.points[frame.valid]
    z = pts[:, 2]
    d = np.linalg.norm(pts[:, :2] - np.asarray(centre_xy)[None], axis=1)
    return pts[(z > surface_z + .01) & (z < surface_z + .30) & (d < radius) & (d > keep_out)][:, :2]


def measure_object(frame, m, surface):
    """Fit grasp and top geometry to a depth segment, independently of its semantic label."""
    pts = frame.points[m]
    top_z = float(np.percentile(pts[:, 2], 97))
    top = pts[pts[:, 2] > top_z - .012]
    # The top face proper (upward normals): the band alone takes in mixed pixels of the near edge, which
    # pull the centre about 2 cm toward the camera.
    flat = pts[(frame.nz[m] > .95) & (pts[:, 2] > top_z - .02)]
    # The heading comes from the band: its outline is the whole top face (the upward-normal set loses
    # its edges and was measured up to 7 degrees off, the band within 4).
    if len(flat) >= 8:
        centre = rectangle_centre(flat[:, :2])
    else:
        centre = np.median(top[:, :2], 0) if len(top) >= 5 else np.median(pts[:, :2], 0)
    height = top_z - surface
    footprint = top[:, :2] if len(top) >= 8 else pts[:, :2]
    a = min_area_yaw(footprint)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    along = footprint @ rot
    size = np.percentile(along, 98, 0) - np.percentile(along, 2, 0)
    return dict(top=[*map(float, centre), top_z], surface_z=surface, height_m=float(height),
                      size=[*map(float, size)],
                      grasp=[*map(float, centre), float(surface + height / 2)],
                      yaw=min_area_yaw(top[:, :2]) if len(top) >= 8 else None,
                      pixels=int(m.sum()))


def masked_object(frame, masks):
    """Fit only masked depth points. Two objects can merge into one projected depth segment."""
    matches = []
    for segment, height in _clusters(frame):
        for mask in masks:
            visible = mask & segment
            if visible.sum() >= max(MIN_PIXELS, .6 * mask.sum()):
                matches.append((visible, height))
    if len(matches) != 1:
        return None
    segment, height = matches[0]
    item = measure_object(frame, segment, height)
    rgb = frame.rgb[segment].astype(float)
    item["appearance"] = np.median(rgb / np.maximum(rgb.sum(axis=1, keepdims=True), 1), axis=0).tolist()
    return item


def objects(frame, colour, shape=None):
    """Objects of a colour standing on a table, best height match first."""
    found = []
    for m, surface in _clusters(frame):
        hue = cluster_hue(frame, m)
        if hue is None:
            continue
        name, distance = name_hue(hue)
        if name != colour or distance > HUE_TOL_DEG:
            continue
        # (_own_pixels, which splits a cluster merged with a near grey object, is not applied here: it dropped
        # the shaded side of the starter cylinder and moved its centre estimate 2.6 cm off; Wave 2B.)
        found.append(dict(measure_object(frame, m, surface), hue_deg=hue, hue_error_deg=distance))
    want = SHAPES.get(shape, .12)
    # Height first (1 cm of height error weighs as 10 degrees of hue error).
    found.sort(key=lambda o: abs(o["height_m"] - want) / .01 + o["hue_error_deg"] / 10.)
    return found


def mat(frame, colour="teal"):
    """The flat target mat on a table top: centre of its top surface, heading (mod 90 degrees), pixels."""
    labels, tops = table_tops(frame, min_pixels=150)
    hues = palette_hues()
    best = None
    for k, top_z in tops.items():
        whole = labels == k
        # A mat lies inside a larger table top. A teal object's top face seen from close by is flat and big
        # enough to pass as a table top but is all teal and only centimetres across.
        span = np.ptp(np.percentile(frame.points[whole][:, :2], [3, 97], axis=0), axis=0).max()
        if span < MAT_TABLE_SPAN_M:
            continue
        region = whole & (frame.sat > MIN_SATURATION)
        tinted = (region & (np.abs((frame.hue - hues[colour] + 180.) % 360. - 180.) < MAT_HUE_TOL_DEG)
                  & (np.abs(frame.points[..., 2] - top_z) < MAT_RISE_M))
        segs, n = ndimage.label(tinted)
        for j in range(1, n + 1):
            m = segs == j
            if m.sum() < 40 or m.sum() > MAT_FRACTION * whole.sum():
                continue
            pts = frame.points[m]
            lo, hi = np.percentile(pts[:, :2], 3, axis=0), np.percentile(pts[:, :2], 97, axis=0)
            candidate = dict(centre=[*map(float, (lo + hi) / 2), float(np.median(pts[:, 2]))],
                             pixels=int(m.sum()), yaw=min_area_yaw(pts[:, :2]))
            if best is None or candidate["pixels"] > best["pixels"]:
                best = candidate
    return best


def tables(frame, min_pixels=150):
    """Table tops in view: (centre xyz of the visible top, pixels), largest first."""
    labels, tops = table_tops(frame, min_pixels=min_pixels)
    out = []
    for k, top_z in tops.items():
        pts = frame.points[labels == k]
        lo, hi = np.percentile(pts[:, :2], 3, axis=0), np.percentile(pts[:, :2], 97, axis=0)
        out.append(([*map(float, (lo + hi) / 2), top_z], int(len(pts))))
    return sorted(out, key=lambda t: -t[1])


def support_face(frame, point, approach):
    """Heading to face the table edge for working at ``point``: the axis of the table top's
    minimum-area rectangle (from the horizontal depth points at the point's height) closest to the
    ``approach`` bearing."""
    point = np.asarray(point, float)
    sel = (frame.valid & (frame.nz > .97) & (np.abs(frame.points[..., 2] - point[2]) < .015)
           & (np.linalg.norm(frame.points[..., :2] - point[:2], axis=-1) < 1.2))
    near = frame.points[sel]
    if len(near) < 50:
        return float(approach)
    yaw = min_area_yaw(near[:, :2])
    options = yaw + np.arange(4) * np.pi / 2
    error = np.abs(np.angle(np.exp(1j * (options - approach))))
    return float(options[np.argmin(error)])


def held_axis(frame, colour, near, radius=.12, max_tilt_deg=40.):
    """Axis of an upright-shaped object held in the hand, from its top face: the mean depth normal of the
    object's coloured pixels near ``near`` (the grasp pocket from forward kinematics) that face within
    ``max_tilt_deg`` of up. Returns (unit axis, pixels) or (None, pixels)."""
    near = np.asarray(near, float)
    close = frame.valid & (np.linalg.norm(frame.points - near, axis=-1) < radius)
    if isinstance(colour, str):
        hues = palette_hues()
        distance = np.abs((frame.hue - hues[colour] + 180.) % 360. - 180.)
        others = [abs((frame.hue - h + 180.) % 360. - 180.) for n, h in hues.items() if n != colour and n in COLOURS]
        nearest = distance <= np.min(others, axis=0)
        mask = close & nearest & (distance < HUE_TOL_DEG) & (frame.sat > MIN_SATURATION)
    else:
        rgb = frame.rgb.astype(float)
        chroma = rgb / np.maximum(rgb.sum(axis=2, keepdims=True), 1)
        mask = close & (np.linalg.norm(chroma - colour, axis=2) < .08)
    up = mask & (frame.normals[..., 2] > np.cos(np.radians(max_tilt_deg)))
    count = int(up.sum())
    if count < 30:
        return None, count
    # The top face's normals are tightly clustered; side-face pixels past the edge are not. Keep the
    # normals within 8 degrees of the median direction, then average.
    normals = frame.normals[up]
    median = np.median(normals, 0)
    median /= np.linalg.norm(median)
    tight = normals[normals @ median > np.cos(np.radians(8.))]
    if len(tight) < 20:
        return None, count
    axis = tight.mean(0)
    return axis / np.linalg.norm(axis), int(len(tight))


def marker(frame, colour, hue_tol=25., min_pixels=25, max_extent=.3, z_range=(.3, 1.6)):
    """A small saturated patch of a marker colour (a drawer handle, a button cap) anywhere in view: the
    largest such cluster no wider than ``max_extent``. Returns {centre, normal, extent, pixels} or None;
    ``normal`` is the patch's mean depth normal (toward the camera)."""
    hues = palette_hues()
    z = frame.points[..., 2]
    tinted = (frame.valid & (frame.sat > MIN_SATURATION) & (z > z_range[0]) & (z < z_range[1])
              & (np.abs((frame.hue - hues[colour] + 180.) % 360. - 180.) < hue_tol))
    segs, n = ndimage.label(ndimage.binary_opening(tinted))
    best = None
    for j in range(1, n + 1):
        m = segs == j
        if m.sum() < min_pixels:
            continue
        pts = frame.points[m]
        lo, hi = np.percentile(pts, 5, axis=0), np.percentile(pts, 95, axis=0)
        if np.max(hi[:2] - lo[:2]) > max_extent:
            continue
        normal = np.median(frame.normals[m], 0)
        candidate = dict(centre=[*map(float, (lo + hi) / 2)], extent=[*map(float, hi - lo)], pixels=int(m.sum()),
                         normal=[*map(float, normal / max(np.linalg.norm(normal), 1e-9))],
                         near=[*map(float, np.percentile(pts, 50, axis=0))])
        if best is None or candidate["pixels"] > best["pixels"]:
            best = candidate
    return best


def obstacle_points(frame, z_range=(.08, 1.7), max_range=5., exclude=None, exclude_r=.45):
    """World xy of every depth point that stands above the floor (walls, furniture, people, objects)
    within ``max_range`` of the camera, for an occupancy grid; points within ``exclude_r`` of ``exclude``
    (the robot's own pelvis) are dropped (its arms and a held object)."""
    p = frame.points
    z = p[..., 2]
    keep = frame.valid & (z > z_range[0]) & (z < z_range[1])
    keep &= np.linalg.norm(p[..., :2] - frame.T[:2, 3], axis=-1) < max_range
    pts = p[keep][:, :2]
    if exclude is not None:
        pts = pts[np.linalg.norm(pts - np.asarray(exclude)[:2], axis=-1) > exclude_r]
    return pts[::3]


def free_points(frame, max_range=5.):
    """World xy of floor pixels (seen free space), for clearing an occupancy grid."""
    p = frame.points
    keep = frame.valid & (np.abs(p[..., 2]) < .03) & (np.linalg.norm(p[..., :2] - frame.T[:2, 3], axis=-1) < max_range)
    return p[keep][:, :2][::5]


def corridor_blocked(frame, start, end, half_width=.35, z_range=(.15, 1.9), exclude_r=.45):
    """Distance along the segment start->end (world xy) to the nearest depth point standing in the corridor
    ``half_width`` either side of it, or None if the corridor is clear (the robot's own body excluded)."""
    p = frame.points
    z = p[..., 2]
    keep = frame.valid & (z > z_range[0]) & (z < z_range[1])
    pts = p[keep][:, :2]
    start, end = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    axis = end - start
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return None
    axis /= length
    rel = pts - start
    along = rel @ axis
    across = np.abs(rel @ np.array([-axis[1], axis[0]]))
    inside = (along > exclude_r) & (along < length) & (across < half_width)
    if np.count_nonzero(inside) < 25:
        return None
    return float(np.percentile(along[inside], 5))


def nearest_edge_face(frame, point, approach, radius=1.2):
    """Heading to work at ``point`` from the table edge nearest to it: of the four axes of the table top's
    minimum-area rectangle, the one along which the top extends least from ``point`` toward the robot
    (ties within 8 cm: the one closest to the ``approach`` bearing). After walking around a table, the
    edge nearest the walking direction can be a short side with the object half a metre deep."""
    point = np.asarray(point, float)
    sel = (frame.valid & (frame.nz > .97) & (np.abs(frame.points[..., 2] - point[2]) < .015)
           & (np.linalg.norm(frame.points[..., :2] - point[:2], axis=-1) < radius))
    near = frame.points[sel][:, :2]
    if len(near) < 50:
        return float(approach)
    yaw = min_area_yaw(near)
    options = yaw + np.arange(4) * np.pi / 2
    depth = []
    for a in options:
        u = np.array([np.cos(a), np.sin(a)])
        depth.append(float(np.percentile(-(near - point[:2]) @ u, 98)))
    depth = np.array(depth)
    error = np.abs(np.angle(np.exp(1j * (options - approach))))
    ok = depth <= depth.min() + .08
    return float(options[ok][np.argmin(error[ok])])
