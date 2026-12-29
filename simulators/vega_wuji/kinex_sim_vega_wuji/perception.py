"""Onboard perception from the head camera's registered depth: objects standing on the desk.

Inputs are what the real robot has: one depth image (metres to the image plane),
the camera intrinsics, the camera pose from forward kinematics of the measured
joints, the robot's own link positions (self-filter), and the desk's height and
extent (a fixed map of the furniture). The back-projected points above the desk
top (0.8 cm to 40 cm) and away from the robot's links are binned on a 1 cm
grid and split into connected clusters. Each cluster reports its xy centre (the
median), top height and footprint.

The task object is localised against a calibration: the clusters of the
nominal layout, perceived once per scene with the same camera and robot pose.
``locate`` returns the offset of the cluster nearest the calibrated one. No
simulator object pose, identity or label enters.
"""
import numpy as np

from . import layout, render

CELL = 0.01
TABLE_MARGIN = 0.01


def clusters(depth, camera, T_optical, robot_points, table_xy=render.TABLE_XY, top_z=layout.TABLE_TOP_Z):
    """Clusters of points standing on the desk: [{"xy", "top_z", "cells", "extent"}], largest first."""
    from scipy import ndimage
    d = np.where(np.isfinite(depth) & (depth > 0.05) & (depth < 3.0), depth, 0.)
    P = render.backproject(d, camera, T_optical)[d > 0]
    (x0, x1), (y0, y1) = table_xy
    keep = (P[:, 2] > top_z + 0.008) & (P[:, 2] < top_z + 0.40) & (P[:, 0] > x0 + TABLE_MARGIN) & \
        (P[:, 0] < x1 - TABLE_MARGIN) & (P[:, 1] > y0 + TABLE_MARGIN) & (P[:, 1] < y1 - TABLE_MARGIN)
    P = P[keep]
    if len(robot_points):
        R = np.asarray(robot_points, float)
        near = np.zeros(len(P), bool)
        for chunk in range(0, len(P), 20000):
            sub = P[chunk:chunk + 20000]
            dist = np.linalg.norm(sub[:, None, :] - R[None], axis=2).min(1)
            near[chunk:chunk + 20000] = dist < 0.075
        P = P[~near]
    if len(P) < 20:
        return []
    ij = np.floor((P[:, :2] - [x0, y0]) / CELL).astype(int)
    shape = ij.max(0) + 1
    grid = np.zeros(shape, bool)
    grid[ij[:, 0], ij[:, 1]] = True
    labels, n = ndimage.label(ndimage.binary_closing(grid, iterations=1) | grid, structure=np.ones((3, 3)))
    point_label = labels[ij[:, 0], ij[:, 1]]
    out = []
    for k in range(1, n + 1):
        sel = point_label == k
        cells = int((labels == k).sum())
        if sel.sum() < 15 or cells < 4:
            continue
        pts = P[sel]
        out.append({"xy": np.median(pts[:, :2], 0), "top_z": float(np.percentile(pts[:, 2], 95)), "cells": cells,
                    "extent": (pts[:, :2].max(0) - pts[:, :2].min(0)).tolist()})
    return sorted(out, key=lambda c: -c["cells"])


def nearest(found, xy):
    if not found:
        return None
    return min(found, key=lambda c: float(np.linalg.norm(c["xy"] - xy)))


def locate(found, calibration_xy, max_shift=0.09):
    """Offset (x, y, 0) of the cluster nearest the calibrated position, or None when none is close."""
    c = nearest(found, np.asarray(calibration_xy, float))
    if c is None:
        return None, None
    shift = c["xy"] - calibration_xy
    if np.linalg.norm(shift) > max_shift:
        return None, c
    return np.array([shift[0], shift[1], 0.]), c
