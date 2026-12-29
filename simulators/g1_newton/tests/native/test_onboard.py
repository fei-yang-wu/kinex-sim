"""Pure sensor fixtures for fresh Kinex clients. No model, driver or simulator startup."""
from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim_g1_newton import perception as P
from kinex_sim_g1_newton.onboard import Onboard


def camera():
    v, u = np.mgrid[:120, :160]
    left = (u-54)**2 + (v-60)**2 < 8**2
    right = (u-104)**2 + (v-60)**2 < 8**2
    rgb = np.full((*u.shape, 3), 130, np.uint8)
    rgb[left | right] = [105, 71, 222]
    depth = np.where(left | right, .88, 1.)
    transform = np.eye(4)
    transform[2, 3] = 1.8
    return P.Frame(rgb, depth, 180, 180, 80, 60, transform), left, right


def test_mask_selects_depth_cluster_without_palette(monkeypatch):
    frame, left, right = camera()
    monkeypatch.setattr(P, "palette_hues", lambda: pytest.fail("palette consulted"))
    assert P.masked_object(frame, []) is None
    assert P.masked_object(frame, [left, right]) is None
    item = P.masked_object(frame, [right])
    assert item["height_m"] == pytest.approx(.12)
    assert item["grasp"] == pytest.approx([.12, 0., .86], abs=.01)
    assert P.held_axis(frame, item["appearance"], item["grasp"])[0] == pytest.approx([0, 0, 1])


def test_capture_uses_acquisition_pose_and_clock(tmp_path):
    frame, _, _ = camera()
    client = SimpleNamespace(onboard=tmp_path, revision=1)
    sense = SimpleNamespace(sim=SimpleNamespace(steps=20, period=.02))
    capture = Onboard(client, sense).capture(frame)
    frame.T[2, 3] = 0.
    with np.load(tmp_path / (capture["capture"] + ".npz")) as archive:
        assert archive["capture_s"] == .4
        assert archive["world_from_camera"][2, 3] == 1.8
        assert len(archive["surface_xyz"]) > 1000
        assert np.allclose(archive["surface_xyz"][:, 2], .8)


def test_retain_separate_thin_patch_but_exclude_raised_object():
    from kinex_sim_g1_newton.onboard import support_pixels
    frame, left, right = camera()
    depth = frame.depth.copy()
    depth[left] = .995
    close = P.Frame(frame.rgb, depth, frame.fx, frame.fy, frame.cx, frame.cy, frame.T)
    valid = support_pixels(close)
    assert valid[left].sum() > 100
    assert not valid[right].any()


def test_mask_excludes_taller_neighbor_in_joined_depth_segment(monkeypatch):
    frame, left, right = camera()
    frame.points[left, 2] += .06
    monkeypatch.setattr(P, "_clusters", lambda frame: [(left | right, .8)])
    item = P.masked_object(frame, [right])
    assert item["height_m"] == pytest.approx(.12)
    assert item["grasp"][0] > 0
    assert P.masked_object(frame, [left, right]) is None
