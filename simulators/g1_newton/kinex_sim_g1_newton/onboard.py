"""Record aligned, first-person sensor samples and request Kinex semantic grounding."""
import time

import cv2
import numpy as np

from . import perception as P


def support_pixels(frame):
    """Include thin patches separated from a broad support by a depth-normal discontinuity."""
    labels, tops = P.table_tops(frame, min_pixels=24)
    valid = np.zeros_like(frame.valid)
    small = []
    for k, z in tops.items():
        flat = (labels == k) & (np.abs(frame.points[..., 2] - z) < P.MAT_RISE_M)
        if flat.sum() >= 150 and np.ptp(frame.points[flat][:, :2], axis=0).max() >= P.MAT_TABLE_SPAN_M:
            valid |= flat
        elif flat.any():
            small.append((flat, z))
    if small and valid.any():
        # Check nearby returns on both sides of the seam. A raised object's top
        # may be adjacent in the image but must not count as a supported patch.
        from scipy.spatial import cKDTree
        border = valid & ~cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if border.any():
            tree = cKDTree(frame.points[border])
            for flat, z in small:
                edge = flat & ~cv2.erode(flat.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                points = frame.points[edge]
                distance, idx = tree.query(points, distance_upper_bound=.04)
                adjacent = idx[np.isfinite(distance)]
                if np.count_nonzero(np.abs(tree.data[adjacent, 2] - z) < P.MAT_RISE_M) >= 5:
                    valid |= flat
    return valid


class Onboard:
    def __init__(self, client, sense):
        self.client = client
        self.sense = sense
        self.sequence = 0
        self.expired = False
        self.ambiguous = False
        self.prompt = None

    def capture(self, frame):
        self.sequence += 1
        capture = f"{self.sequence:06d}"
        path = self.client.onboard / capture
        tick = int(self.sense.sim.steps)
        stamp = float(tick * self.sense.sim.period)
        valid = support_pixels(frame)
        rows, cols = np.nonzero(valid)
        if not cv2.imwrite(str(path.with_suffix(".png")), frame.rgb[:, :, ::-1]):
            raise OSError("could not record onboard RGB")
        np.savez(path.with_suffix(".npz"), tick=tick, capture_s=stamp, depth_m=frame.depth.astype(np.float32),
                 intrinsics=[frame.fx, frame.fy, frame.cx, frame.cy], world_from_camera=frame.T,
                 surface_uv=np.column_stack([cols, rows]).astype(np.int32),
                 surface_xyz=frame.points[valid].astype(np.float32))
        return dict(capture=capture, tick=tick, capture_s=stamp, graph_revision=self.client.revision,
                    image=str(path.with_suffix(".png")))

    def sample(self, frame, entity, prompt):
        capture = self.capture(frame)
        begin = time.monotonic()
        response = self.client.ask(stage="visual", entity=entity, prompt=prompt, **capture)
        if response.get("error"):
            raise RuntimeError(response["error"])
        self.client.log("grounding", wall_ms=time.time_ns() // 1000000,
                        entity=entity, prompt=prompt, capture=capture["capture"],
                        tick=capture["tick"], elapsed_s=time.monotonic()-begin,
                        status=response.get("sample", {}).get("status"), masks=len(response.get("masks", [])))
        return response

    def item(self, frame, prompt):
        reading = self.sample(frame, "payload", prompt)
        masks = []
        for path in reading["masks"]:
            mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if mask is None or mask.shape != frame.depth.shape:
                raise ValueError("SAM 3 returned an unregistered item mask")
            masks.append(mask > 0)
        item = P.masked_object(frame, masks)
        return (item, frame) if item else None

    def destination(self, frame, acquire=False):
        reading = self.sample(frame, "destination", self.prompt if acquire else None)
        estimate = reading["estimate"]
        sample = reading["sample"]
        self.expired = estimate["expired"]
        self.ambiguous = sample["status"] == "ambiguous"
        if sample["status"] != "observed" or self.expired:
            return None
        return dict(sample, velocity_m_s=estimate["velocity_m_s"], track_revision=estimate["revision"])

    def support(self, centre, radius):
        return self.client.ask(stage="support", centre_m=list(map(float, centre)), radius_m=float(radius),
                               **self.capture(self.sense.frame()))
