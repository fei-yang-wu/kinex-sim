"""Arm-versus-trunk safety from the campaign's arm safety field (``arm_field.npz``).

The field holds a signed distance grid ``phi`` (m, [z, y, x], 5 mm spacing ``h``, clamped at
0.12 m) to the robot's trunk (compiled trunk colliders and visual meshes), in the robot
base frame, and each arm's surface sample points clustered in link frames. Each arm's
kinematic chain is stored with it (``root``, ``x_p``, ``x_c``, ``axis``; poses as
xyz + xyzw; side 0 is the right arm, side 1 the left). ``clearance`` places the cluster
centres by that chain, reads ``phi`` trilinearly and subtracts the cluster radius: a
conservative distance from the arm to the trunk. Only joint angles enter: this check
runs the same on hardware.
"""
import numpy as np

from . import assets, layout

FIELD_SIDE = {"right": 0, "left": 1}


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _T(p):
    M = np.eye(4)
    M[:3, :3] = _rot(p[3:7])
    M[:3, 3] = p[:3]
    return M


def _axis_angle(a, t):
    a = np.asarray(a, float) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    M = np.eye(4)
    M[:3, :3] = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    return M


class ArmField:
    def __init__(self, path=None):
        z = np.load(path or assets.arm_field())
        self.phi = z["phi"]
        self.origin = z["origin"].astype(float)
        # The grid step is ``h`` (5 mm). The meta's spacing_m (6 mm) is the arm sample spacing: read as
        # the grid step it inflates the trunk 1.2x (checked against the trunk links' signature vertices).
        self.spacing = float(z["h"])
        self.far = float(z["far"])
        self.radius = float(z["cluster_radius"])
        self.root, self.x_p, self.x_c, self.axis = z["root"], z["x_p"], z["x_c"], z["axis"]
        first = z["first_cluster"]
        self.centers = {s: z["cluster_center"][first[i]:first[i + 1]].astype(float) for s, i in FIELD_SIDE.items()}
        self.frames = {s: z["cluster_frame"][first[i]:first[i + 1]].astype(int) for s, i in FIELD_SIDE.items()}

    def link_frames(self, side, q7):
        """Base-frame poses (4x4) of arm links l1..l7 (frame j is the child of joint j+1)."""
        i = FIELD_SIDE[side]
        M = _T(self.root[i])
        out = []
        for j in range(7):
            M = M @ _T(self.x_p[i, j]) @ _axis_angle(self.axis[i, j], q7[j]) @ _T(self.x_c[i, j])
            out.append(M.copy())
        return out

    def sample(self, points):
        """phi at base-frame points (trilinear; far outside the grid reads ``far``)."""
        g = (np.asarray(points, float) - self.origin) / self.spacing      # x, y, z grid coordinates
        shape = np.array(self.phi.shape[::-1])                           # x, y, z sizes
        inside = np.all((g >= 0) & (g <= shape - 1.001), axis=1)
        out = np.full(len(g), self.far)
        if inside.any():
            gi = g[inside]
            i0 = np.floor(gi).astype(int)
            f = gi - i0
            acc = 0.
            for dx in (0, 1):
                for dy in (0, 1):
                    for dz in (0, 1):
                        w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * \
                            (f[:, 2] if dz else 1 - f[:, 2])
                        acc = acc + w * self.phi[i0[:, 2] + dz, i0[:, 1] + dy, i0[:, 0] + dx]
            out[inside] = acc
        return out

    def clearance(self, q54, sides=layout.SIDES):
        """Per side, the conservative arm-to-trunk distance (m) at joint angles q54 (bank order)."""
        out = {}
        for side in sides:
            q7 = np.asarray(q54, float)[list(layout.ARM_IDX[side])]
            frames = self.link_frames(side, q7)
            pts = np.empty_like(self.centers[side])
            for k in np.unique(self.frames[side]):
                sel = self.frames[side] == k
                M = frames[k]
                pts[sel] = self.centers[side][sel] @ M[:3, :3].T + M[:3, 3]
            out[side] = float(self.sample(pts).min() - self.radius)
        return out

    def safe(self, q54, margin=0.01, sides=layout.SIDES):
        return all(v >= margin for v in self.clearance(q54, sides).values())
