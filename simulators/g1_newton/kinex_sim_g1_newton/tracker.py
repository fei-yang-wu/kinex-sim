"""The frozen final_rate03 tracker: the bundle's encoder and policy ONNX models.

The observation contract is the one of the campaign's `tracker_server.py`
(frame-major history of 10, expert-heading reference window of 10 frames).
The two pure helpers are restated here so the native worker does not import
the campaign's socket server.
"""
import json

import numpy as np
import onnxruntime as ort


def quat_to_matrix(q):
    """xyzw quaternions [..., 4] -> rotation matrices [..., 3, 3]."""
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def encoder_window(frames):
    """Ten reference frames [10, 36] (joints | xyz | quat xyzw) -> the flat expert-heading window [380]."""
    q = frames[:, 32:36] / np.linalg.norm(frames[:, 32:36], axis=1, keepdims=True)
    h = np.array([0.0, 0.0, q[0, 2], q[0, 3]])
    h = h / max(np.linalg.norm(h), 1e-9)
    rh = quat_to_matrix(h)
    origin = np.array([frames[0, 29], frames[0, 30], 0.0])
    pos = (frames[:, 29:32] - origin) @ rh
    rot = np.einsum("ji,njk->nik", rh, quat_to_matrix(q))
    six = rot[:, :, :2].reshape(len(frames), 6)
    return np.concatenate([frames[:, :29], pos, six], 1).astype(np.float32).reshape(-1)


class Tracker:
    def __init__(self, bundle):
        manifest = json.loads((bundle / "manifest.json").read_text())
        self.action = manifest["action"]
        self.default = np.asarray(self.action["default_joint_pos"], np.float32)
        self.scale = np.asarray(self.action["action_scale"], np.float32)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.models = {}
        for key in ("encoder", "policy"):
            spec = manifest["models"][key + "_onnx"]
            session = ort.InferenceSession(str(bundle / spec["path"]), options, providers=["CPUExecutionProvider"])
            self.models[key] = session, spec["input_name"]
        self.core = self
        self.reset()

    def contract(self):
        return self.action

    def reset(self):
        self.history = None
        self.last = np.zeros_like(self.default)

    def infer(self, name, data):
        session, key = self.models[name]
        result = session.run(None, {key: data[None]})[0][0]
        if not np.isfinite(result).all():
            raise ValueError(f"Nonfinite {name} output")
        return result

    def step(self, joint_pos, joint_vel, gravity, ang_vel, quat, reference, delta=None):
        """quat is xyzw; reference is the 11-frame wire window. Returns joint targets and the code."""
        ref = np.asarray(reference, np.float32)
        z = self.infer("encoder", encoder_window(ref[1:11]))
        command = z if delta is None else z + np.asarray(delta, np.float32)
        relative = quat_to_matrix(quat).T @ quat_to_matrix(ref[0, 32:36])
        frame = np.concatenate((np.asarray(joint_pos, np.float32) - self.default, joint_vel,
                                ang_vel, gravity, self.last, relative[:, :2].ravel())).astype(np.float32)
        if self.history is None:
            self.history = np.tile(frame, (10, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        obs = np.concatenate((self.history.ravel(), command, [0., 1.])).astype(np.float32)
        self.last = self.infer("policy", obs)
        return self.default + self.scale * self.last, z
