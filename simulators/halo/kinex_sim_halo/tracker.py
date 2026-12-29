"""CPU implementation of the frozen final_rate03 Tracker interface.

The campaign's ec_native binary is interpreter-specific. Use its exported ONNX
models and frame-major observation contract with the same reference window.
"""
import json

import numpy as np
import onnxruntime as ort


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
        self.core = self  # HaloEnv resets tracker.core at episode boundaries.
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
        from tracker_server import encoder_window, quat_to_matrix

        ref = np.asarray(reference, np.float32)
        z = self.infer("encoder", encoder_window(ref[1:11]))
        command = z if delta is None else z + np.asarray(delta, np.float32)
        # Both inputs here are xyzw. The first two columns, interleaved by row,
        # express the current reference root in the measured pelvis frame.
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
