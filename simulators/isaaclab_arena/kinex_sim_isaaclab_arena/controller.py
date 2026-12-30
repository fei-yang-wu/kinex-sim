"""50 Hz final_rate03 tracker. The sensor boundary has no scene, root translation or velocity."""
from collections import deque
from dataclasses import dataclass
import math
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from . import assets


@dataclass(frozen=True)
class Sensors:
    position: np.ndarray
    velocity: np.ndarray
    xyzw: np.ndarray
    gyro: np.ndarray


class LegOdometry:
    """Estimate translation from the lowest foot, blending near double support."""
    def __init__(self, names):
        from imitation_experiments.teleop.g1_kinematics import G1Kinematics

        self.fk = G1Kinematics(joint_names=tuple(names))
        self.xyz = np.zeros(3)
        self.velocity = np.zeros(3)
        self.previous = None
        self.history = deque(maxlen=10)

    def update(self, sensors, matrix):
        import torch

        feet, rotations = self.fk(torch.zeros(3), torch.tensor(matrix, dtype=torch.float32),
                                  torch.as_tensor(sensors.position, dtype=torch.float32),
                                  ("left_ankle_roll_link", "right_ankle_roll_link"))
        soles = feet.numpy() - .035 * rotations.numpy()[:, :, 2]
        if self.previous is not None:
            weights = np.exp(-(soles[:, 2] - soles[:, 2].min()) / .008)
            delta = np.average(self.previous - soles, axis=0, weights=weights)
            self.xyz[:2] += delta[:2]
            self.velocity = .75 * self.velocity + .25 * delta * 50
        self.xyz[2] = -soles[:, 2].min()
        self.previous = soles
        self.yaw = math.atan2(matrix[1, 0], matrix[0, 0])
        self.tilt = math.acos(float(np.clip(matrix[2, 2], -1, 1)))
        self.history.append(np.concatenate([self.xyz, np.roll(sensors.xyzw, 1), self.velocity,
                                            matrix @ sensors.gyro, sensors.position, sensors.velocity]))


class SpectralWBC:
    def __init__(self):
        # Source-only imports are confined to the isolated worker.
        for path in (assets.EC, assets.EXPERIMENTS, assets.AGENTIC):
            if str(path) not in sys.path:
                sys.path.append(str(path))
        import onnxruntime as ort
        from embodied_control.lowlevel.bundle import PolicyBundle
        from embodied_control.lowlevel.composition import load_composition
        from embodied_control.lowlevel.live_take import LiveTake
        from embodied_control.lowlevel.observation import ObservationAssembler

        bundle = PolicyBundle.load(assets.BUNDLE)
        self.action = bundle.manifest.action
        self.assembler = ObservationAssembler(bundle.manifest.obs, default_joint_pos=self.action.default_joint_pos)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.policy = ort.InferenceSession(str(assets.BUNDLE / "policy.onnx"), options,
                                           providers=["CPUExecutionProvider"])
        self.key = self.policy.get_inputs()[0].name
        self.last = np.zeros(29, np.float32)
        composition = load_composition(assets.PACK)
        self.take = LiveTake(composition)
        self.bank = composition.arrays
        self.index = np.r_[0, np.cumsum(self.bank["skill_frames"][:-1])] - self.bank["skill_first_frame"]
        self.odom = LegOdometry(self.action.isaac_joint_names)

    def observe(self, sensors):
        matrix = Rotation.from_quat(sensors.xyzw).as_matrix()
        if not self.odom.history:
            # Align the unrotated clip's first frame (-94 degrees) to the measured IMU heading.
            self.take.current.offset = math.atan2(matrix[1, 0], matrix[0, 0]) - self.bank["skill_heading"][0]
        self.odom.update(sensors, matrix)
        self.sensors = sensors
        self.gravity = -matrix[2].astype(np.float32)

    def targets(self):
        from embodied_control.lowlevel.composition import _quat_mul, _yaw_quat
        from embodied_control.lowlevel.contracts import CommandSample, RobotState

        row = self.take.step()
        bank = self.bank
        i, j = (self.index[row["skill_" + side]] + row["frame_" + side] for side in ("a", "b"))
        alpha = row["alpha"]
        latent = (1 - alpha) * bank["skill_latent"][i] + alpha * bank["skill_latent"][j]
        latent = latent + row["amplitude"] @ bank["directions"]
        side, frame = ("b", j) if alpha > .5 else ("a", i)
        ref = _quat_mul(_yaw_quat(row["yaw_offset_" + side]), bank["skill_root_quat"][frame])
        vector = np.r_[latent, 0., 1.].astype(np.float32)
        cmd = CommandSample(vector=vector, age_ticks=0, renewed=True,
                            terms={"latent_command": vector, "reference_root_quat_w": ref.astype(np.float32)})
        s = self.sensors
        state = RobotState((self.take.tick - 1) / 50, s.position, s.velocity, self.gravity, s.gyro, None, s.xyzw)
        obs = self.assembler.assemble(state, cmd, self.last)
        self.last = self.policy.run(None, {self.key: obs[None]})[0][0]
        if not np.isfinite(self.last).all():
            raise ValueError("nonfinite WMBPTT output")
        return self.action.decode(self.last)[0]
