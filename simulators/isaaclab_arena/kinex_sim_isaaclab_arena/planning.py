"""Receding-horizon steering. All positions are in a local leg-odometry frame."""
import math

import numpy as np

from . import assets

BLOCK = 10
HORIZON = 6


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def preview(take):
    from imitation_experiments.system1.blocks import phase_features

    ahead = take.clone()
    ahead.plan_amp = ahead.plan_heading = ahead.plan_posture = None
    ahead.posture = 0.
    rows = [ahead.step() for _ in range(HORIZON * BLOCK)]
    sched = {k: np.array([row[k] for row in rows])
             for k in ("skill_a", "frame_a", "skill_b", "frame_b", "alpha")}
    return np.column_stack((phase_features(sched), np.zeros(len(rows))))


class Steering:
    def __init__(self, pack):
        import torch
        from g1sensorimotor.planner.spectral_mppi import SpectralMPPIConfig, SpectralMPPIPlanner
        from imitation_experiments.system1.execution_model import load_execution_model
        from imitation_experiments.system1.keypoints import KeyPoints

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable for spectral MPPI")
        self.device = torch.device("cuda:0")
        blob = torch.load(assets.MODEL, map_location=self.device, weights_only=True)
        model = load_execution_model(blob, device=self.device).eval().requires_grad_(False)
        self.planner = SpectralMPPIPlanner(
            model, KeyPoints().to(self.device).eval(), self.tensor(pack["directions"].T),
            self.tensor(pack["direction_bound"]), rate_max=math.radians(85) / 50,
            config=SpectralMPPIConfig(horizon=HORIZON, samples=256, iterations=4, seed=0),
            weights={"xy": 30., "facing": 6.})

    def tensor(self, value):
        import torch
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def solve(self, history, take, delta, facing, speed, turn):
        import torch
        from imitation_experiments.system1.frames import to_frame, yaw_of_state

        states = self.tensor(np.stack(history))
        local = to_frame(states, states[-1, :2], yaw_of_state(states[-1]))
        hist = torch.cat([local, local.new_zeros(10, 35)], -1)[None]
        phases = self.tensor(preview(take)).reshape(1, HORIZON, BLOCK, 14)
        times = np.arange(1, HORIZON * BLOCK + 1) / 50.
        fraction = np.minimum(1., times * speed / max(np.linalg.norm(delta), 1e-6))
        targets = {"xy": self.tensor(fraction[:, None] * delta).reshape(1, HORIZON, BLOCK, 2),
                   "facing": self.tensor(np.full((1, HORIZON, BLOCK), facing))}
        # The upper eight directions are reserved for the arm/waist overlay.
        mask = phases.new_zeros(1, HORIZON, BLOCK, 16)
        mask[..., :8] = 1.
        plan = self.planner.plan(hist, phases, mask, targets,
                                 heading_now=self.tensor([math.radians(take.heading_deg)]),
                                 posture_now=self.tensor([0.]), posture_mask=mask[..., 0] * 0,
                                 allow_heading=turn)
        edits = plan.u[0, :8].cpu().numpy()
        heading = plan.heading[0].cpu().numpy()
        if not np.isfinite(edits).all() or not np.isfinite(heading).all() or not math.isfinite(plan.cost):
            raise FloatingPointError("nonfinite MPPI plan")
        return edits, heading
