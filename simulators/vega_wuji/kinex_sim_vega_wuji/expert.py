"""SIM_ONLY_PRIVILEGED_EXPERT: the ImitationLab teacher checkpoint v6_step_23592960.pt, fenced off.

The checkpoint is a PPO teacher ("imitation-vegawuji-teacher-v1"): an MLP 2784 -> 2048 -> 1024 -> 512 -> 54 whose
2784-wide observation contains privileged simulator state (object poses and the reference bank's future frames).
No such signal exists on the real robot, so by the hardware-readiness rule this module is SIMULATION-ONLY:

* nothing in the sensor packets, the executor, its primitives or any Habit loop imports it;
* it loads only when the environment sets VEGA_WUJI_SIM_ONLY_PRIVILEGED_EXPERT=1 (native.sh passes it through);
* it is meant for offline comparison and debugging, never as an input to control.

The backend's task programs never call it; they run from head depth, joint encoders and tactile normal force.
"""
import os

from . import assets

GATE = "VEGA_WUJI_SIM_ONLY_PRIVILEGED_EXPERT"
SIM_ONLY_PRIVILEGED_EXPERT = os.environ.get(GATE, "") == "1"


class PrivilegedExpertDisabled(RuntimeError):
    pass


def enabled():
    return os.environ.get(GATE, "") == "1"


def describe():
    """Checkpoint metadata (CPU only, no weights kept): identity, task, sizes. Requires the gate."""
    if not enabled():
        raise PrivilegedExpertDisabled(f"set {GATE}=1 to load the SIMULATION-ONLY privileged expert")
    import torch
    blob = torch.load(assets.expert_checkpoint(), map_location="cpu", weights_only=False)
    policy = blob["policy_state_dict"]
    first = policy["module.0.module.base.module.0.weight"]
    last = policy["module.0.module.base.module.6.weight"]
    meta = blob.get("imitationlab", {})
    return {"sim_only_privileged": True, "task": meta.get("task"), "policy": meta.get("policy"),
            "observation_size": int(first.shape[1]), "action_size": int(last.shape[0]),
            "env_frames": int(blob.get("cumulative_env_frames", 0)),
            "teacher_identity": dict(blob.get("teacher_identity", {}))}
