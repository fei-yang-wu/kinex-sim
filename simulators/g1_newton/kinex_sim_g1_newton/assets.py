"""Read-only inputs of the G1 Newton backend.

The robot, the frozen final_rate03 tracker bundle and the stock clip bank come
from the operator's IsaacLab-Imitation checkout, as for HALO. They are read in
place and checked by digest; nothing here writes to them. The native backend
runs in ImitationLab's Isaac Lab 3.0 interpreter (Newton, MuJoCo-Warp, ovrtx).
"""
import hashlib
import json
import os
from pathlib import Path

from kinex_sim.catalog import resolve

IMITATIONLAB_PYTHON = Path(os.environ.get(
    "G1_NEWTON_PYTHON", "/home/fwu91/Documents/SL/ImitationLab/.pixi/envs/isaaclab/bin/python"))
IMITATIONLAB_MANIFEST = Path(os.environ.get(
    "G1_NEWTON_PIXI_MANIFEST", "/home/fwu91/Documents/SL/ImitationLab/pixi.toml"))
CAMPAIGN = Path("experiments/campaigns/2026-11-29-halo-tasks")
REALTIME = CAMPAIGN.parent / "2026-11-17-system1-spectral-mpc/realtime"
# The G1 of HALO's bedroom scene: Embodied-Control's model, the tracker's training body.
SCENE = Path("logs/halo_tasks/scene/halo_bedroom.xml")
BUNDLE = Path("logs/bones_hw_finetune/arm_bundles/final/bundle")
MOTION = ("player.py", "stock.py", "skills.py", "seat_staging.py")
SHORT_GAIT = Path("source/imitation_experiments/imitation_experiments/system1/short_gait.py")
INSPIRE = Path(os.environ.get(
    "G1_NEWTON_INSPIRE_MODEL", "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/"
    "robots/g1/g1_29dof_with_inspire_hand.xml"))
# NVIDIA vMaterials 2 MDL library (ovrtx resolves the MDL paths below it).
VMATERIALS = Path(os.environ.get("G1_NEWTON_VMATERIALS", "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/RoboEnv/.cache/simple/data/vMaterials_2/vMaterials_2"))
DIGEST = None  # set by check_task on first use and logged in the run's initialization


def root():
    return Path(os.environ.get("HALO_IL_ROOT", "/home/fwu91/Documents/SL/IsaacLab-Imitation")).expanduser().resolve()


def fingerprint(base=None):
    base = base or root()
    digest = hashlib.sha256()
    for path in [*(CAMPAIGN / name for name in MOTION), SHORT_GAIT, SCENE,
                 BUNDLE / "manifest.json", BUNDLE / "encoder.onnx", BUNDLE / "policy.onnx"]:
        digest.update(hashlib.sha256((base / path).read_bytes()).digest())
    digest.update(hashlib.sha256(INSPIRE.read_bytes()).digest())
    return digest.hexdigest()


def check_task(runtime, task):
    resolve("g1_newton", task=task)
    base = root()
    manifest = json.loads((base / BUNDLE / "manifest.json").read_text())
    for model in ("policy.onnx", "encoder.onnx"):
        if hashlib.sha256((base / BUNDLE / model).read_bytes()).hexdigest() != manifest["files"][model]:
            raise ValueError(f"final_rate03 {model} differs from its manifest at {base / BUNDLE}")
    if not IMITATIONLAB_PYTHON.is_file():
        raise ValueError(f"ImitationLab's Isaac Lab interpreter is missing: {IMITATIONLAB_PYTHON}")
    return fingerprint(base)


def prepare(runtime, task=None):
    """Nothing to fetch: every input is operator-supplied and read in place."""
    return check_task(runtime, task) if task else None


def runtime():
    """Generated files of this backend (stages): kinex-sim/.runtime/g1_newton."""
    return Path(os.environ.get("G1_NEWTON_RUNTIME", Path(__file__).resolve().parents[3] / ".runtime" / "g1_newton"))
