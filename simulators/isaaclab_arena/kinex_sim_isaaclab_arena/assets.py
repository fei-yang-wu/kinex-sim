"""Pinned, read-only sources shared by the provisioner and native worker."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from kinex_sim.catalog import resolve

PROJECT = Path(__file__).resolve().parents[3]
ARENA = PROJECT / "third_party/isaaclab_arena"
PYTHON = ARENA / ".pixi/envs/default/bin/python"
PIN = "98bb3f77532c633fdbc59965ef05ccb690fc0cd2"
LAB_PIN = "2fa6806ba3b2e90c69406acd766c3d863a1e8358"
IL = Path(os.environ.get("ARENA_IL_ROOT", Path.home() / "Documents/SL/IsaacLab-Imitation"))
AGENTIC = Path(os.environ.get("ARENA_AGENTIC_ROOT", PROJECT.parent / "agentic"))
EC = AGENTIC / "external/Embodied-Control/src"
EXPERIMENTS = IL / "source/imitation_experiments"
BUNDLE = IL / "logs/bones_hw_finetune/arm_bundles/final/bundle"
PACK = IL / "logs/system1_spectral_mpc/realtime/pack_held_fast"
MODEL = IL / "logs/system1_spectral_mpc/e21b_model_turns/model.pt"
TASK = "isaaclab_arena/galileo-g1-locomanip-pick-and-place"


def check_task(runtime, task):
    resolve("isaaclab_arena", task=task)
    for repo, pin in ((ARENA, PIN), (ARENA / "submodules/IsaacLab", LAB_PIN)):
        if not (repo / ".git").exists() or subprocess.check_output(
                ["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip() != pin:
            raise ValueError(f"Expected {repo} at {pin}")
        if subprocess.check_output(["git", "-C", repo, "status", "--porcelain", "-uno"]):
            raise ValueError(f"Tracked upstream changes in {repo}")
    for path in (PYTHON, PYTHON.with_name("isaaclab"), EC / "embodied_control/lowlevel/live_take.py",
                 EXPERIMENTS / "imitation_experiments/system1/execution_model.py",
                 AGENTIC / "g1sensorimotor/planner/spectral_mppi.py"):
        if not path.is_file():
            raise ValueError(f"Missing Arena dependency {path}")
    manifest = BUNDLE / "manifest.json"
    files = json.loads(manifest.read_text())["files"]
    expected = {
        manifest: "c5f8914745f5310215ad297a6f7c6551e21c81737b0538ce22fa75e0aa7bcdcd",
        PACK / "composition.json": "5ccdbd05ab36bc420abc0310be3859f24d8308d972c71a17d882e538baad81d9",
        PACK / "composition.npz": "54a66421e8b240f397bef26a4e3feb7799049c690a16462976b672c7877145d6",
        MODEL: "006afe1f6849b0e02bb3803da214cd912db41328bcb346b17cd600d9a8503c68",
        **{BUNDLE / name: files[name] for name in ("encoder.onnx", "policy.onnx")},
    }
    for path, digest in expected.items():
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected controller artifact {path}")
    return PIN


def prepare(runtime, task=None):
    return check_task(runtime, task or TASK)
