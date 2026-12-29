"""The IL campaign is operator-supplied. Never clone, install or rewrite it."""
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from kinex_sim.catalog import resolve

CAMPAIGN = Path("experiments/campaigns/2026-11-29-halo-tasks")
REALTIME = CAMPAIGN.parent / "2026-11-17-system1-spectral-mpc/realtime"
SCENE = Path("logs/halo_tasks/scene/halo_bedroom.xml")
BUNDLE = Path("logs/bones_hw_finetune/arm_bundles/final/bundle")
PACK = Path("logs/system1_spectral_mpc/realtime/pack_held_fast/composition.npz")
BANK = Path("data/bones_seed/reference_arrays/g1_bones_seed_sonic_full_129785_e714bbff_v1")
SHORT_GAIT = Path("source/imitation_experiments/imitation_experiments/system1/short_gait.py")
MODULES = ("halo_env", "run", "chain", "player", "stock", "skills", "spectral", "door_shuffle", "seat_staging")


def root():
    return Path(os.environ.get("HALO_IL_ROOT", "/home/fwu91/Documents/SL/IsaacLab-Imitation")).expanduser().resolve()


def fingerprint(base):
    digest = hashlib.sha256()
    for path in [*(CAMPAIGN / f"{name}.py" for name in MODULES), CAMPAIGN / "narrow_door_shuffle.npz",
                 REALTIME / "simple_adapter.py", REALTIME / "tracker_server.py", SHORT_GAIT,
                 BUNDLE / "manifest.json", PACK, SCENE, SCENE.with_suffix(".json")]:
        digest.update(hashlib.sha256((base / path).read_bytes()).digest())
    return digest.hexdigest()


def check_task(runtime, task):
    resolve("halo", task=task)
    base = root()
    if fingerprint(base) != "5ba63371da3f0a6f884ba88b9f79586d69a486d1f2331822895be9b0e3501110":
        raise ValueError(f"HALO campaign, scene, tracker manifest or spectral pack differs at {base}")
    manifest = json.loads((base / BUNDLE / "manifest.json").read_text())
    for model in ("policy.onnx", "encoder.onnx"):
        if hashlib.sha256((base / BUNDLE / model).read_bytes()).hexdigest() != manifest["files"][model]:
            raise ValueError(f"HALO tracker digest mismatch: {model}")
    scene = base / SCENE
    for node in ET.parse(scene).iter():
        if node.get("file") and not (scene.parent / node.get("file")).is_file():
            raise FileNotFoundError(node.get("file"))
    bank = base / BANK
    shape = json.loads((bank / "reference_arrays_manifest.json").read_text())["key"]["arrays"]["qpos"]["shape"]
    if (bank / "qpos.memmap").stat().st_size != 4 * shape[0] * shape[1]:
        raise ValueError(f"Incomplete stock reference bank at {bank}")


def prepare(runtime, task):
    check_task(runtime, task)
