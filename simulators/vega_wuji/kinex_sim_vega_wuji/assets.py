"""Read-only inputs of the Vega 1U + Wuji Hand 2.1 backend.

The spectral38 input bundle (robot assets, scene USDs, the packed reference bank
vega_wuji_oakink2_slots@4d176b1c5a6d), the arm safety field and the V6 PPO
checkpoint were copied from MEL07876D into ``kinex-sim/.cache/vega_wuji``. They
are read in place; nothing here writes to them. ``scenes.json`` names each
clip's scene USD by an absolute path of the machine that packed it: ``scene_usd``
rebases it onto the local bundle (as ``spectral_bank.prepare`` does).
"""
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IMITATIONLAB_PYTHON = Path(os.environ.get(
    "VEGA_WUJI_PYTHON", "/home/fwu91/Documents/SL/ImitationLab/.pixi/envs/isaaclab/bin/python"))


def cache():
    return Path(os.environ.get("VEGA_WUJI_CACHE", ROOT / ".cache" / "vega_wuji")).expanduser().resolve()


def spectral38():
    return cache() / "spectral38_input"


def bank():
    return spectral38() / "vega_wuji_oakink2_slots@4d176b1c5a6d"


def robot_usd():
    return spectral38() / "assets" / "vega_wuji" / "vega1u_wuji2_selfcollide.usda"


def arm_field():
    return cache() / "arm_field.npz"


def expert_checkpoint():
    """V6 PPO (SIMULATION-ONLY privileged expert; see expert.py)."""
    return cache() / "v6_step_23592960.pt"


# NVIDIA vMaterials 2 (ovrtx resolves the MDL paths below it), as for g1_newton.
VMATERIALS = Path(os.environ.get("VEGA_WUJI_VMATERIALS", "/home/fwu91/Documents/AgenticRobotics/agentic/upstream/"
                                 "RoboEnv/.cache/simple/data/vMaterials_2/vMaterials_2"))


@lru_cache(maxsize=1)
def scenes():
    return json.loads((bank() / "scenes.json").read_text())


def scene_usd(clip):
    """The clip's scene USD in the local bundle (the packed path is rebased by file name)."""
    packed = Path(scenes()["clips"][clip]["scene_usd"])
    local = spectral38() / packed.name
    if not local.is_file():
        raise FileNotFoundError(f"{clip}: scene {packed.name} is missing from {spectral38()}")
    return local


def clip_reference(clip):
    """The clip's reference: IK joint targets (T, 54; bank joint order), the object's reference pose
    (T, 7) and the robot base pose of the recording scene (xyz + xyzw)."""
    import numpy as np
    z = np.load(spectral38() / f"{clip}.orig.npz")
    return {"targets": z["targets"].astype(np.float64), "object": z["ref"].astype(np.float64),
            "joint": z["jref"].astype(np.float64), "robot": z["robot"].reshape(-1)[:7].astype(np.float64)}


def joint_names():
    """The bank's 54 joint names: [0..6] L arm, [7..26] left Wuji, [27..33] R arm, [34..53] right Wuji."""
    manifest = json.loads((bank() / "reference_arrays_manifest.json").read_text())
    return tuple(manifest["key"]["joint_names"])


REQUIRED = ("robot", "arm_field", "bank")


def check_task(runtime, task):
    from kinex_sim.catalog import resolve
    resolve("vega_wuji", task=task)
    missing = [str(p) for p in (robot_usd(), arm_field(), bank() / "scenes.json") if not p.is_file()]
    if missing:
        raise ValueError(f"vega_wuji inputs are missing: {missing}")
    if not IMITATIONLAB_PYTHON.is_file():
        raise ValueError(f"ImitationLab's Isaac Lab interpreter is missing: {IMITATIONLAB_PYTHON}")
    return fingerprint()


def fingerprint():
    digest = hashlib.sha256()
    for path in (robot_usd(), bank() / "scenes.json", bank() / "reference_arrays_manifest.json"):
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def prepare(runtime, task=None):
    """Every input is operator-supplied and read in place. The program runner needs greenlet, which the
    Isaac Lab interpreter lacks: it is installed into kinex-sim/.runtime/vega_wuji (on the worker's path)."""
    ensure_greenlet()
    return check_task(runtime, task) if task else None


def ensure_greenlet():
    import shutil
    import subprocess
    target = globals()["runtime"]()
    if (target / "greenlet").is_dir():
        return
    target.mkdir(parents=True, exist_ok=True)
    sibling = ROOT / ".runtime" / "g1_newton" / "greenlet"
    if sibling.is_dir():
        shutil.copytree(sibling, target / "greenlet")
        return
    subprocess.run([str(IMITATIONLAB_PYTHON), "-m", "pip", "install", "--no-deps", "--target", str(target),
                    "greenlet"], check=True)


def runtime():
    """Generated files of this backend (render stages): kinex-sim/.runtime/vega_wuji."""
    return Path(os.environ.get("VEGA_WUJI_RUNTIME", ROOT / ".runtime" / "vega_wuji"))
