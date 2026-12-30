"""Keep Isaac Lab, CUDA libraries and WBC imports out of the ROS process."""
import os

from kinex_sim.core.worker import WorkerBackend
from kinex_sim.provisioning.environment import INHERITED

from . import assets


def native_environment():
    env = {k: v for k, v in os.environ.items()
           if k not in INHERITED and k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "VIRTUAL_ENV")
           and not k.startswith(("PIXI_", "AMENT_", "COLCON_", "CONDA_", "ROS_", "RMW_", "CYCLONEDDS_"))}
    # Lab mirrors USDs under tempfile.gettempdir(). Reuse the native cache across launches.
    env.pop("TMPDIR", None)
    env["PATH"] = os.pathsep.join([str(assets.PYTHON.parent)] + [
        p for p in os.environ["PATH"].split(os.pathsep) if "/.pixi/" not in p and "/.venv/" not in p])
    env.update(OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y", LW_API_ENDPOINT="https://api-dev.lightwheel.net",
               CONDA_PREFIX=str(assets.PYTHON.parents[1]), PYTHONNOUSERSITE="1")
    return str(assets.PYTHON), env


class IsaacLabArenaWorker(WorkerBackend):
    simulator = "isaaclab_arena"
    target = "kinex_sim_isaaclab_arena.backend:IsaacLabArenaSim"
    close_timeout_s = 60.

    def __init__(self, *, python=None, env=None, **options):
        if python is None and not os.environ.get("KINEX_SIM_NATIVE_ENVIRONMENT"):
            python, env = native_environment()
        super().__init__(python=python, env=env, **options)
