"""The world node's g1_newton backend: a proxy for Newton + ovrtx in ImitationLab's Isaac Lab 3.0 worker.

The manifest's `native_environment` can name only a kinex-sim Pixi environment.
Newton 1.8, MuJoCo-Warp, ovrtx 0.6 and Isaac Lab 3.0 live in ImitationLab's
Pixi environment instead, so this proxy passes that interpreter to
`WorkerBackend` explicitly (its `python` and `env` arguments), with a clean
environment: no Pixi, ament or colcon variables of the ROS side.
KINEX_SIM_NATIVE_ENVIRONMENT still overrides both, as for every worker.
"""
import os

from kinex_sim.core.worker import WorkerBackend


def imitationlab_environment():
    from kinex_sim.provisioning.environment import INHERITED
    from kinex_sim_g1_newton.assets import IMITATIONLAB_PYTHON
    env = {key: value for key, value in os.environ.items()
           if key not in INHERITED and not key.startswith(("PIXI_", "AMENT_", "COLCON_", "CONDA_", "ROS_"))
           and key not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH")}
    for key in ("ROS_HOME", "ROS_LOG_DIR"):
        if key in os.environ:
            env[key] = os.environ[key]
    env["PATH"] = os.pathsep.join(part for part in os.environ.get("PATH", "").split(os.pathsep)
                                  if "/.pixi/envs/" not in part)
    env.setdefault("OVRTX_SKIP_USD_CHECK", "1")
    return str(IMITATIONLAB_PYTHON), env


class G1NewtonWorker(WorkerBackend):
    simulator = "g1_newton"
    target = "kinex_sim_g1_newton.backend:G1NewtonSim"
    # ovrtx and the Newton solver release the GPU within seconds; allow for a slow shutdown.
    close_timeout_s = 60.

    def __init__(self, *, python=None, env=None, **options):
        if python is None and not os.environ.get("KINEX_SIM_NATIVE_ENVIRONMENT"):
            python, env = imitationlab_environment()
        super().__init__(python=python, env=env, **options)

    def measures(self):
        """The offline judge's verdict (G1NewtonSim.measures; simulation-only)."""
        return self._call("measures")
