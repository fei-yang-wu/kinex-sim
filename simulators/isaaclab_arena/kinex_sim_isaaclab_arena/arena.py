"""G1 factories, read-only spectator, and offline Arena scoring."""
from dataclasses import asdict

import numpy as np


def _review_camera(head, task):
    from scipy.spatial.transform import Rotation

    eye = np.array([-.15, -1.4, .50])
    target = np.array([.12, .12, -.12])
    if task.startswith("g1_"):
        eye = np.array([-1.15, -2.05, 1.42])
        target = np.array([.36, .05, .71])
    if task in {"g1_halo_push", "g1_halo_goto", "g1_halo_sit"}:
        # Stay on the robot's side of the bedroom partition.
        eye = np.array([.35, -2.1, 1.45])
    if task == "g1_halo_crouch":
        eye, target = np.array([-2.1, -.35, 1.42]), np.array([0., .6, .7])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(forward, right), forward))
    camera = head.copy()
    camera.prim_path = "{ENV_REGEX_NS}/ReviewCamera"
    camera.offset.pos = tuple(eye.tolist())
    camera.offset.rot = tuple(Rotation.from_matrix(rotation).as_quat().tolist())
    camera.spawn.focal_length = 14.
    camera.spawn.clipping_range = (.05, 30.)
    return camera


def make(seed, contract=None, task="galileo_g1_locomanip_pick_and_place"):
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.assets.registries import EnvironmentRegistry
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import prepare_standalone_runtime

    prepare_standalone_runtime()
    from isaaclab_arena_environments.g1_benchmark.catalog import TASKS

    registry = EnvironmentRegistry()
    benchmark = TASKS[task]
    options = registry.get_environment_cfg_types()[task](enable_cameras=True)
    spec = registry.get_factory_type_for_cfg(options)().build(options)
    builder = ArenaEnvBuilder(spec, ArenaEnvBuilderCfg(num_envs=1, seed=seed))
    original = spec.env_cfg_callback

    def with_review_camera(cfg):
        cfg = original(cfg)
        cfg.scene.review_camera = _review_camera(cfg.scene.robot_head_cam, task)
        return cfg

    spec.env_cfg_callback = with_review_camera
    cfg, kwargs = builder.build_env_cfg()
    if contract is not None:
        _replace_controller(cfg, contract)
    env = builder.make_registered(cfg, kwargs)
    env.unwrapped.configure_episode_limit(1)
    env.reset()
    env.unwrapped.g1_benchmark = benchmark
    env.unwrapped.object_info = spec.object_info
    return env, spec.task.get_task_description()


def _replace_controller(cfg, contract):
    import re

    from isaaclab.envs.mdp import JointPositionActionCfg

    # Replace Pink's command, its private command echoes and its reset callback together.
    cfg.actions.g1_action = JointPositionActionCfg(asset_name="robot", joint_names=[".*"],
                                                    use_default_offset=False)
    cfg.observations.action = None
    cfg.observations.wbc.is_navigating = None
    cfg.observations.wbc.navigation_goal_reached = None
    cfg.events.reset_wbc_policy = None
    for name, actuator in cfg.scene.robot.actuators.items():
        if name == "hands":
            continue
        for field in ("stiffness", "damping"):
            gains = {joint: gain for joint, gain in zip(contract.isaac_joint_names, getattr(contract, field))
                     if any(re.fullmatch(expr, joint) for expr in actuator.joint_names_expr)}
            if not gains:
                raise ValueError(f"unmatched G1 actuator {name}")
            setattr(actuator, field, gains)


def rgb(env, name):
    pixels = env.unwrapped.scene[name].data.output["rgb"].torch[0, ..., :3]
    return np.ascontiguousarray(pixels.cpu().numpy())


class Audit:
    """Read the upstream progress snapshot without re-evaluating stateful predicates."""
    def __init__(self, env):
        self.low, self.high, self.tilt, self.steps = np.inf, -np.inf, 0., 0
        self.report = {}
        self.sample(env)

    def sample(self, env, info=None):
        # Galileo's world origin is at shelf height. These measurements are offline only.
        world = env.unwrapped
        data = world.scene["robot"].data
        height = float(data.root_link_pos_w.torch[0, 2]) - world.g1_benchmark.floor
        tilt = float(np.arccos(np.clip(-float(data.projected_gravity_b.torch[0, 2]), -1, 1)))
        self.low, self.high = min(self.low, height), max(self.high, height)
        self.tilt = max(self.tilt, tilt)
        self.steps += int(info is not None)
        progress = (info or {}).get("progress_tracking") or world.progress_tracker.get_progress_snapshot()
        state = progress["states"][0]
        terms = world.termination_manager
        flags = {k: bool(terms.get_term(k)[0]) if self.steps else False for k in terms.active_terms}
        success = bool(state.all_complete) and not any(
            value for k, value in flags.items() if k not in ("success", "time_out")
        )
        metrics = {k: value[0].item() for k, value in getattr(world, "_g1_metrics", {}).items()}
        self.report = dict(steps=self.steps, falls=int(flags["robot_fall"]),
                           min_height_m=self.low, max_height_m=self.high, max_tilt_rad=self.tilt,
                           success=success, is_success=success, subtask_progress=float(state.overall_score),
                           progress=asdict(state), predicates=[asdict(event) for event in progress["events"][0]],
                           terminations=flags, metrics=metrics, object_info=world.object_info)
