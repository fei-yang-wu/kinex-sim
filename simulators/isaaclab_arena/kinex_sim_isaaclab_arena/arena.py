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
    if task in {"g1_room_transfer", "g1_bimanual_box", "g1_shelf_height", "g1_obstacle_slalom",
                "g1_async_dynamic_obstacle", "g1_async_moving_target"}:
        eye, target = np.array([-1.5, -3.65, 2.12]), np.array([-.95, 0., .64])
    if task == "g1_halo_goto":
        eye, target = np.array([1.5, -3.8, 2.42]), np.array([1.4, 0., .6])
    if task == "g1_halo_sit":
        eye, target = np.array([1.98, -1.14, 1.42]), np.array([.34, .42, .67])
    if task in {"g1_press_button", "g1_push_button_fetch", "g1_pick_place_local", "g1_clutter_pick", "g1_lift_object"}:
        eye, target = np.array([.75, -1.92, 1.6]), np.array([.3, 0., .72])
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(forward, right), forward))
    camera = head.copy()
    camera.prim_path = "{ENV_REGEX_NS}/ReviewCamera"
    camera.data_types = ["rgb"]
    camera.width = 960
    camera.height = 720
    camera.offset.pos = tuple(eye.tolist())
    camera.offset.rot = tuple(Rotation.from_matrix(rotation).as_quat().tolist())
    camera.spawn.focal_length = 14.
    camera.spawn.clipping_range = (.05, 30.)
    camera.render_settings = {
        **dict(getattr(camera, "render_settings", {}) or {}),
        "omni:rtx:rendermode": ("Token", "RealTimePathTracing"),
        "omni:rtx:rtpt:spp": ("Int", 4),
        "omni:rtx:rtpt:maxBounces": ("UInt", 6),
        "omni:rtx:pt:denoising:enabled": ("Bool", True),
        "omni:rtx:pt:denoising:optix:temporal": ("Bool", False),
    }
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
        # Offline instrumentation only. Exclude the intended foot/floor contact.
        from isaaclab.sensors import ContactSensorCfg
        for item in benchmark.items:
            if item.role == "background" or item.category in ("zone", "floor", "bin", "room"):
                continue
            path = item.name
            if item.name == "button":
                path += "/(base|slider)"
            elif item.name == "drawer":
                path += "/Geometry/(Carcass|Drawer_[1-4]_1)"
            elif item.name == "brown_box":
                path = spec.scene.assets[item.name].get_contact_sensor_prim_path().split("{ENV_REGEX_NS}/")[-1]
            setattr(cfg.scene, "audit_" + item.name, ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/" + path,
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Robot/.*"]))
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


def depth(env, name):
    raw = env.unwrapped.scene[name].data.output["distance_to_image_plane"].torch[0]
    if raw.ndim == 3:
        raw = raw[..., 0]
    arr = raw.cpu().numpy().astype(np.float32, copy=False)
    arr = np.where(np.isfinite(arr) & (arr > 0.0), arr, 0.0).astype(np.float32)
    return np.ascontiguousarray(arr)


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


def add_judge_fields(report):
    """Expose evaluator diagnostics from one saved snapshot, without a second physics read."""
    m = report["metrics"]
    for key in ("door_or_wall_contact_max_N", "table_contact_max_N", "placed_on_target",
                "on_mat", "drift_1s_m", "object_speed_m_s", "lifted", "released", "held",
                "button_clicked_before_lift", "button_max_travel_m", "drawer_max_open_m",
                "distractor_max_displacement_m", "reference_passed"):
        if key in m:
            report[key] = m[key]
    if report["task"].startswith("g1_halo_"):
        report["hip_top_mean_N"] = m.get("hip_top_mean_N") if m.get("seat_window_full") else None
    if "peak_table_N" in m:
        report["peak_contact_N"] = {k: round(m[f"peak_{k}_N"], 2)
                                    for k in ("table", "obstacle", "wall", "pedestrian")}
    passed = bool(report["is_success"])
    report["arena_passed"] = passed
    report["passed"] = passed
    report["success"] = passed
    report["is_success"] = passed
    if "reference_passed" in m:
        ref = bool(m["reference_passed"])
        report["reference_passed"] = ref
        report["reference"] = {"passed": ref, "falls": report["falls"]}
        report["scoring_disagreement"] = bool(ref != passed)
    else:
        report["scoring_disagreement"] = False
