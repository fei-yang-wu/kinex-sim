"""G1 + Inspire RH56DFTP on NVIDIA Newton (MuJoCo-Warp), rendered with ovrtx RTPT: one 50 Hz tick per step.

Runs in ImitationLab's Isaac Lab 3.0 interpreter, as the native worker of
`worker.G1NewtonWorker`. Devices:

  g1            29 body joints (joint_state), execute_skill (JSON action),
                robot_state (pelvis odometry, joints, phase, optical camera
                poses from forward kinematics, the hands' tactile packet:
                per-zone normal force, centre of pressure and digit stall;
                no shear, no friction ratio), stop (the world's device stop
                ends the program and blends into a standing hold)
  camera_head   640x400 RGB-D, ovrtx Real-Time Path-Tracing, AgX display
  camera_chest  424x240 RGB-D
  world         now, wait, stop, reset and judge (the offline evaluator)

Hardware readiness: robot_state and every program input are signals the real
robot has. The judge (world/judge) reads simulator object poses and contact
identities; it is SIMULATION-ONLY, an offline evaluator that no program reads.
"""
import hashlib
import json
import os
from pathlib import Path

from greenlet import greenlet
import numpy as np

from kinex_sim.catalog import resolve
from kinex_sim.core import Action, ActionLayout, CommandGroup
from kinex_sim.core.devices import SpectatorView, device_inventory
from . import assets, motion, physics, procedural, programs, render, tasks
from . import manipulation as M
from . import model as robot_model

OPTICAL = np.diag([1., -1., -1.])
SPECTATORS = {"spectator_main": "follow", "spectator_aux": "overview"}
SKILLS = ("look", "pick", "place", "walk_to", "turn_to", "stand")


def _quat_wxyz(R):
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).ravel())
    return q


def pose(position, wxyz):
    return {"position_m": [float(v) for v in position], "orientation_xyzw": [float(v) for v in np.asarray(wxyz)[[1, 2, 3, 0]]]}


class Judge:
    """SIMULATION-ONLY offline evaluator (privileged object, prop and contact state). No program reads it.

    The primary measures are those of Wave 1 (target_object on target_mat). Each task's goal ``kind`` adds
    its own pass rule: ``sort`` (every object on its mat), ``fetch`` (lifted and still held at the end),
    ``button_fetch`` (button clicked, then the place), ``drawer_fetch`` (drawer opened, object held).
    "Lifted" means supported by the robot alone (or 4 cm above the start). Contact peaks are sampled every
    other tick (25 Hz)."""

    CATEGORIES = (("table", ("table", "cabinet", "console")), ("wall", ("wall", "partition")),
                  ("obstacle", ("obstacle", "occluder")))

    def __init__(self, episode, world):
        self.episode, self.world = episode, world
        self.goal = world["goal"]
        self.lifted = self.fall = False
        self.peak_grip_N = 0.
        self.names = [o["name"] for o in world["objects"]]
        self.start = {n: episode.object_pose(n)[0].copy() for n in self.names}
        self.lifted_any = dict.fromkeys(self.names, False)
        self.peaks = {"table": 0., "wall": 0., "obstacle": 0., "pedestrian": 0.}
        self.props = {p["name"]: 0. for p in world.get("props", ()) if p["joint"]["type"] == "prismatic"}
        self.pressed_before_lift = None
        self.ticks = 0
        self.people = {m["name"] for m in world["mannequins"]}
        self.history = []
        self.recent = {n: [] for n in self.names}     # positions over the last second (every 5 ticks)

    def sample(self, ctx):
        ep = self.episode
        check = self.ticks % 2 == 0
        if self.ticks % 5 == 0:
            for n in self.names:
                self.recent[n] = (self.recent[n] + [ep.object_pose(n)[0].copy()])[-10:]
        for n in self.names:
            if ep.object_pose(n)[0][2] > self.start[n][2] + .04 or (check and not self.lifted_any[n]
                                                                    and ep.carried(n)):
                self.lifted_any[n] = True
        self.lifted = self.lifted_any["target_object"]
        for name in self.props:
            self.props[name] = max(self.props[name], ep.prop_position(name))
        if self.goal.get("kind") == "button_fetch" and self.pressed_before_lift is None and self.lifted:
            self.pressed_before_lift = self.props["button"] >= self.world["props"][0]["joint"]["click"]
        if ctx.low >= 50:
            self.fall = True
        self.ticks += 1
        if self.ticks % 2:
            return
        robot = ep.robot_body_names
        for (a, b), f in ep.evaluation_contacts().items():
            if a not in robot:
                continue
            if b in self.people:
                self.peaks["pedestrian"] = max(self.peaks["pedestrian"], abs(f))
            elif b.startswith("world:"):
                label = b[6:]
                for cat, keys in self.CATEGORIES:
                    if label.startswith(keys):
                        self.peaks[cat] = max(self.peaks[cat], abs(f))

    def _mat(self, name):
        """A mat's centre and yaw now (a moving pad's current pose)."""
        ep = self.episode
        if name in ep.kinematic:
            p, q = ep.prop_pose(name)
            from .physics import yaw_of_wxyz
            return np.asarray(p, float), yaw_of_wxyz(np.asarray(q)[[3, 0, 1, 2]])
        box = next(b for b in self.world["static_boxes"] if b["name"] == name)
        return np.asarray(box["pos"], float), box.get("yaw", 0.)

    def placed(self, obj, mat):
        ep = self.episode
        p, q = ep.object_pose(obj)
        centre, yaw = self._mat(mat)
        half = next((b["half"] for b in self.world["static_boxes"] if b["name"] == mat), None)
        if half is None:
            half = next(pr["parts"][0]["half"] for pr in self.world["props"] if pr["name"] == mat)
        c, s = np.cos(yaw), np.sin(yaw)
        local = np.array([[c, s], [-s, c]]) @ (p[:2] - centre[:2])
        upright = float(1 - 2 * (q[0] ** 2 + q[1] ** 2))
        touching = {b for (a, b), f in ep.evaluation_contacts().items() if a == obj and f > .2}
        robot = touching & set(ep.robot_body_names)
        on_mat = bool(np.all(np.abs(local) <= np.asarray(half[:2])))
        speed = float(np.linalg.norm(ep.object_velocity(obj)[:3]))
        # At rest: the position stayed within 1 cm over the last second. The instantaneous speed is not
        # used: a placed cylinder can rock in a steady contact limit cycle (measured +-2 mm, 0.07 m/s)
        # without going anywhere.
        drift = max((float(np.linalg.norm(p - r)) for r in self.recent.get(obj, ())), default=0.)
        ok = on_mat and upright > .95 and not robot and drift < .01
        return {"placed_on_target": ok, "on_mat": on_mat, "upright_cos": upright, "released": not robot,
                "target_error_m": float(np.linalg.norm(p[:2] - centre[:2])), "object_speed_m_s": speed,
                "drift_1s_m": drift,
                "lifted": self.lifted_any[obj]}

    def held(self, obj):
        return self.episode.carried(obj)

    def measures(self):
        kind = self.goal.get("kind", "place")
        out = {"sim_only": True, "kind": kind, "falls": int(self.fall)}
        if kind in ("place", "button_fetch") or (kind == "sort"):
            pairs = self.goal.get("pairs", [["target_object", "target_mat"]])
            results = {o: self.placed(o, m) for o, m in pairs}
            first = results[pairs[0][0]]
            out.update(first)
            out["objects"] = results
            ok = all(r["placed_on_target"] and r["lifted"] for r in results.values())
        else:
            first = {"lifted": self.lifted, "held": self.held("target_object")}
            out.update(first)
            ok = first["lifted"] and first["held"]
        if kind == "button_fetch":
            out["button_max_travel_m"] = self.props["button"]
            out["button_clicked_before_lift"] = bool(self.pressed_before_lift)
            ok = ok and bool(self.pressed_before_lift)
        if kind == "drawer_fetch":
            out["drawer_max_open_m"] = self.props["drawer"]
            ok = ok and self.props["drawer"] >= self.goal["open_m"]
        if self.goal.get("distractors"):
            moved = [float(np.linalg.norm(self.episode.object_pose(n)[0][:2] - self.start[n][:2]))
                     for n in self.goal["distractors"]]
            out["distractor_max_displacement_m"] = max(moved)
        out["passed"] = bool(ok and not self.fall)
        return out

    def scene_metrics(self):
        """Offline scene evaluation: goal distances, contact peaks, falls, prop travel, scenario events."""
        ep = self.episode
        goal_distance = {}
        for o, m in self.goal.get("pairs", [["target_object", self.goal.get("mat")]]):
            if m is not None:
                goal_distance[o] = float(np.linalg.norm(ep.object_pose(o)[0][:2] - self._mat(m)[0][:2]))
        return {"sim_only": True, "object_goal_distance_m": goal_distance,
                "peak_contact_N": {k: round(v, 2) for k, v in self.peaks.items()},
                "falls": int(self.fall), "prop_max_travel_m": dict(self.props),
                "events": {k: e["t0"] for k, e in ep.events.items()}}


class G1NewtonSim:
    default_task = "g1_newton/pick-place-local"
    period = physics.PERIOD
    spectators = ()
    cameras = tuple(robot_model.CAMERAS)
    camera_rate_hz = float(os.environ.get("G1_NEWTON_CAMERA_HZ", 5.))
    actions = (Action("g1", "execute_skill", "custom_interfaces/action/Json"),)
    services = (("g1", "robot_state"), ("world", "judge"), ("world", "scene_eval_metrics"))
    resettable = True

    def __init__(self, *, max_steps=None, early_stop=False, render_enabled=None):
        self.max_steps, self.early_stop = max_steps, early_stop
        self.render_enabled = (os.environ.get("G1_NEWTON_RENDER", "1") != "0") if render_enabled is None \
            else render_enabled
        self.program = self.renderer = self.episode = None
        self._frames = {}
        self._follow = None
        self._stage_dir = None
        self._tp_cfg = None
        self._tp_checked_steps = -1000
        self._tp_flushed_count = 0
        self._tp_xforms, self._tp_times, self._tp_phases = [], [], []
        self.generation, self.stopped = 0, False

    # ------------------------------------------------------------- episode
    def load(self, task, seed):
        return self.reset(task, seed)

    def reset(self, task, seed, randomize=True):
        entry = resolve("g1_newton", task=task)[2]
        native = entry["native_task"]
        assets.check_task(None, native)
        self.close()
        world = procedural.generate(native, int(seed))
        self.world, self.task, self.seed, self.skill = world, native, int(seed), native
        self.episode = physics.Episode(world)
        self.ctx = motion.context(self.episode, world["start"]["xy"], world["start"]["yaw"])
        self.judge = Judge(self.episode, world)
        names = tuple(self.episode.joint_names[i] for i in self._joint_order())
        lower, upper = zip(*[self.episode.cpu.joint(n).range for n in names])
        self.layout = ActionLayout(names, (CommandGroup("g1", tuple(range(len(names))), lower, upper,
                                                         targets=False),))
        self.devices = device_inventory(self.layout, {n: n for n in self.cameras}, depth=self.cameras)
        self.description = {"instruction": world["instruction"]}
        self.initialization = {"split": world["split"], "seed": world["seed"], "skill": native,
                               "skills": [native, *SKILLS]}
        self.goals, self.stop, self.goal = {}, None, None
        self.steps, self.reward = 0, 0.
        self.done = self.success = self.completed = False
        self.metrics, self.history = {}, []
        self._randomize = randomize
        self._rng = np.random.default_rng(seed)
        self._frames = {}
        self._follow = None
        self._stage_dir = None
        self._tp_cfg = None
        self._tp_checked_steps = -1000
        self._tp_flushed_count = 0
        self._tp_xforms, self._tp_times, self._tp_phases = [], [], []
        if self.render_enabled:
            self._stage_dir = self._stage(world)
            self.renderer = render.Renderer(self._stage_dir)
            self.renderer.pose(self.episode)
            # Compile each onboard camera's RTX shaders now (20-30 s the first time), not inside the first
            # program step or camera frame.
            for camera in self.cameras:
                self.renderer.render(camera, 1)

    def _joint_order(self):
        # The catalog URDF's joint order (HALO's G1): Kinex's joint vector follows the MJCF body tree.
        cpu = self.episode.cpu
        return np.argsort([cpu.jnt_qposadr[cpu.joint(n).id] for n in self.episode.joint_names])

    def _stage(self, world):
        """Author the world's stage once per (world, renderer code) and reuse it."""
        here = Path(__file__).resolve().parent
        digest = hashlib.sha256(json.dumps(world, sort_keys=True).encode())
        for name in ("render.py", "model.py", "procedural.py", "worlds.py"):
            digest.update((here / name).read_bytes())
        base = Path(os.environ.get("G1_NEWTON_STAGES", assets.runtime() / "stages"))
        folder = base / f"{world['task']}-{world['seed']}-{digest.hexdigest()[:12]}"
        if not (folder / "bindings.json").exists():
            render.build_stage(world, folder, self.episode.cpu)
        return folder

    @property
    def time_s(self):
        return self.steps * self.period

    def state(self):
        q, v = self.episode.joints()
        order = self._joint_order()
        return q[order], v[order]

    # ------------------------------------------------------------- services
    def call(self, operation, request):
        if request != {}:
            raise ValueError("expected an empty object")
        if operation == "world/judge":
            self._flush_third_person_trace()
            return self.measures()
        if operation == "world/scene_eval_metrics":
            self._flush_third_person_trace()
            return {**_plain(self.judge.scene_metrics()), "task": self.task, "seed": self.seed,
                    "split": self.world["split"], "time_s": self.time_s,
                    "world_digest": hashlib.sha256(json.dumps(self.world, sort_keys=True).encode()).hexdigest()[:16],
                    "judge": self.judge.measures()}
        if operation != "g1/robot_state":
            raise ValueError(f"unknown service: {operation}")
        ep = self.episode
        p, wxyz = ep.base()
        q, v = self.state()
        hand_q, _ = ep.hand_joints()
        return {"time_s": self.time_s, "pelvis": pose(p, wxyz), "joints": list(self.layout.joint_names),
                "position_rad": q.tolist(), "velocity_rad_s": v.tolist(), "phase": self.ctx.phase,
                "cameras": {name: pose(*self.camera_pose(name)) for name in self.cameras},
                "hand_joints": list(ep.hand_names), "hand_joints_rad": hand_q.tolist(),
                "hand_targets_rad": ep.hand_targets.tolist(), "tactile": ep.tactile(),
                "tactile_left": ep.tactile("left"), "generation": self.generation, "stopped": self.stopped}

    # ------------------------------------------------------------- programs
    def start(self, operation, goal):
        if self.program is not None:
            self.end(operation, "replaced")
        self.goal = self.goals[operation] = {"status": None, "feedback": None, "result": None,
                                             "commands": {"g1": self.state()[0]}}
        if self.done or self.judge.fall:
            self.goal.update(status="aborted", result={"message": "requires a live episode"})
            return
        if not isinstance(goal, dict) or goal.get("skill") not in (self.skill, *SKILLS):
            self.goal.update(status="aborted",
                             result={"message": f"expected skill {self.skill} or one of {list(SKILLS)}"})
            return
        self.stopped = False
        if goal["skill"] == self.skill:
            if set(goal) - {"skill", "finish", "open_loop"}:
                self.goal.update(status="aborted", result={"message": "the task skill takes only finish, open_loop"})
                return
            sense = tasks.Sense(self)
            options = {"open_loop": True} if goal.get("open_loop") and self.task == "async_moving_target" else {}
            self.program = greenlet(lambda: programs.run(self.task, self.ctx, sense, self.world["instruction"],
                                                         **options))
            self._finish = goal.get("finish", True)
        else:
            if goal["skill"] == "look" and not self.render_enabled:
                self.goal.update(status="aborted", result={"message": "rendering is off"})
                return
            sense = tasks.Sense(self)
            self.program = greenlet(lambda: tasks.skill(self.ctx, sense, goal))
            self._finish = bool(goal.get("finish", False))
        # The program starts at the next step: its first act can be a head-camera render, which must not hold
        # up the goal's acceptance.
        self.ctx.controlled = True

    def end(self, operation, reason):
        """Stop: end the program at its current tick and blend into a standing hold. The arms hold their
        overlay, the hands keep their targets (an object stays held)."""
        if self.program is None:
            return
        self._release_program()
        self._hold()
        self.generation += 1
        self.stopped = True
        self.goal.update(status="aborted", result={"message": reason, "generation": self.generation})

    def _hold(self):
        ctx = self.ctx
        ctx.controlled = False
        ctx.set_phase("stand hold")
        ctx.player.switch(ctx.lib["idle"], 0, 10)

    def _resolve(self, outcome):
        outcome = outcome or {"success": False}
        self.history.append({k: v for k, v in outcome.items() if k != "log"})
        self.program = None
        self.ctx.controlled = False
        self.ctx.set_phase("idle")
        self.ctx.player.switch(self.ctx.lib["idle"], 0, 15)
        self.metrics = {"attempts": self.history}
        self.goal.update(status="succeeded" if outcome.get("success") else "aborted",
                         result={**_plain(outcome), "judge": self.measures()})
        if self._finish:
            self._finish_episode()

    def _finish_episode(self):
        measures = self.measures()
        self.success = bool(measures["passed"])
        self.completed = self.success
        self.reward = float(self.success)
        self.done = True
        self.stop = ("success", None) if self.success else ("failure", "fall" if self.judge.fall else "judge")

    def step(self, action):
        from skills import Fall

        if self.done:
            raise RuntimeError("episode is done")
        outcome = None
        try:
            if self.program is None:
                self.ctx.tick()
            else:
                outcome = self.program.switch()
                self.goal.update(feedback={"phase": self.ctx.phase, "step": self.steps + 1},
                                 commands={"g1": self.state()[0]})
        except (Fall, motion.Preempted):
            pass
        self.steps += 1
        self.episode.move_mannequins(self.time_s)
        self._maybe_capture_third_person()
        self.judge.sample(self.ctx)
        if self.judge.fall:
            self._release_program()
            self._finish_episode()
        elif self.program is not None and self.program.dead:
            self._resolve(outcome)
        if self.max_steps and self.steps >= self.max_steps:
            self.done = True

    def measures(self):
        return {**self.judge.measures(), "metrics": _plain(self.metrics), "split": self.world["split"]}

    # ------------------------------------------------------------- cameras
    def intrinsics(self, camera):
        w, h = robot_model.CAMERAS[camera][1]
        f = float(.5 * h / np.tan(np.radians(robot_model.CAMERAS[camera][2]) / 2))
        return w, h, f, f, (w - 1) / 2., (h - 1) / 2.   # pixel-index centre (ovrtx samples at u + 0.5)

    def camera_pose(self, camera):
        """Optical frame (x right, y down, z forward) of an onboard camera from forward kinematics."""
        d = self.episode.kinematics()
        cam = self.episode.cpu.camera(camera).id
        return d.cam_xpos[cam].copy(), _quat_wxyz(d.cam_xmat[cam].reshape(3, 3) @ OPTICAL)

    def sensor_frame(self, camera, steps=1):
        """RGB (AgX, uint8) and depth (m to the image plane, 0 where missing) of the current state."""
        key = (camera, self.steps, steps)
        if key not in self._frames:
            if self.renderer is None:
                w, h = robot_model.CAMERAS[camera][1]
                return np.zeros((h, w, 3), np.uint8), np.zeros((h, w), np.float32)
            self.renderer.pose(self.episode)
            out = self.renderer.render(camera, steps)
            depth = np.where(np.isfinite(out["depth"]), out["depth"], 0.).astype(np.float32)
            self._frames = {k: v for k, v in self._frames.items() if k[1] == self.steps}
            self._frames[key] = (render.agx_display(out["HdrColor"]), depth)
        return self._frames[key]

    def render(self, camera):
        return self.sensor_frame(camera)[0]

    def render_depth(self, camera):
        depth = self.sensor_frame(camera)[1].copy()
        if self._randomize:
            depth *= self._rng.normal(1., .005, depth.shape).astype(np.float32)
        return depth

    # ------------------------------------------------------------- spectators (simulation-only views)
    def configure_spectators(self, width=960, height=720, views=None):
        sizes = {name: render.RESOLUTION[name] for name in SPECTATORS}
        self.spectators = tuple(SpectatorView(name, source, *sizes[name]) for name, source in SPECTATORS.items()
                                if views is None or name in views)

    def _spectator_poses(self):
        p = self.episode.pose()
        # Dampen gait sway and pelvis yaw in simulated seconds, independent of
        # capture cadence. Watch the working hand from the robot's right.
        target = np.array([p[0], p[1], .80])
        yaw = float(p[3])
        if self._follow is not None:
            stamp, focus, angle = self._follow
            dt = self.time_s - stamp
            target = focus + (target - focus) * (1 - np.exp(-dt / .18))
            turn = np.arctan2(np.sin(yaw - angle), np.cos(yaw - angle))
            yaw = angle + turn * (1 - np.exp(-dt / .45))
        self._follow = self.time_s, target, yaw
        L, W, H = self.world["room"]["size"]
        eye = target + [2.2 * np.cos(yaw - 1.30), 2.2 * np.sin(yaw - 1.30), .55]
        eye[:2] = np.clip(eye[:2], .3, [L - .3, W - .3])
        corner = np.array([.35, .35, H - .35])
        return {"spectator_main": render.look_at(eye, target),
                "spectator_aux": render.look_at(corner, [L / 2, W / 2, .6])}

    def render_spectators(self):
        if self.renderer is None or not self.spectators:
            return {}
        poses = self._spectator_poses()
        frames = {}
        for view in self.spectators:
            self.renderer.set_camera(view.name, poses[view.name])
        self.renderer.pose(self.episode)
        for view in self.spectators:
            frames[view.name] = render.agx_display(self.renderer.render(view.name, 1)["HdrColor"])
        return frames

    def spectator_intrinsics(self, name):
        w, h = render.RESOLUTION[name]
        f = .5 * h / np.tan(np.radians(50.) / 2)
        return float(f), float(f), (w - 1) / 2., (h - 1) / 2.

    # ------------------------------------------------------------- teardown
    def _load_third_person_cfg(self):
        if self._tp_cfg is not None:
            return self._tp_cfg
        if self.steps - self._tp_checked_steps < 25 and self.steps > 1:
            return None
        self._tp_checked_steps = self.steps
        trace_env = os.environ.get("G1_NEWTON_THIRD_PERSON_TRACE", "").strip()
        if trace_env:
            self._tp_cfg = {"trace_out": trace_env, "every": int(os.environ.get("G1_NEWTON_THIRD_PERSON_EVERY", "25"))}
            return self._tp_cfg
        run_dir = os.environ.get("KINEX_SIM_RUN_DIR", "").strip()
        if run_dir:
            cfg_file = Path(run_dir) / "third_person_record.json"
            if cfg_file.is_file():
                try:
                    self._tp_cfg = json.loads(cfg_file.read_text())
                    return self._tp_cfg
                except Exception:
                    pass
        return None

    def spectator_xform(self):
        """Snapshot all links, objects and cameras for offline rendering without stepping RTX."""
        r = self.renderer
        d = self.episode.kinematics()
        if r._driver_ids is None:
            r._driver_ids = np.array([self.episode.cpu.body(n).id for n in r.meta["drivers"]])
        T = np.tile(np.eye(4), (len(r._driver_ids), 1, 1))
        for k, b in enumerate(r._driver_ids):
            T[k, :3, :3] = d.xmat[b].reshape(3, 3)
        T[:, :3, 3] = d.xpos[r._driver_ids]
        links = T @ r.corrections
        q = self.episode.body_q()
        index = {**self.episode.objects, **self.episode.kinematic, **self.episode.props}
        bodies = np.tile(np.eye(4), (len(r.body_names), 1, 1))
        for k, name in enumerate(r.body_names):
            x, y, z, qx, qy, qz, qw = q[index[name]]
            bodies[k, :3, :3] = render.rotation([qw, qx, qy, qz])
            bodies[k, :3, 3] = (x, y, z)
        cam_T = dict(r.camera_T)
        for name in render.ONBOARD:
            cam_T[name] = r.onboard_pose(self.episode, name)
        poses = self._spectator_poses()
        for name, mat in poses.items():
            if name in cam_T:
                cam_T[name] = mat
        cams = np.array([cam_T[n] for n in r.cameras])
        world = np.concatenate([links, bodies, cams])
        return np.ascontiguousarray(world.transpose(0, 2, 1), dtype=np.float32)

    def _maybe_capture_third_person(self):
        if self.renderer is None or self.episode is None:
            return
        cfg = self._load_third_person_cfg()
        if not cfg:
            return
        every = max(1, int(cfg.get("every", 25)))
        if (self.steps - 1) % every != 0:
            return
        self._tp_xforms.append(self.spectator_xform())
        self._tp_times.append(float(self.time_s))
        self._tp_phases.append(str(self.ctx.phase))

    def _flush_third_person_trace(self):
        if not self._tp_cfg or not self._tp_xforms or len(self._tp_xforms) == self._tp_flushed_count:
            return
        out_path = Path(self._tp_cfg["trace_out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(".tmp.npz")
        np.savez(
            tmp_path,
            xforms=np.stack(self._tp_xforms, axis=0),
            times_s=np.asarray(self._tp_times, dtype=np.float32),
            phases=np.asarray(self._tp_phases),
            stage_dir=np.asarray(str(self._stage_dir or "")),
            task=np.asarray(str(self.task or "")),
            seed=np.asarray(int(self.seed)),
        )
        os.replace(tmp_path, out_path)
        self._tp_flushed_count = len(self._tp_xforms)

    def _release_program(self):
        if self.program is not None and not self.program.dead:
            self.program.throw()
        self.program = None

    def close(self):
        self._flush_third_person_trace()
        self._release_program()
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def _plain(value):
    """JSON-friendly copies of program outcomes (numpy scalars and arrays to Python values)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
