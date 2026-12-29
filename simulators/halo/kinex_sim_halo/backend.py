"""One 50 Hz HALO control tick per Kinex-Sim step, including waits and holds."""
import os

os.environ.setdefault("MUJOCO_GL", "egl")

from greenlet import greenlet
import mujoco
import numpy as np

from kinex_sim.catalog import resolve
from kinex_sim.core import Action, ActionLayout, CommandGroup
from kinex_sim.core.devices import device_inventory, spectator_views
from kinex_sim.core.mujoco_rendering import refresh, render_depth
from . import assets, campaign, dexterous, locomanip, trajectory
from .scoring import Evidence


OPTICAL = np.diag([1., -1., -1.])
SPECTATORS = (("third_person", "follow"), ("overview", "overview"))


class _HaloSpectatorRenderer:
    """Free cameras with the campaign's per-view bedroom wall cutaway."""

    def __init__(self, env, views):
        self.env = env
        self.views = {v.name: v for v in views}
        self._look = None
        self.camera = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[3:5] = 0
        self.scene = mujoco.MjvScene(env.m, maxgeom=10000)
        width, height = max(v.width for v in views), max(v.height for v in views)
        self.context = None
        self.gl = mujoco.GLContext(width, height)
        try:
            self.gl.make_current()
            self.context = mujoco.MjrContext(env.m, mujoco.mjtFontScale.mjFONTSCALE_100)
            mujoco.mjr_resizeOffscreen(width, height, self.context)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_OFFSCREEN, self.context)
        except BaseException:
            self.close()
            raise

    def intrinsics(self, name):
        view = self.views[name]
        focal = .5 * view.height / np.tan(np.deg2rad(self.env.m.vis.global_.fovy) / 2)
        return float(focal), float(focal), (view.width - 1) / 2., (view.height - 1) / 2.

    def capture(self):
        self.gl.make_current()
        return {name: self._frame(view) for name, view in self.views.items()}

    def _frame(self, view):
        m, d, cam = self.env.m, self.env.d, self.camera
        cam.azimuth = 135.
        if view.source == "follow":
            p = np.array([d.qpos[0], d.qpos[1], .75])
            self._look = p if self._look is None else .9 * self._look + .1 * p
            cam.lookat[:] = self._look
            cam.elevation, cam.distance = -28., 4.6
            if "target_pad" in self.env.layout:
                pad = self.env.layout["target_pad"]["pos"]
                cargo = "dex_object" if "dex_object" in self.env.layout else "carry_box"
                cam.lookat[:] = .60*self._look + .25*d.body(cargo).xpos + .15*np.array(pad)
                cam.azimuth, cam.elevation, cam.distance = 148., -26., 3.2
        else:
            cam.lookat[:] = [4.9, 2.9, .7]
            cam.elevation, cam.distance = -42., 7.2

        az, el = np.radians([cam.azimuth, cam.elevation])
        eye = cam.lookat - cam.distance * np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        rx, ry = self.env.room
        hide = {"x0": eye[0] < .6, "x1": eye[0] > rx - .6, "y0": eye[1] < .6, "y1": eye[1] > ry - .6}
        groups = m.geom_group.copy()
        try:
            for side, geoms in self.env.side_geoms.items():
                m.geom_group[geoms] = 4 if hide[side] else 0
            mujoco.mjv_updateScene(m, d, self.opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, self.scene)
        finally:
            # The scene now owns the visible geometry, even while pixels are read.
            m.geom_group[:] = groups
        rect = mujoco.MjrRect(0, 0, view.width, view.height)
        rgb = np.empty((view.height, view.width, 3), dtype=np.uint8)
        mujoco.mjr_render(rect, self.scene, self.context)
        mujoco.mjr_readPixels(rgb, None, rect, self.context)
        return np.ascontiguousarray(rgb[::-1])

    def close(self):
        if self.gl is not None:
            self.gl.make_current()
            if self.context is not None:
                self.context.free()
                self.context = None
            self.gl.free()
            self.gl = None


def pose(position, wxyz):
    return {"position_m": position.tolist(), "orientation_xyzw": wxyz[[1, 2, 3, 0]].tolist()}


class HaloSim:
    default_task = "halo/door"
    period = .02
    spectators = ()
    cameras = tuple(locomanip.CAMERAS)
    camera_rate_hz = 10.
    actions = (Action("g1", "execute_skill", "custom_interfaces/action/Json"),)
    services = (("g1", "robot_state"), ("g1", "scene_state"), ("world", "judge"))
    resettable = True

    def __init__(self, *, max_steps=None, early_stop=False):
        self.max_steps, self.early_stop = max_steps, early_stop
        self.program = self._spectator = self._trajectory = None
        self._renderers = {}

    def load(self, task, seed):
        return self.reset(task, seed)

    def reset(self, task, seed, randomize=True):
        entry = resolve("halo", task=task)[2]
        native = entry["native_task"]
        assets.check_task(None, native)
        manipulation = native in locomanip.TASKS
        dexterity = native in dexterous.TASKS
        if manipulation:
            evidence = locomanip.LocomanipEvidence(native)
        else:
            evidence = dexterous.DexterousEvidence(native) if dexterity else Evidence()
        ctx, instruction, params = campaign.initialize(assets.root(), native, seed, evidence)
        # The tracker interleaves left and right joints. Kinex's joint vector
        # follows the exported MuJoCo subtree (URDF document order).
        order = np.argsort(ctx.env.qadr)
        bank = ctx.env.tracker.contract()["isaac_joint_names"]
        names = tuple(bank[i] for i in order)
        ranges = [ctx.env.m.joint(n).range for n in names]
        lower, upper = zip(*ranges)
        group = CommandGroup("g1", tuple(range(len(names))), lower, upper, targets=False)
        layout = ActionLayout(names, (group,))
        self.close()
        self.task, self.seed, self.skill = native, seed, entry["id"].split("/")[1]
        self.ctx, self.env, self.params = ctx, ctx.env, params
        self.evidence, self.metrics = evidence, {}
        self.manipulation, self.dexterity = manipulation, dexterity
        self._randomize = randomize
        self._rng = np.random.default_rng(seed)
        self.description = {"instruction": instruction}
        self.initialization = {"layout": self.env.layout, "skill": self.skill}
        self.layout = layout
        self.devices = device_inventory(layout, {name: name for name in self.cameras}, depth=self.cameras)
        self.qadr, self.vadr = self.env.qadr[order], self.env.vadr[order]
        self._leg_fk = None
        self.goals = {}
        self.stop = None
        self.steps = 0
        self.reward = 0.
        self.completed = self.done = self.success = False
        self.started = False
        self.stage_history = []
        self.chain_done = 0
        self._goal_mode = self._goal_subtask = None
        self._goal_finish = False
        if self.spectators:
            self._spectator = _HaloSpectatorRenderer(self.env, self.spectators)
        # Simulation-only offline cinema replay; opt-in, never read by control.
        self._trajectory = trajectory.from_environment(self.env, native, seed, self.period)

    @property
    def time_s(self):
        return self.steps * self.period

    def state(self):
        d = self.env.d
        return d.qpos[self.qadr], d.qvel[self.vadr]

    def _support_height(self, joints, orientation):
        """Pelvis height above the lowest sole, assuming stance. Encoders + IMU orientation only."""
        m = self.env.m
        if self._leg_fk is None:
            feet = [m.body(side + "_ankle_roll_link").id for side in ("left", "right")]
            soles = np.flatnonzero(np.isin(m.geom_bodyid, feet) &
                                   (m.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE))
            if not len(soles):
                raise ValueError("HALO robot model has no sole sphere geometry")
            self._leg_fk = mujoco.MjData(m), soles
        scratch, soles = self._leg_fk
        scratch.qpos[:3] = 0
        scratch.qpos[3:7] = orientation
        scratch.qpos[self.qadr] = joints
        mujoco.mj_kinematics(m, scratch)
        body = m.geom_bodyid[soles]
        z = scratch.xpos[body, 2] + (scratch.xmat[body, 6:9] * m.geom_pos[soles]).sum(axis=1)
        return float(np.max(m.geom_size[soles, 0] - z))

    def _hands(self):
        d, ids = self.env.d, self.env.m.actuator_trnid[self.env.hand_actuators, 0]
        # "tactile" is what an Inspire RH56DFTP measures. "sim_eval" holds the
        # offline judge's object-filtered forces: never an input to control.
        return {"tactile": self.env.tactile.snapshot(),
                "hand_joints": dexterous.hand_actuators(),
                "hand_joints_rad": d.qpos[self.env.m.jnt_qposadr[ids]].tolist(),
                "hand_targets_rad": self.env.hand_targets.tolist(),
                "sim_eval": {"finger_contacts_N": self.evidence.hand()}}

    def call(self, operation, request):
        if request != {}:
            raise ValueError("expected an empty object")
        env, d = self.env, self.env.d
        if operation == "world/judge":
            return self.measures()
        if operation == "g1/robot_state":
            q, v = self.state()
            return {"time_s": self.time_s, "pelvis": pose(d.qpos[:3], d.qpos[3:7]),
                    "support_height_fk_m": self._support_height(q, d.qpos[3:7]),
                    "joints": self.layout.joint_names, "position_rad": q.tolist(), "velocity_rad_s": v.tolist(),
                    "phase": self.ctx.phase, "contacts_N": self.evidence.contacts,
                    "cameras": {name: pose(*self.camera_pose(name)) for name in self.cameras},
                    "box_contacts_N": self.evidence.forces.copy() if self.manipulation else {},
                    **(self._hands() if self.dexterity else {})}
        if operation != "g1/scene_state":
            raise ValueError(f"unknown service: {operation}")
        bodies = {"door": "door_leaf", "box": "box_object"}
        objects = {}
        for name in env.layout:
            body = d.body(bodies.get(name, name))
            objects[name] = pose(body.xpos, body.xquat)
        return {"time_s": self.time_s, "layout": env.layout, "objects": objects, "skill": self.skill,
                "contacts_N": self.evidence.contacts, "peak_contacts_N": self.evidence.peaks,
                "pelvis": pose(d.qpos[:3], d.qpos[3:7]), "phase": self.ctx.phase,
                "stage_history": list(self.stage_history)}

    def start(self, operation, goal):
        import chain

        if self.program is not None:
            self.end(operation, "replaced")
        self.goal = self.goals[operation] = {
            "status": None, "feedback": None, "result": None, "commands": {"g1": self.state()[0]}}
        if self.done or self.evidence.fall is not None:
            self.goal.update(status="aborted", result={"message": "requires a live episode"})
            return

        if goal == {"skill": self.skill}:
            self._goal_mode, self._goal_subtask, self._goal_finish = "legacy", None, False
            if self.manipulation or self.dexterity:
                self.program = greenlet((dexterous if self.dexterity else locomanip).execute)
                args = self.ctx, self.evidence
            else:
                self.program = greenlet(campaign.execute)
                args = self.ctx, self.task, self.params, self.evidence
        elif ((self.manipulation and locomanip.valid_goal(goal))
              or (self.dexterity and dexterous.valid_goal(goal))):
            self._goal_mode, self._goal_subtask = "subtask", goal["subtask"]
            self._goal_finish = goal.get("finish", False)
            self.program = greenlet((dexterous if self.dexterity else locomanip).stage)
            args = self.ctx, goal, self.evidence
        elif (isinstance(goal, dict) and goal.keys() <= {"subtask", "finish"}
              and goal.get("subtask") in (*chain.SUBTASKS, "finish")
              and isinstance(goal.get("finish", False), bool)):
            self._goal_mode, self._goal_subtask = "subtask", goal["subtask"]
            self._goal_finish = goal.get("finish", False) or self._goal_subtask == "finish"
            self.program = greenlet(campaign.execute_subtask)
            args = self.ctx, self._goal_subtask, self.evidence
        else:
            self.goal.update(status="aborted", result={"message": f"expected skill {self.skill} or a valid subtask"})
            return

        self.started = self.ctx.controlled = True
        outcome = self.program.switch(*args)
        # Missing objects can end a stage immediately, before the first tick.
        if self.program.dead:
            self._resolve_stage(outcome)

    def _idle(self, blend):
        ctx = self.ctx
        ctx.controlled = ctx.crawling = False
        ctx.clear = None
        ctx.set_phase("idle")
        ctx.player.switch(ctx.lib["idle"], 0, blend)

    def end(self, operation, reason):
        if self.program is None:
            return
        self._release_program()
        self._idle(30)
        self.goal.update(status="aborted", result={"message": reason})

    def _resolve_stage(self, outcome):
        import chain

        self.stage_history.append(outcome)
        if self.manipulation or self.dexterity:
            self.completed = self.evidence.settled >= 15
            self.metrics = {"attempts": list(self.stage_history)}
        elif self.params is None:
            truth = chain.CHAINS[self.task]["truth"]
            if (outcome["success"] and self.chain_done < len(truth)
                    and chain.kind_of(self._goal_subtask, self.env.layout) == truth[self.chain_done]):
                self.chain_done += 1
            self.completed = self.chain_done == len(truth)
            self.metrics = {"steps_done": self.chain_done, "attempts": list(self.stage_history)}
        elif self.ctx.log["pose"]:
            self.completed, self.metrics = campaign.judge_single(self.task, self.ctx, self.params, self.evidence)

        self.program = None
        self._idle(15)
        self.goal.update(status="succeeded" if outcome["success"] else "aborted",
                         result={**outcome, "judge": self.measures()})
        if self._goal_finish:
            self._finish_episode()

    def _finish_episode(self):
        self.success = self.measures()["passed"]
        self.reward = float(self.success)
        self.done = True
        cause = "fall" if self.evidence.fall is not None else "strict predicate"
        self.stop = ("success", None) if self.success else ("failure", cause)
        if self._trajectory is not None:
            self._trajectory.flush()
        if self.program is not None:
            self.goal.update(status="succeeded" if self.success else "aborted", result=self.measures())
            self._release_program()

    def step(self, action):
        from skills import Fall

        if self.done:
            raise RuntimeError("episode is done")
        try:
            if self.program is None:
                self.ctx.tick()
                if not self.started:
                    # After the first goal, keep every sample, including inter-stage holds.
                    for values in (*self.ctx.log.values(), *self.ctx.contact.values()):
                        del values[:-50]
                    self.ctx.t = len(self.ctx.log["pose"])
            else:
                outcome = self.program.switch()
                self.goal.update(feedback={"phase": self.ctx.phase, "step": self.steps + 1},
                                 commands={"g1": self.state()[0]})
        except Fall:
            pass  # Context sampled and latched the physical fall.
        self.steps += 1
        if self._trajectory is not None:
            self._trajectory.sample(self.time_s, self.ctx.phase)
        if self.evidence.fall is not None:
            self._finish_episode()
        elif self.program is not None and self.program.dead:
            if self._goal_mode == "subtask":
                self._resolve_stage(outcome)
            else:
                self.completed, self.metrics = outcome
                self._finish_episode()
        if self.max_steps and self.steps >= self.max_steps:
            self.done = True

    def measures(self):
        return {**self.evidence.measures(self.env.layout, self.completed),
                "end_x_m": float(self.env.pose()[0]), "metrics": self.metrics}

    def intrinsics(self, camera):
        cam = self.env.m.camera(camera)
        w, h = map(int, self.env.m.cam_resolution[cam.id])
        f = float(.5*h / np.tan(np.deg2rad(cam.fovy[0])/2))
        return w, h, f, f, (w-1)/2, (h-1)/2

    def camera_pose(self, camera):
        m, d = self.env.m, self.env.d
        refresh(m, d)
        cam = d.camera(camera)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, (cam.xmat.reshape(3, 3) @ OPTICAL).ravel())
        return cam.xpos.copy(), quat

    def _scene(self, camera):
        m, d = self.env.m, self.env.d
        if camera not in self._renderers:
            w, h = self.intrinsics(camera)[:2]
            self._renderers[camera] = mujoco.Renderer(m, h, w, max_geom=10000)
        renderer = self._renderers[camera]
        refresh(m, d)
        opt = mujoco.MjvOption()
        opt.geomgroup[3:5] = 0
        renderer.update_scene(d, camera=camera, scene_option=opt)
        return renderer

    def render(self, camera):
        return self._scene(camera).render().copy()

    def render_depth(self, camera):
        depth = render_depth(self._scene(camera), self.env.m)
        if self._randomize:
            depth *= self._rng.normal(1., .01, depth.shape)
        return depth

    def configure_spectators(self, width=960, height=720, views=None):
        self.spectators = spectator_views(SPECTATORS, width, height, views)

    def render_spectators(self):
        if self._spectator is None:
            return {}
        refresh(self.env.m, self.env.d)
        return self._spectator.capture()

    def spectator_intrinsics(self, name):
        return self._spectator.intrinsics(name)

    def _release_program(self):
        if self.program is not None and not self.program.dead:
            self.program.throw()
        self.program = None

    def close(self):
        self._release_program()
        if self._trajectory is not None:
            self._trajectory.flush()
            self._trajectory = None
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
        if self._spectator is not None:
            self._spectator.close()
            self._spectator = None
