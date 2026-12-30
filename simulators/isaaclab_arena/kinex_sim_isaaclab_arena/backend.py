"""One Arena G1 episode per native worker."""
import numpy as np
import torch

from kinex_sim.catalog import resolve
from kinex_sim.core import Action, ActionLayout, Backend, CommandGroup
from kinex_sim.core.devices import device_inventory

from . import arena, assets
from .controller import Sensors, SpectralWBC
from .skills import FIELDS, Skills

OP = "g1/execute_skill"


class IsaacLabArenaSim(Backend):
    default_task = assets.TASK
    period = .02
    cameras = ("camera_head",)
    camera_rate_hz = 25.
    SPECTATORS = (("third_person", "third_person"),)
    actions = (Action("g1", "execute_skill", "custom_interfaces/action/Json"),)
    services = (("g1", "robot_state"), ("world", "judge"))

    def __init__(self, *, max_steps=None, early_stop=False):
        self.max_steps = max_steps
        self.env = self.goal = None
        self.goals = {}
        self.steps = 0
        self.done = self.success = False
        self.reward = 0.

    @torch.inference_mode()
    def load(self, task, seed):
        self.task = resolve("isaaclab_arena", task=task)[2]["native_task"]
        self.seed = int(seed)
        assets.check_task(None, self.task)
        self.wbc = SpectralWBC()
        contract = self.wbc.action
        self.env, instruction = arena.make(self.seed, contract, self.task)
        world = self.env.unwrapped
        if world.num_envs != 1 or not np.isclose(world.step_dt, self.period):
            raise ValueError("expected one 50 Hz environment")
        self.robot = world.scene["robot"]
        names = list(self.robot.joint_names)
        body = tuple(contract.isaac_joint_names)
        self.body = [names.index(name) for name in body]
        body_set = set(self.body)
        self.hands = [i for i in range(len(names)) if i not in body_set]
        if len(self.body) != 29 or len(self.hands) not in (14, 24):
            raise ValueError(f"unexpected G1 articulation ({len(self.body)} body, {len(self.hands)} hands): {names}")
        limits = self.robot.data.joint_pos_limits.torch[0].cpu().numpy()
        lower, upper = limits[self.body].T
        self.layout = ActionLayout(body, (CommandGroup("g1", tuple(range(29)),
                                                       tuple(lower.tolist()), tuple(upper.tolist()), targets=False),))
        self.devices = device_inventory(self.layout, {"camera_head": "camera_head"}, depth=("camera_head",))
        self.description = {"instruction": instruction}
        self.initialization = {"seed": self.seed, "skills": list(FIELDS), "arena_commit": assets.PIN}
        self._sense()
        self.skills = Skills(self.wbc, self.fingers, limits[self.hands])
        self.audit = arena.Audit(self.env)

    def _sense(self):
        d = self.robot.data
        q = d.joint_pos.torch[0].cpu().numpy()
        self.fingers = q[self.hands]
        self.wbc.observe(Sensors(q[self.body], d.joint_vel.torch[0].cpu().numpy()[self.body],
                                 d.root_link_quat_w.torch[0].cpu().numpy(), d.root_link_ang_vel_b.torch[0].cpu().numpy()))

    def state(self):
        return self.wbc.sensors.position, self.wbc.sensors.velocity

    def call(self, operation, request):
        if request != {}:
            raise ValueError("expected {}")
        if operation == "world/judge":
            return self.measures()
        if operation != "g1/robot_state":
            raise ValueError(operation)
        s, odom = self.wbc.sensors, self.wbc.odom
        return dict(time_s=self.time_s, joints=list(self.layout.joint_names), phase=self.skills.phase,
                    position_rad=s.position.tolist(), velocity_rad_s=s.velocity.tolist(),
                    orientation_xyzw=s.xyzw.tolist(), gyro_rad_s=s.gyro.tolist(),
                    odometry_m=odom.xyz.tolist(), velocity_m_s=odom.velocity.tolist(),
                    hand_joints=[self.robot.joint_names[i] for i in self.hands],
                    fingers_rad=self.fingers.tolist(), posture=self.wbc.take.posture)

    def start(self, operation, goal):
        if operation != OP:
            raise ValueError(operation)
        if self.goal is not None:
            self.end(operation, "replaced")
        self.goals[operation] = dict(status=None, feedback=None, result=None, commands={"g1": self.state()[0]})
        try:
            if self.done:
                raise ValueError("episode ended")
            self.skills.start(goal)
        except (ValueError, TypeError, OverflowError) as exc:
            self.goals[operation].update(status="aborted", result={"message": str(exc)})
            return
        self.goal = self.goals[operation]
        self.phases = []

    def end(self, operation, reason):
        if self.goal is not None:
            self.goal.update(status="aborted", result={"message": reason})
            self.goal = None
        self.skills.idle()

    @torch.inference_mode()
    def step(self, action):
        if self.done:
            raise RuntimeError("episode ended")
        skills = self.skills
        try:
            skills.tick()
        except ValueError as exc:
            self.end(OP, str(exc))
        targets = np.empty(len(self.body) + len(self.hands), np.float32)
        targets[self.body] = self.wbc.targets()
        targets[self.hands] = skills.fingers
        cmd = torch.as_tensor(targets[None], device=self.env.unwrapped.device)
        _, _, terminal, timeout, info = self.env.step(cmd)
        self.steps += 1
        self._sense()
        self.audit.sample(self.env, info)
        self.success = self.audit.report["success"]
        self.reward = float(self.audit.report["progress"]["overall_score"])
        self.done = bool(terminal.item() or timeout.item() or self.max_steps and self.steps >= self.max_steps)
        if self.done:
            self.stop = ("success", None) if self.success else ("failure", "termination" if terminal.item() else "timeout")
        if self.goal is None:
            return
        self.goal.update(feedback={"phase": skills.phase, "step": self.steps}, commands={"g1": self.state()[0]})
        if not skills.remaining:
            self.phases.append(skills.phase_result(self.steps))
            if skills.phase == "set_posture" and abs(self.wbc.take.posture - skills.level) > .001:
                self.end(OP, "posture did not settle and reach the requested level within the time limit")
                return
            if skills.phase in ("walk_backward", "sidestep") and (
                    skills.fallback is not None or skills.solves == skills.solves_at_start):
                self.end(OP, skills.fallback or "insufficient odometry history for MPPI")
                return
        if not skills.remaining and not skills.pending:
            self.goal.update(status="succeeded", result={"phases": self.phases, "mppi_solves": skills.solves,
                                                         "fallback": skills.fallback})
            self.goal = None
            skills.idle()
        elif self.done:
            self.end(OP, "episode ended")

    def measures(self):
        report = dict(self.audit.report, seed=self.seed, task=self.task)
        if not self.steps:
            # A query at reset must not advance any temporal predicates.
            from isaaclab_arena_environments.g1_benchmark.metrics import measure
            world = self.env.unwrapped
            snapshot = measure(world, world.g1_benchmark)
            report["metrics"] = {name: values[0].item() for name, values in snapshot.items()}
        arena.add_judge_fields(report)
        return report

    @torch.inference_mode()
    def intrinsics(self, camera):
        cam = self.env.unwrapped.scene["robot_head_cam"]
        matrix = cam.data.intrinsic_matrices.torch[0].cpu().numpy()
        return int(cam.cfg.width), int(cam.cfg.height), *map(float, (matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2]))

    @torch.inference_mode()
    def render(self, camera):
        return arena.rgb(self.env, "robot_head_cam")

    @torch.inference_mode()
    def render_depth(self, camera):
        return arena.depth(self.env, "robot_head_cam")

    @torch.inference_mode()
    def render_spectators(self):
        from PIL import Image
        frame = Image.fromarray(arena.rgb(self.env, "review_camera"))
        return {v.name: np.asarray(frame.resize((v.width, v.height))) for v in self.spectators}

    def spectator_intrinsics(self, name):
        v = next(v for v in self.spectators if v.name == name)
        return v.width * 14 / 20.955, v.height * 4 / 3 * 14 / 20.955, v.width / 2, v.height / 2

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
