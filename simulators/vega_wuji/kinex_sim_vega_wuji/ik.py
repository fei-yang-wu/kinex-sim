"""Arm inverse kinematics and retargeting with Newton's Levenberg-Marquardt IK (``newton.ik``).

A robot-only Newton model (the same assembly and base placement as the physics, no
scene) gives forward kinematics and one LM solver per arm: palm position and
orientation targets on ``<side>_midpalm_cover`` (the palm centre), a joint-limit
penalty, and a mask that frees only that arm's seven joints. As in the campaign's
``newton_ik.py`` (SPIDER ``ik_fast`` weights: wrist position 0.3 against orientation 3,
here rescaled to metres and radians of a palm target), each solve warm-starts from the
current joints, and the result is clamped to the limits.

``retarget`` maps a reference wrist trajectory (from the clip's demonstration, in the
recording layout) onto the perceived layout: it shifts the palm targets by the
perceived object offset and solves them frame by frame, warm-started.
"""
import numpy as np

from . import assets, layout

PALM = {"left": "l_midpalm_cover", "right": "r_midpalm_cover"}


class ArmIK:
    def __init__(self, device="cuda:0"):
        import newton
        import warp as wp
        from newton import ik

        self.wp, self.newton = wp, newton
        builder = newton.ModelBuilder()
        base = wp.transform(wp.vec3(*layout.BASE_POS), wp.quat(*layout.BASE_XYZW))
        builder.add_usd(str(assets.robot_usd()), xform=base, floating=False, load_visual_shapes=False,
                        skip_mesh_approximation=True)
        self.model = builder.finalize(device=device)
        self.device = device
        labels = [str(label).rsplit("/", 1)[-1] for label in builder.joint_label]
        q_start, qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        self.coord = np.array([q_start[labels.index(n)] for n in layout.NAMES])
        self.dof = np.array([qd_start[labels.index(n)] for n in layout.NAMES])
        self.body = {str(label).rsplit("/", 1)[-1]: i for i, label in enumerate(builder.body_label)}
        self.lower = self.model.joint_limit_lower.numpy()[self.dof].astype(float)
        self.upper = self.model.joint_limit_upper.numpy()[self.dof].astype(float)
        self.state = self.model.state()
        self.solvers = {}
        for side in layout.SIDES:
            mask = np.zeros(self.model.joint_dof_count, bool)
            mask[self.dof[list(layout.ARM_IDX[side])]] = True
            pos = wp.zeros(1, dtype=wp.vec3, device=device)
            rot = wp.zeros(1, dtype=wp.vec4, device=device)
            link = self.body[PALM[side]]
            objectives = [ik.IKObjectivePosition(link, wp.vec3(0., 0., 0.), pos, weight=1.0),
                          ik.IKObjectiveRotation(link, wp.quat_identity(), rot, weight=0.25),
                          ik.IKObjectiveJointLimit(self.model.joint_limit_lower, self.model.joint_limit_upper,
                                                   weight=10.)]
            solver = ik.IKSolver(self.model, 1, objectives, optimizer=ik.IKOptimizer.LM,
                                 jacobian_mode=ik.IKJacobianType.ANALYTIC,
                                 joint_dof_mask=wp.array(mask, dtype=wp.bool, device=device))
            self.solvers[side] = (solver, pos, rot)
        self._q = wp.zeros((1, self.model.joint_coord_count), dtype=wp.float32, device=device)

    def _full(self, q54):
        q = np.zeros(self.model.joint_coord_count, np.float32)
        q[self.coord] = q54
        return q

    def fk(self, q54):
        """World poses (n_bodies, 7: xyz + xyzw) of the robot's links at joints q54."""
        self.state.joint_q.assign(self._full(q54))
        self.newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        return self.state.body_q.numpy().astype(float)

    def palm(self, q54, side):
        p = self.fk(q54)[self.body[PALM[side]]]
        return p[:3], p[3:]

    def solve(self, side, position, quat_xyzw, q54, iterations=60):
        """Arm joints of ``side`` reaching the palm target; the other joints of q54 are kept.
        Returns (q54, position error m, orientation error rad)."""
        solver, pos, rot = self.solvers[side]
        pos.assign(np.asarray([position], np.float32))
        rot.assign(np.asarray([quat_xyzw], np.float32))
        self._q.assign(self._full(q54)[None])
        solver.step(self._q, self._q, iterations=iterations)
        out = np.asarray(q54, float).copy()
        arm = list(layout.ARM_IDX[side])
        out[arm] = np.clip(self._q.numpy()[0][self.coord][arm], self.lower[arm], self.upper[arm])
        p, q = self.palm(out, side)
        dot = abs(float(np.dot(q, np.asarray(quat_xyzw) / np.linalg.norm(quat_xyzw))))
        return out, float(np.linalg.norm(p - position)), float(2 * np.arccos(min(1., dot)))

    def retarget(self, reference_q, side, offset, q_start, stride=1):
        """Joint trajectory of one arm following the reference palm path shifted by ``offset`` (m).
        Rows follow ``reference_q`` (bank joint order); hand joints are copied from the reference."""
        out = []
        q = np.asarray(q_start, float).copy()
        for row in reference_q[::stride]:
            p, quat = self.palm(row, side)
            q, _, _ = self.solve(side, p + offset, quat, np.where(_arm_mask(side), q, row), iterations=20)
            out.append(q.copy())
        return np.array(out)


def _arm_mask(side):
    m = np.zeros(54, bool)
    m[list(layout.ARM_IDX[side])] = True
    return m
