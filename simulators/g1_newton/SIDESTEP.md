# G1 Newton sidestep

Call `motion.base_prefix(ctx, command)` with gait `left` or `right`, a world-frame
`yaw_rad` and a matching lateral `end_xy_m` within the adapter limits. The
planner owns the target. The adapter uses measured progress and heading,
retains the cycle across compatible reservations and leaves the arm overlay
to the caller. Use normal execution feedback to verify the endpoint after
settling. A pelvic sway can briefly enter tolerance before the feet settle.

`sidestep.frames` embeds a 1.28 s lower-body reference from GEAR-WBC in
Agentic's C25 A3 seed 0 simulation (episode.npz, qpos[208:241, :19]).
The 25 Hz knots are relative to the initial XY. The function interpolates
at 50 Hz, reflects the leading leg for rightward travel and preserves total
pitch while adding swing flexion. The last frames feed the tracker's
lookahead. The execution path requires no historical logs or task state.
These are fixed motion parameters. This is a learned tracker's reference,
not an online GEAR-WBC controller or an agent-accessible habit.

Run `simulators/g1_newton/native.sh -m pytest -q simulators/g1_newton/tests/native/test_agent_actions.py`
from Kinex-Sim for direction, phase, upper-body and command checks. Inspect
the lowest sole collision sphere, signed ankle separation and settled
displacement separately in simulator evaluation. These are offline metrics.
