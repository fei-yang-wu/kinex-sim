"""Onboard skills for a live decision client. The client chooses actions and pad revisions.

No task program, episode history, scoring services or spectator channel are exposed.
The walk has one asynchronous decision slot. Its committed prefix leads only to a
stand-off. Confirmed same-entity motion can replace a prefix under the current intent.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math
import time

from greenlet import greenlet
import numpy as np

from . import manipulation as M
from . import motion, nav
from . import perception as P
from . import tasks as T


class Brake(Exception):
    """Interrupt one prefix so the adapter can settle before switching intent."""


STAND_OFF_M = .82


class Stance:
    """Track a single approach goal, including motion during braking."""

    def __init__(self, goal, face):
        self.goal, self.face = goal, face
        self.entered = False
        self.tail = deque(maxlen=6)  # 100 ms between the first and last 50 Hz samples

    def sample(self, pose):
        xy, yaw = pose[:2], pose[3]
        self.distance = math.dist(xy, self.goal)
        self.heading_error = abs(math.remainder(yaw - self.face, math.tau))
        # Enter through the original gate. Allow small braking drift after
        # entry, as in the A3 stance controller. Never latch across a new goal.
        self.entered = self.distance < (.105 if self.entered else .08) and self.heading_error < .08
        if not self.entered:
            self.tail.clear()
        else:
            self.tail.append((tuple(xy), yaw))
        return self.entered

    def settled(self):
        if len(self.tail) < self.tail.maxlen:
            return False
        xy, yaw = self.tail[-1]
        return all(math.dist(xy, p) < .012 and abs(math.remainder(yaw - a, math.tau)) < .03
                   for p, a in self.tail)


def start(sim, operation, client):
    if sim.program is not None or sim.done:
        raise RuntimeError("expected a new episode")
    sim.goal = sim.goals[operation] = {"status": None, "feedback": None, "result": None,
                                       "commands": {"g1": sim.state()[0]}}
    runner = Skills(sim.ctx, T.Sense(sim), sim.world["instruction"], client)
    sim.program = greenlet(runner.run)
    sim._finish = True
    sim.ctx.controlled = True


class Skills:
    def __init__(self, ctx, sense, instruction, client):
        self.ctx, self.sense, self.client = ctx, sense, client
        self.instruction = instruction
        self.colour, self.shape = T.words(instruction)
        self.visual = None
        if getattr(client, "onboard", None):
            from .onboard import Onboard
            self.visual = Onboard(client, sense)
        self.item, self.pads = None, {}
        self.held = False
        self.approached = False
        self.target = 0
        self.last = "new episode"
        self.ctx.grasp_guard = client
        self.ctx.turn_clips = True
        self.inference_pool = ThreadPoolExecutor(max_workers=1)
        self.grid = nav.Grid(self.xy())

    def xy(self):
        return np.array(self.ctx.env.pose()[:2], float)

    def tick(self):
        return int(self.sense.sim.steps)

    def log(self, event, **fields):
        fields.setdefault("tick", self.tick())
        self.client.log(event, xy=self.xy().tolist(), wall_ms=time.time_ns() // 1000000, **fields)

    def pad(self, reading, frame):
        centre = np.asarray(reading["centre"], float)
        number = len(self.pads) + 1
        self.pads[number] = dict(revision=number, centre_m=centre.tolist(), pixels=reading["pixels"],
                                 face=T._face(self.ctx, frame, centre), tick=self.tick())
        if self.visual:
            self.pads[number].update({k: reading[k] for k in ("capture", "source", "size_m",
                                      "surface_spread_m", "track_revision", "velocity_m_s")})
        self.log("observed_pad", **self.pads[number])
        return number

    def view(self):
        frame = self.sense.frame()
        return (self.visual.destination(frame) if self.visual else P.mat(frame)), frame

    def observation(self, moving=False):
        return dict(tick=self.tick(), xy_m=self.xy().tolist(), yaw_rad=float(self.ctx.env.pose()[3]), last=self.last,
                    item=self.item, holding=self.held, opposed=bool(self.ctx.env.tactile()["opposed_contact"]),
                    pad_observations=list(self.pads.values()), selected_pad=self.target, walk_in_flight=moving)

    def request(self, moving=False):
        allowed = ["hold"]
        if moving:
            allowed.append("approach")
        elif not self.held:
            allowed.append("inspect_item")
            if self.item:
                allowed.append("pick")
        else:
            allowed.append("locate_pad")
            if self.pads:
                allowed.extend(["approach", "inspect_pad"])
                if self.approached:
                    allowed.append("place")
        return dict(stage="decide", instruction=self.instruction, observation=self.observation(moving),
                    available=allowed, visible_revisions=list(self.pads))

    def inspect_item(self):
        self.ctx.set_phase("look")
        detector = (lambda f: self.visual.item(f, self.item_prompt)) if self.visual else T._object(self.colour, self.shape)
        seen = T._scan(self.ctx, self.sense, detector)
        if seen is None:
            self.item = None
            return "item absent from scan"
        item, frame = seen
        self.item = dict(grasp=list(map(float, item["grasp"])), surface_m=float(item["surface_z"]),
                         yaw=None if item["yaw"] is None else float(item["yaw"]), face=T._face(self.ctx, frame,
                                                            [*item["grasp"][:2], item["surface_z"]]))
        if self.visual:
            from .programs import _clear_face
            self.item["size_m"] = item["size"]
            self.appearance = item["appearance"]
            evidence = []
            self.item["face"] = _clear_face(frame, item, self.item["face"], evidence)
            self.log("grasp_clearance", evidence=evidence)
        reading = self.visual.destination(frame, acquire=True) if self.visual else P.mat(frame)
        if reading:
            self.pad(reading, frame)
        return "item localized"

    def pick(self):
        item = self.item
        result = M.pick(self.ctx, item["grasp"], face=item["face"], surface_z=item["surface_m"],
                        object_yaw=item["yaw"] if self.shape == "block" else None)
        self.held = bool(result["success"])
        if self.held:
            M.stow(self.ctx)
        else:
            self.item = None
        return "lifted" if self.held else result.get("grasp_event", "grasp failed")

    def locate(self, local):
        self.ctx.set_phase("find mat")
        before = self.tick()
        tops = []

        def find(frame):
            self.grid.add(frame, self.xy())
            tops.extend(P.tables(frame))
            if self.visual:
                patch = self.visual.destination(frame, acquire=True)
                return (patch, frame) if patch else None
            return T._mat(frame)

        seen = T._scan(self.ctx, self.sense, find, looks=3 if local else T.SCAN_LOOKS)
        if not seen and not local:
            seen = T._explore(self.ctx, self.sense, tops, self.item["grasp"], [],
                              detector=find if self.visual else None)
        if self.tick() != before:
            self.approached = False  # a scanning turn can displace the base
        if not seen:
            return "pad absent from scan"
        revision = self.pad(*seen)
        if self.approached:
            self.approached = self.at_stand_off(revision)
        return "pad localized"

    def at_stand_off(self, revision):
        gate = Stance(self.stand_off(revision), self.pads[revision]["face"])
        gate.entered = self.approached and revision == self.target
        return gate.sample(self.ctx.env.pose())

    def stand_off(self, revision):
        pad = self.pads[revision]
        return np.asarray(pad["centre_m"][:2]) - M.heading(pad["face"])[:2, 0] * STAND_OFF_M

    def ground(self):
        self.grid.add(self.sense.frame(), self.xy())
        cells = np.argwhere(self.grid.occupied())
        return dict(base_xy_m=self.xy().tolist(), yaw_rad=float(self.ctx.env.pose()[3]), cell_m=nav.CELL,
                    occupied_xy_m=self.grid.centre(cells).round(5).tolist())

    def approach(self, revision):
        self.ctx.set_phase("approach mat")
        self.target, self.approached = revision, False
        self.ctx.approach_caution = False
        original = self.stand_off(revision)
        self.log("walk_command", revision=revision, goal=original.tolist())
        start = self.tick()
        pending, previous, dispatched = None, None, None
        replacement = None
        veto = unresolved = False
        self.last = "walking to stand-off"
        lost = blocked = False
        stalls = 0

        def settle():
            nonlocal lost
            if not self.ctx.env.tactile()["opposed_contact"]:
                lost = True
            stance.sample(self.ctx.env.pose())

        def brake_and_hold():
            self.ctx.on_tick = settle
            try:
                motion.stand_hold(self.ctx, motion.BASE_LIMITS["settle_s"])
            finally:
                self.ctx.on_tick = None

        def monitor():
            nonlocal pending, previous, dispatched, lost, blocked, replacement, veto, unresolved
            elapsed = self.tick() - start
            if elapsed % 2 == 0:
                self.log("walk_sample", revision=self.target, goal=self.stand_off(self.target).tolist())
            if not self.ctx.env.tactile()["opposed_contact"]:
                lost = True
                raise Brake
            if pending is not None and pending.done():
                reply = pending.result()
                pending = None
                veto = not reply["allowed"] or reply["decision"]["remaining_subgoals"][0] == "hold"
                self.log("agent_review", request_tick=dispatched, veto=veto)
                if veto:
                    raise Brake
            if stance.sample(self.ctx.env.pose()):
                self.log("stance_brake", revision=self.target, error_m=stance.distance,
                         yaw_error_rad=stance.heading_error)
                raise Brake
            # Track a possible change at 10 Hz until the proposal is resolved.
            if elapsed <= 0 or elapsed % (5 if previous is not None or pending is not None else 10):
                return
            reading, frame = self.view()
            self.grid.add(frame, self.xy())
            # Keep the depth reflex active even while a proposal is outstanding.
            offset = np.asarray(command["end_xy_m"]) - self.xy()
            length = float(np.linalg.norm(offset))
            if command["gait"] != "turn" and length > .05:
                radius = motion.BASE_LIMITS["radius_m"]
                end = self.xy() + offset * (1. + radius / length)
                if P.corridor_blocked(frame, self.xy(), end, half_width=radius) is not None:
                    blocked = True
                    raise Brake
            if reading is None:
                if self.visual and (self.visual.ambiguous or self.visual.expired):
                    self.log("track_lost", device="perception.localize", ambiguous=self.visual.ambiguous,
                             expired=self.visual.expired)
                    unresolved = True
                    raise Brake
                return
            current = np.asarray(reading["centre"], float)
            if np.linalg.norm(current[:2] - self.pads[self.target]["centre_m"][:2]) <= .10:
                previous = None
                return
            if not self.ctx.approach_caution:
                self.ctx.approach_caution = True
                self.log("shorten_stride", revision=self.target)
            if previous is not None and self.tick() - previous < 15:
                return
            rev = self.pad(reading, frame)
            track = self.client.ask(stage="track", graph_revision=self.client.revision,
                                    pad_revision=self.target, observation=self.pads[rev], tick=self.tick())
            status = track.get("status")
            self.log("track", revision=rev, status=status)
            if status not in ("candidate", "confirmed", "unchanged"):
                unresolved = True
                raise Brake
            previous = self.tick()
            if status != "confirmed":
                return
            if np.linalg.norm(self.stand_off(rev) - original) > .70:
                unresolved = True
                raise Brake
            # Strategic review is concurrent. Only a hold can interrupt local tracking.
            if pending is None:
                dispatched = self.tick()
                self.log("request_while_walking", current=self.target, observed=rev)
                pending = self.inference_pool.submit(self.client.inference.ask, **self.request(moving=True),
                                                     graph_revision=self.client.revision)
            replacement = rev
            raise Brake

        for _ in range(12):
            if not self.ctx.env.tactile()["opposed_contact"]:
                return "hold"
            # Send measured state and capabilities only. The device chooses the trajectory and gait.
            result = self.client.ask(stage="base_plan", graph_revision=self.client.revision,
                                     pad_revision=self.target, offset_m=STAND_OFF_M,
                                     ground=self.ground(), limits=motion.BASE_LIMITS)
            if not result["allowed"]:
                motion.stand_hold(self.ctx, motion.BASE_LIMITS["settle_s"])
                self.log("hold", reason="base plan rejected")
                return "hold"
            plan, command = result["plan"], result["command"]
            stance = Stance(self.stand_off(self.target), self.pads[self.target]["face"])
            initial = self.ctx.env.pose()
            stance.sample(initial)
            if command is None:
                brake_and_hold()
                self.approached = not lost and stance.settled()
                break
            self.log("base_command", revision=self.target, graph_revision=self.client.revision, plan_revision=plan["revision"],
                     scene_revision=plan["context"]["scene_revision"], selected=plan["selected"],
                     command=command)
            interrupted = False
            self.ctx.on_tick = monitor
            try:
                motion.base_prefix(self.ctx, command)
            except Brake:
                interrupted = True
            finally:
                self.ctx.on_tick = None
            lost = lost or not self.ctx.env.tactile()["opposed_contact"]
            if lost or blocked or unresolved or veto or replacement is not None:
                reason = ("contact lost" if lost else "obstacle" if blocked else "unresolved track" if unresolved else
                          "agent hold" if veto else "confirmed target motion")
                cancelled = self.client.ask(stage="base_cancel", plan_revision=plan["revision"],
                                            graph_revision=self.client.revision, reason=reason)
                if lost or blocked or unresolved or veto or cancelled.get("event") != "cancelled":
                    brake_and_hold()
                    self.log("hold", reason=reason)
                    return "hold"
                saved = self.client.ask(stage="publish_track", graph_revision=self.client.revision,
                                        pad_revision=self.target, new_revision=replacement, tick=self.tick())
                if not saved.get("allowed"):
                    brake_and_hold()
                    self.log("hold", reason="stale perception")
                    return "hold"
                self.target = replacement
                self.log("local_replan", revision=self.target, request_tick=dispatched,
                         graph_revision=self.client.revision, belief_revision=saved["belief_revision"],
                         cancelled_plan=plan["revision"], goal=self.stand_off(self.target).tolist())
                self.ctx.approach_caution = False
                replacement = previous = None
                stalls = 0
                continue
            # Track through intermediate translation endpoints. Feedback and
            # reservation checks still run before the next simulated tick.
            cruising = command["gait"] != "turn" and math.dist(self.xy(), stance.goal) > .20
            if interrupted or (not cruising and previous is None):
                brake_and_hold()
            feedback = self.client.ask(stage="base_feedback", graph_revision=self.client.revision,
                                       plan_revision=plan["revision"], xy_m=self.xy().tolist(),
                                       yaw_rad=float(self.ctx.env.pose()[3]))
            if lost or not feedback["allowed"]:
                self.log("hold", reason="contact lost during settling" if lost else "feedback rejected")
                return "hold"
            self.log("base_feedback", plan_revision=plan["revision"], feedback=feedback["feedback"])
            if stance.settled():
                self.approached = True
                self.log("stance_settled", revision=self.target, error_m=stance.distance,
                         yaw_error_rad=stance.heading_error)
                break
            if command["gait"] == "turn":
                angle = command["yaw_rad"]
                progress = (abs(math.remainder(initial[3] - angle, math.tau)) -
                            abs(math.remainder(self.ctx.env.pose()[3] - angle, math.tau)))
                stalls = stalls + 1 if progress < .035 else 0
                if stalls >= 2:
                    self.log("turn_stalled", revision=self.target)
                    break
            else:
                stalls = 0
            # Rebuild the scene and solve from measured pose even after a deviation.
        # A naturally reached stance ends this proposal's lifetime. Do not
        # join a slow model call before returning the next observation.
        if pending is not None:
            pending.cancel()
            self.log("review_expired", revision=self.target, request_tick=dispatched)
        self.log("walk_end", revision=self.target)
        return "stand-off reached, local inspection available" if self.approached else "stand-off missed"

    def place(self, revision):
        if not self.approached or not self.at_stand_off(revision) or not self.ctx.env.tactile()["opposed_contact"]:
            self.approached = False
            return False
        pad = self.pads[revision]
        if self.visual:
            current = self.visual.destination(self.sense.frame(), acquire=True)
            if not current or math.dist(current["centre"], pad["centre_m"]) > .05:
                self.log("hold", reason="destination unverified", device="perception.localize")
                return False
        self.log("place_command", revision=revision, centre_m=pad["centre_m"])

        def tilt(pocket):
            return P.held_axis(self.sense.frame(), self.appearance if self.visual else self.colour, pocket)[0]

        def release_check(pocket, expected):
            radius = max(self.item["size_m"]) / 2
            patch = self.visual.destination(self.sense.frame())
            support = self.visual.support(pad["centre_m"], radius)
            error = math.dist(pocket, expected)
            retained = bool(self.ctx.env.tactile()["opposed_contact"])
            inside = bool(patch and math.dist(pocket[:2], patch["centre"][:2]) + radius
                          <= min(patch["size_m"]) / 2)
            allowed = retained and inside and support.get("verified", False) and error < .055
            self.log("release_check", support=support, retained=retained, pocket_error_m=error,
                     inside=inside, allowed=allowed)
            return allowed

        # No native relook/retarget callback. Only the agent can choose a newer pad measurement.
        return M.place(self.ctx, pad["centre_m"], face=pad["face"], tilt=tilt,
                       release_check=release_check if self.visual else None)["success"]

    def run(self):
        try:
            for _ in range(12):
                response = self.client.ask(**self.request())
                if not response["allowed"]:
                    return {"success": False, "message": "invalid decision"}
                self.client.revision = response["graph_revision"]
                first = response["decision"]["remaining_subgoals"][0]
                if self.visual:
                    self.item_prompt = response["decision"]["item_prompt"]
                    self.visual.prompt = response["decision"]["destination_prompt"]
                revision = response["decision"]["pad_revision"]
                self.log("action", name=first, revision=revision)
                if first == "hold":
                    return {"success": False, "message": "agent requested hold"}
                if first == "inspect_item":
                    self.last = self.inspect_item()
                elif first == "pick":
                    self.last = self.pick()
                elif first in ("locate_pad", "inspect_pad"):
                    self.last = self.locate(first == "inspect_pad")
                elif first == "approach":
                    self.last = self.approach(revision)
                elif first == "place":
                    released = self.place(revision)
                    self.held = not released
                    self.last = "released" if released else "release failed"
                if self.last == "hold":
                    return {"success": False, "message": "walk stopped"}
                evidence = self.observation()
                self.log("feedback", result=evidence)
                reached = self.last in ("item localized", "lifted", "pad localized", "released",
                                        "stand-off reached, local inspection available")
                graph = self.client.ask(stage="outcome", evidence=evidence, reached=reached,
                                        graph_revision=self.client.revision)
                if "nodes" not in graph:
                    return {"success": False, "message": "evidence rejected"}
                if first == "place":
                    return {"success": bool(released)}
            return {"success": False, "message": "decision limit"}
        except Exception as error:
            from skills import Fall
            from .motion import Preempted
            if isinstance(error, (Fall, Preempted)):
                raise
            self.log("error", message=str(error))
            return {"success": False, "message": str(error)}
        finally:
            self.inference_pool.shutdown(wait=False, cancel_futures=True)
