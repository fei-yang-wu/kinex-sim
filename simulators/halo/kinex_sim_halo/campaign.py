"""Adapt HALO's synchronous skill programs to the world's single owner thread."""
from contextlib import contextmanager
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

from greenlet import getcurrent
import numpy as np

from . import assets, dexterous, locomanip
from .tracker import Tracker


@contextmanager
def imports(base):
    # halo_env also prepends its own paths. Keep both path and bytecode
    # settings scoped to loading the campaign, including its lazy imports.
    path, disabled = sys.path[:], sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(base / assets.CAMPAIGN), str(base / "source/imitation_experiments")]
        yield
    finally:
        sys.path[:] = path
        sys.dont_write_bytecode = disabled


@lru_cache(maxsize=1)
def load(base):
    with imports(base):
        return _load(base)


def _environment(base, layout, task):
    # Upstream loads a filename inside HaloEnv.__init__. Bind the model factory
    # only in this private instance of halo_env, before it indexes the scene.
    spec = importlib.util.spec_from_file_location("_halo_env", base / assets.CAMPAIGN / "halo_env.py")
    module = importlib.util.module_from_spec(spec)
    with imports(base):
        spec.loader.exec_module(module)
    module.Tracker = Tracker
    module.mujoco = SimpleNamespace(**vars(module.mujoco))
    factory = dexterous.model if task in dexterous.TASKS else locomanip.model
    module.mujoco.MjModel = SimpleNamespace(from_xml_path=lambda path: factory(path, layout))
    env = module.HaloEnv(base / assets.SCENE, base / assets.BUNDLE)
    if task in dexterous.TASKS:
        dexterous.bind(env, module.mujoco)
    return env


def _load(base):
    campaign = base / assets.CAMPAIGN
    sys.path.insert(0, str(base / assets.REALTIME))
    for name in (*assets.MODULES[1:], "tracker_server", "simple_adapter"):
        source = Path(importlib.import_module(name).__file__).resolve()
        directory = campaign if name in assets.MODULES else base / assets.REALTIME
        if source != (directory / f"{name}.py").resolve():
            raise ImportError(f"HALO expected {name} from {directory}, found {source}")
    import chain
    import run
    import skills
    from player import Clip
    from stock import Stock

    stock = Stock()
    library = {key: Clip(stock.clip(name), name) for key, name in skills.CLIPS.items()}
    return library, run, chain


def initialize(base, task, seed, evidence):
    library, run, chain = load(base)
    import skills
    from player import Player
    from spectral import ConstSteer, basis

    if task in locomanip.TASKS:
        layout, start = locomanip.sample(task, seed)
        params = {}
        instruction = ("Pass through the doorway. " if "door" in layout else "") + (
            "Lift the orange box with both palms and place it on the cyan pad.")
    elif task in dexterous.TASKS:
        layout, start = dexterous.sample(task, seed)
        params = {}
        instruction = ("Pass through the doorway. " if "door" in layout else "") + (
            f"Grasp the red {layout['dex_object']['shape']} with the right hand's five fingers"
            " and place it upright on the cyan pad.")
    elif task in chain.CHAINS:
        spec = chain.CHAINS[task]
        rng = np.random.default_rng([100 + list(chain.CHAINS).index(task), seed])
        layout, start = chain.sample(task, rng)
        params = None
        instruction = spec["request"]
    else:
        layout, start, params = run.sample(task, np.random.default_rng([run.TASKS.index(task), seed]))
        instruction = {
            "door": "Pass through the doorway without touching the leaf or partition.",
            "sit": "Sit down with your weight supported on the chair cushion.",
            "crouch": "Crouch under the table without touching it and stand up beyond it.",
            "crawl": "Crawl under the table without touching it and stand up beyond it.",
            "push": "Push the box at least 0.3 m.",
            "goto": f"Walk to within one metre of the {params.get('kind')}.",
        }[task]
    env = _environment(base, layout, task)
    env.reset(Player._frame(Player(start[:2], start[2], library["idle"]).s), layout)

    # Parked bodies inflate the automatic extent. Specify 2 cm to 20 m in world units.
    env.m.vis.map.znear = .02 / env.m.stat.extent
    env.m.vis.map.zfar = 20. / env.m.stat.extent
    if task in locomanip.TASKS or task in dexterous.TASKS:
        evidence.bind(env)

    class Context(skills.Ctx):
        # A 50 Hz callback after each tick, e.g. the dexterous slip reflex.
        on_tick = None

        # Suspend BEFORE physics. Priming a skill costs no time. Each subsequent
        # resume performs exactly one tick, including the tick ending the goal.
        def tick(self, cmd=None):
            if self.controlled:
                getcurrent().parent.switch()
            try:
                super().tick(cmd)
            except skills.Fall as fall:
                evidence.fall = str(fall)
                evidence.sample(self)
                raise
            evidence.sample(self)
            if self.on_tick is not None:
                self.on_tick()

    vectors, bounds = basis()
    ctx = Context(env, library.copy(), "kin", steer=ConstSteer("sit", bounds[14] * vectors[14]))
    ctx.controlled = False
    ctx.seat_staging = True
    return ctx, instruction, params


def traverse(ctx):
    from door_shuffle import execute
    execute(ctx, ctx.env.layout["door"], (4.6, 1.95), .9, (4.65, 2.85))


def execute_subtask(ctx, name, evidence):
    """Run one stage, measuring only its own motion and contacts."""
    import chain

    begin = len(ctx.log["pose"])
    ctx.t = begin
    ctx.set_phase(name)
    if name == "finish":
        ctx.hold(.5)
        return {"subtask": name, "success": True, "note": "episode finalized"}
    if name == "sidewalk" and "door" in ctx.env.layout:
        hit0 = len(ctx.contact["door"])
        traverse(ctx)
        pose = ctx.env.pose()
        peak = max(max(ctx.contact["door"][hit0:], default=0.), max(ctx.contact["wall"][hit0:], default=0.))
        return {"subtask": name, "success": bool(pose[0] > 5.2 and pose[2] > .62 and peak < 1.),
                "door_or_wall_contact_max_N": float(peak), "end_x_m": float(pose[0]),
                "note": f"ended at x = {pose[0]:.2f} m, largest door or wall contact {peak:.2f} N"}

    result = chain.run_subtask(name, ctx, ctx.env.layout)
    if name == "sit":
        evidence.finish_sit(len(ctx.log["pose"]) - begin)
    return result


def judge_single(task, ctx, params, evidence):
    """Reduce the full single-task trace independently of stage reports."""
    import run

    result = run.judge(task, ctx, params, evidence.fall is not None)
    return result.pop("success"), result


def execute(ctx, task, params, evidence):
    """Run the stock single skill or the campaign's scripted_retry sequence."""
    import chain
    import run

    ctx.hold(.5)
    if params is not None:
        begin = ctx.t
        if task == "door":
            traverse(ctx)
        else:
            run.run_skill(task, ctx, params)
        if task == "sit":
            evidence.finish_sit(ctx.t - begin)
        ctx.hold(1.)
        return judge_single(task, ctx, params, evidence)

    truth = chain.CHAINS[task]["truth"]
    done = retries = 0
    attempts = []
    while done < len(truth) and len(attempts) < 8:
        name = truth[done]
        if name == "under_table":
            name = "crawl_through" if ctx.env.layout["table"]["top"] < 1.05 else "crouch_under"
        ctx.set_phase(name)
        begin = ctx.t
        if name == "sidewalk":
            traverse(ctx)
            pose = ctx.env.pose()
            ok = bool(pose[0] > 5.2 and pose[2] > .62)
        else:
            # Upstream's subtask evaluator computes distances, crossings and
            # posture from MuJoCo before returning, independently of skill code.
            ok = chain.run_subtask(name, ctx, ctx.env.layout)["success"]
        if name == "sit":
            evidence.finish_sit(ctx.t - begin)
        attempts.append({"stage": name, "success": ok, "end_step": ctx.t})
        if ok:
            done += 1
        elif retries >= 2:
            break
        else:
            retries += 1
    ctx.hold(1.)
    return done == len(truth), {"steps_done": done, "attempts": attempts}
