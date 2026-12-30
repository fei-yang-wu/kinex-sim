"""CPU checks for catalog parity and the offline judge boundary."""
from collections import Counter
from dataclasses import dataclass
import json
import runpy
from types import SimpleNamespace

import numpy as np
import pytest

from kinex_sim.catalog import resolve, tasks
from kinex_sim_isaaclab_arena import arena, assets


ENTRIES = tasks(name="isaaclab_arena")


def test_twenty_tasks_with_unambiguous_aliases():
    assert Counter(e["suite"] for e in ENTRIES.values()) == {
        "arena": 3, "halo": 5, "locomanip": 5, "visnav": 1,
        "contact": 2, "async": 2, "industrial": 2,
    }
    for task_id, entry in ENTRIES.items():
        assert entry["robot"] == "isaaclab_arena/g1"
        assert entry["max_steps"] == 1500
        assert resolve(task_id)[2] == resolve("isaaclab_arena", task=entry["native_task"])[2]
        assert task_id.endswith("/" + entry["native_task"].replace("_", "-"))


@pytest.fixture(scope="module")
def benchmarks():
    source = assets.ARENA / "isaaclab_arena_environments/g1_benchmark/catalog.py"
    if not source.exists():
        pytest.skip("local Arena fork required for cross-repository parity")
    # Only read portable layout definitions. The ROS process has no Isaac Lab dependencies.
    return runpy.run_path(str(source))["TASKS"]


@dataclass
class Progress:
    all_complete: bool
    overall_score: float


@pytest.mark.parametrize("entry", ENTRIES.values(), ids=ENTRIES.keys())
def test_judge_contract(benchmarks, entry):
    spec = benchmarks[entry["native_task"]]
    assert len(benchmarks) == len(ENTRIES) and spec.suite == entry["suite"] and spec.milestones
    assert all(min(obj.size) > 0 and obj.category and obj.role for obj in spec.items)
    flags = {"robot_fall": False, "time_out": False, "success": False}
    data = SimpleNamespace(root_link_pos_w=SimpleNamespace(torch=np.array([spec.spawn])),
                           projected_gravity_b=SimpleNamespace(torch=np.array([[0, 0, -1]])))
    snapshot = {"states": [Progress(False, 0.)], "events": [[]]}
    sim = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)}, object_info=spec.object_info,
                          g1_benchmark=spec, progress_tracker=SimpleNamespace(get_progress_snapshot=lambda: snapshot),
                          termination_manager=SimpleNamespace(active_terms=list(flags),
                                                              get_term=lambda k: [flags[k]]))
    env = SimpleNamespace(unwrapped=sim)
    audit = arena.Audit(env)
    assert audit.low == pytest.approx(.795)
    flags["success"] = True
    snapshot["states"] = [Progress(True, 1.)]
    audit.sample(env, {"progress_tracking": snapshot})
    assert audit.report["is_success"] and audit.report["subtask_progress"] == 1.
    flags["robot_fall"] = True
    audit.sample(env, {"progress_tracking": snapshot})
    assert not audit.report["is_success"] and audit.report["falls"] == 1
    assert audit.report["object_info"] == spec.object_info
    json.dumps(audit.report, allow_nan=False)
