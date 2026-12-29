"""CLI discovery and strict gates without ROS, the campaign or simulator libraries."""
import json

import pytest
from kinex_sim.catalog import resolve
from kinex_sim.cli.main import main
from kinex_sim_halo import assets
from kinex_sim_halo.scoring import Evidence


def test_catalog(capsys):
    assert main(["tasks", "list", "--simulator", "halo", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["tasks"] == 15
    assert set(data["ids"]) == {f"halo/{name}" for name in (
        "door", "sit", "push", "crouch", "crawl", "go-to", "door-goto", "crouch-sit", "crouch-goto-push",
        "pick-place-local", "pick-place-box", "door-pick-place",
        "dex-pick-place", "dex-locomanip", "door-dex-pick-place")}
    _, config, task = resolve("halo")
    assert task["id"] == config["default_task"] == "halo/door"
    assert config["devices"] == {"g1": "joint", "camera_head": "rgbd", "camera_chest": "rgbd"}
    assert config["source_mode"] == "local" and not config["install"]


def test_missing_local_campaign_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_IL_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        assets.prepare(None, "door")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("object_name", ["door", "wall", "table"])
def test_contact_is_strict_across_the_entire_episode(object_name):
    evidence = Evidence()
    layout = {"door", "table"}
    assert not evidence.measures(layout, False)["passed"]
    evidence.peaks[object_name] = .9999
    assert evidence.measures(layout, True)["passed"]
    evidence.peaks[object_name] = 1.
    assert not evidence.measures(layout, True)["passed"]


def test_sit_needs_a_full_second_of_hip_support_before_hold_and_no_fall():
    evidence = Evidence()
    evidence.support.extend([100.] * 50)
    evidence.finish_sit(49)
    assert not evidence.measures({"chair"}, True)["passed"]
    evidence.finish_sit(50)
    evidence.support.append(0.)
    assert evidence.measures({"chair"}, True)["passed"]
    evidence.finish_sit(50)
    assert not evidence.measures({"chair"}, True)["passed"]
    evidence.fall = "rise"
    assert not evidence.measures({}, True)["passed"]
