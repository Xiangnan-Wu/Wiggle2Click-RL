"""These checks use no network, GPUs or simulator."""

import json

import pytest
from pipeline import plan_jobs, publish
from progress_reverse import progress
from target_prompt import prompt


def test_inputs_exclude_holdout_and_ambiguous_ids(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    idx = tmp_path / "audit"
    idx.mkdir()
    (idx / "state_join.csv").write_text(
        "suite,task_id,initial_state_id,in_val400,state_hash\n"
        "libero_goal,0,7,0,verified\nlibero_goal,0,12,1,val\nlibero_goal,0,41,0,reserved\n"
    )
    spec = "trial:libero_goal:0:7"
    assert plan_jobs([], [spec]) == {"trial": spec}
    for bad in (["x:libero_goal:0:12"], ["x:libero_goal:0:41"], [spec, spec], ["../bad:libero_goal:0:7"]):
        with pytest.raises(ValueError):
            plan_jobs([], bad)
    src = tmp_path / "raw"
    src.mkdir()
    for digest in ["wrong", "verified"]:
        (src / "teacher.json").write_text(
            json.dumps(dict(suite="libero_goal", task=0, seed=7, state_hash=digest))
        )
        if digest == "wrong":
            with pytest.raises(ValueError):
                plan_jobs([src], [])
        else:
            assert plan_jobs([src], [])["raw"] == src


def test_publish_excludes_intermediate_records(tmp_path):
    for name in ["a", "b"]:
        s = tmp_path / name / "replay" / "sft"
        (s / "images" / name).mkdir(parents=True)
        for role in ["planner", "grounder"]:
            (s / f"{role}_sft.jsonl").write_text(json.dumps({"id": name}) + "\n")
        (s / "images" / name / "test.png").write_bytes(b"image")
    publish(
        tmp_path,
        [
            {"name": name, "episode": name, "status": status}
            for name, status in [("a", "ready"), ("b", "failed"), ("c", "replayed")]
        ],
    )
    sft = tmp_path / "sft"
    for role in ["planner", "grounder"]:
        assert json.loads((sft / f"{role}_sft.jsonl").read_text()) == {"id": "a"}
    assert sorted(p.name for p in (sft / "images").iterdir()) == ["a"]


def test_offline_annotation_progress_uses_only_pre_action_state():
    from numpy import eye

    state = dict(width_m=0.08, contacts={}, goals={"prior": True, "remaining": False}, rotmat=eye(3))
    ev = dict(before=state, after=dict(state, goals={"prior": True, "remaining": True}))
    prior = dict(
        action={"action": "gripper", "state": "open"},
        before=dict(contacts={"soup_1": ["left", "right"]}),
        after=state,
        message="open [grounded debug]",
        label={},
    )
    p = progress(ev, [prior], "retreat")
    assert p["just_released"] == ["soup"] and p["remaining"] == ["remaining"] and not p["all_goals_met"]
    assert p["execution_history"][0]["feedback"] == "open"
    facts = dict(grounder_mode="air", role="air", up_mm=60, xy_travel_mm=2)
    phase, text = prompt("Move the can", "OPEN", facts, ev, progress=p)
    assert phase == "retreat" and "100–150" not in text and "Before-action task progress" in text
