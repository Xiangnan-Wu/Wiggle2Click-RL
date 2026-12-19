"""Local scoring tests with synthetic rows, not measured rollout results."""
import csv
import json
from pathlib import Path
import runpy

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
stats = runpy.run_path(str(SCRIPTS / "executor_stats.py"))
paired = runpy.run_path(str(SCRIPTS / "paired_executor_eval.py"))


def test_pair_join(tmp_path):
    calls, logs = tmp_path/"calls.jsonl", tmp_path/"meta.log"
    event = dict(uid="episode-7", action={"action":"drag"},
                 env=dict(suite="suite", task_id=3, trial_id=7),
                 executor=dict(grounding=[dict(pair_id="p1", residual=.5, violation=True),
                                          dict(pair_id="p2", residual=.1, violation=False)],
                               reanchors=1, reprobes=0, phases=[], single_view=False))
    calls.write_text(json.dumps(event)+"\n")
    meta = dict(rollout_id="episode-7", global_step=12, success=False, group_id="group-7")
    logs.write_text("log: WIGGLE_EXECUTOR_END "+repr(meta)+"\n")
    stats["stratify"]([calls], [logs], tmp_path)
    with (tmp_path/"pair_evidence.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["residual"] for r in rows] == ["0.5", "0.1"]
    assert rows[1]["global_step"] == "12" and rows[0]["success"] == "False"
    assert rows[0]["cause"] == "unknown" and rows[0]["rollout_id"] != rows[0]["group_id"]
    with (tmp_path/"strata.csv").open() as f:
        assert next(csv.DictReader(f))["violation_rate"] == "0.5"


def test_fixed_400_and_rejection(tmp_path):
    left, right = tmp_path/"V0.jsonl", tmp_path/"V5.jsonl"
    for path, win, secs in ((left, 1, 2.), (right, 2, 1.)):
        with path.open("x") as f:
            for i, (suite, task, trial) in enumerate(sorted(paired["expected"]())):
                row = dict(suite=suite, task_id=task, trial_id=trial, success=i==win, checkpoint="test",
                           arm=path.stem, seconds=secs, turns=3,
                           actions=[dict(action="gripper", empty=True), dict(action="gripper", empty=False),
                                    dict(action="click", moves=3, turn=3, reason="zero_command")])
                print(json.dumps(row), file=f)
    stats["compare"](left, right, tmp_path)
    with (tmp_path/"paired.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 45
    overall = rows[0]
    assert overall["fail_to_win"] == overall["win_to_fail"] == "1"
    assert float(overall["throughput_change"]) == 1.
    assert float(overall["a_empty_first"]) == 1. and float(overall["a_empty_later"]) == 0.
    assert overall["b_mean_error"] == "unknown"
    with right.open("a") as f:
        print(json.dumps(row), file=f)
    with pytest.raises(ValueError, match="400"):
        stats["compare"](left, right, tmp_path)


def test_variant_matrix():
    for i in range(6):
        env = paired["settings"](f"V{i}")
        bits = tuple(int(env["WIGGLE_"+k]) for k in (
            "FIX_GRIPPER_RESET", "DETERMINISTIC_REANCHOR", "VALIDATE_JACOBIAN", "VERIFY_CONVERGENCE"))
        assert bits == (i in (1,3,4,5), i >= 2, i >= 4, i >= 5)
        assert env["WIGGLE_SERVO_FEEDBACK_V2"] == "0"
