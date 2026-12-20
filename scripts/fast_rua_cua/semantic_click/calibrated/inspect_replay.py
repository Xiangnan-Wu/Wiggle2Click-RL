"""Recover all pre-click observations from a proven CUA action stream."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from physical import check, digest, dump, lines, run_step, stable, write_rows
from replay import Pool


def reset(pool, rec):
    task, suite, trial = rec["task_id"], rec["suite"], rec["initial_state_id"]
    obs = pool.open_session("new", suite, task, trial, max_turns=24)
    actual = hashlib.sha256(np.asarray(pool._init_states[trial], dtype="<f8").tobytes()).hexdigest()
    check(not obs["success"] and actual == rec["initial_hash"], "initial state")
    return obs


def candidate(suite, task, trial):
    with open("audit/state_join.csv", encoding="utf-8-sig") as f:
        row = next(
            x
            for x in csv.DictReader(f)
            if (x["suite"], int(x["task_id"]), int(x["initial_state_id"])) == (suite, task, trial)
        )
    check(row["in_val400"] == "0" and (suite != "libero_goal" or trial < 40), "held out state")
    return dict(
        task_id=task,
        suite=suite,
        initial_state_id=trial,
        initial_hash=row["state_hash"],
        historical_count=int(row["pooled_count"]),
        in_val400=False,
    )


def trace(src, dest):
    dest.mkdir(parents=True, exist_ok=False)
    rec = json.loads((src / "summary.json").read_text())
    check(rec["replay_success"] and rec["teacher"] and not rec["check_only"], "incomplete teacher or replay")
    run = Path(rec["source"])
    result = json.loads(next(run.glob("libero*/result.json")).read_text())
    check(
        result["success"] and json.loads((run / "teacher.json").read_text())["model"] == "Fast-RUA-27B-RL",
        "teacher provenance",
    )
    meta = candidate(result["suite"], result["task_index"], result["init_state"])
    check(
        all(meta[k] == rec[k] for k in ["suite", "task_id", "initial_state_id", "initial_hash"]),
        "wrong source",
    )
    check(
        digest(run / "motion.jsonl") == rec["source_hash"]
        and lines(run / "motion.jsonl")[0]["initial_hash"] == meta["initial_hash"],
        "source hash",
    )
    pool = Pool("http://127.0.0.1:1/v1", dest)
    try:
        reset(pool, meta)
        events = lines(src / "replay.jsonl")
        check(0 < len(events) == rec["turns"] <= 24, "turn budget")
        trace = []
        for index, event in enumerate(events):
            row = run_step(pool, "new", event, "", dest / "raw")
            check(row["done"] == (index == len(events) - 1), "early termination")
            check(
                np.linalg.norm(np.subtract(row["after"]["xyz_m"], event["after"]["xyz_m"])) < 0.001,
                "trajectory drift",
            )
            trace.append(row)
        drag = any(e["action"]["action"] == "drag" for e in trace)
        if drag and rec.get("compiler") == "semantic_five":
            from primitive_actions import mark_contact_approach

            mark_contact_approach(trace)
        write_rows(dest / "trace.jsonl", trace)
        release = drag or any(len(g.split()) == 3 for g in trace[-1]["after"]["goals"])
        stability = stable(pool, dest, release)
        dump(
            dest / "trace.json",
            dict(
                **meta,
                source=str(run),
                source_hash=rec["source_hash"],
                source_kind="fast_rua_27b",
                teacher=True,
                teacher_replay=str(src),
                turns=len(trace),
                stability=stability,
            ),
        )
        print(dest, stability)
    finally:
        if pool._raw_env is not None:
            pool._raw_env.close()


if __name__ == "__main__":
    trace(Path(sys.argv[1]), Path(sys.argv[2]))
