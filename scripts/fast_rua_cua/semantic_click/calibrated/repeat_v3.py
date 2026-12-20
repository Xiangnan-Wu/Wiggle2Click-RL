"""Fresh, physical replay of what will actually be serialized. No fallback or network."""

import json
import sys
from pathlib import Path

import numpy as np
from inspect_replay import reset
from physical import check, digest, dump, lines, run_step, stable
from promote import assess, gate_label
from replay import Pool

from wiggle2click.planner_format import parse_planner_output
from wiggle2click.vlm import parse_gui_command


def verify(d):
    summary = json.loads((d / "summary.json").read_text())
    (plan,) = lines(d / "planner_sft.jsonl")
    events = lines(d / "replay.jsonl")
    check(plan["turns"] == summary["turns"] == len(events) <= 24, "invalid turn count")
    check(plan["success"] and summary["saved"] and summary["replay_success"], "unsuccessful")
    check(not summary["in_val400"], "overlap")
    check(
        plan["id"] == summary["episode_id"] and plan["initial_hash"] == summary["initial_hash"],
        "source mismatch",
    )
    answers = [r["content"] for r in plan["messages"] if r["role"] == "assistant"]
    check(len(answers) == len(events), "planner count")
    labels = lines(d / "grounder_sft.jsonl")
    keys = {(r["decision_turn"], r["view"]): r for r in labels}
    check(len(keys) == len(labels) == summary["grounder_samples"], "duplicate key")
    p = Pool("http://127.0.0.1:1/v1", d)
    try:
        reset(p, summary)
        result = []
        errors = []
        for i, (event, raw) in enumerate(zip(events, answers)):
            cmd, _, _ = parse_planner_output(raw, thinking=True, finish_reason="stop")
            check(cmd == event["action"], "JSON action mismatch")
            lab = event["label"]
            if lab["kind"]:
                parsed = parse_gui_command(json.dumps(cmd))
                check(parsed.target == lab["query"] and parsed.grounder_mode == "point_2d", "query mismatch")
                use = gate_label(event) is None
                check(use == lab["accepted"], "grounding gate mismatch")
                for j, side in enumerate(("v1", "v2")):
                    r = keys.pop((i, side), None)
                    check(use == (r is not None), "missing or extra training label")
                    if not use:
                        continue
                    path = d / r["messages"][0]["content"][0]["image"]
                    check(
                        r["pair_id"] == plan["id"] + f"_t{i:02d}" and r["query"] == parsed.target,
                        "wrong pair",
                    )
                    check(digest(path) == r["image_sha256"] == event["views"][side]["sha256"], "wrong frame")
                    check(r["epipolar_consistent"] and not r["enable_thinking"], "invalid label")
                    pt = json.loads(r["messages"][1]["content"])["point_2d"]
                    check(
                        len(pt) == 2 and all(type(x) is int and 0 <= x <= 1000 for x in pt), "invalid point"
                    )
                    check(pt == event["targets"][j], "used different coordinates")
            row = run_step(p, "new", dict(event, action=cmd), "")
            errors.append(float(np.linalg.norm(np.subtract(row["after"]["xyz_m"], event["after"]["xyz_m"]))))
            check(row["done"] == (i == len(events) - 1) and max(errors) < 0.001, "nondeterministic execution")
            result.append(row)
        check(not keys, "orphaned labels")
        lifts = assess(result)
        z = stable(p, d, summary["stability"]["release"])
        check(z["stable"] and all(z["final_goals"].values()), "not stable")
        evidence = dict(
            **z,
            repeat_success=True,
            turns=len(result),
            max_position_error_m=max(errors),
            tracker="CalibratedHand",
            uses_fixed_grounder_targets=True,
            excluded_pairs=summary["excluded_pairs"],
            lifts=lifts,
            episode_id=plan["id"],
        )
        dump(d / "release_check.json", evidence)
        print(d, "repeat stable", z["success_ticks_40"], "max error", max(errors))
    finally:
        if p._raw_env is not None:
            p._raw_env.close()


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        verify(Path(folder))
