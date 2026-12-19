"""Offline PEAR call stratification and paired Step20 scoring (standard library)."""
import argparse
import ast
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def records(path):
    with open(path) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "unknown" if v is None else v for k, v in row.items()})


def endpoint(trace):
    if trace.get("axis"):
        return trace["axis"].get("final", {})
    return (trace.get("phases") or [{}])[-1].get("final", {})


def strata(call, end):
    """One row per reported pair, plus an unknown row for untagged actions."""
    action = (call.get("action") or {}).get("action")
    if action not in ("click", "drag"):
        return
    d = call.get("executor") or {}
    final = endpoint(d)
    success = end.get("success", call.get("success") if call.get("done") else None)
    for pair in d.get("grounding") or [{}]:
        yield dict(**{k: call["env"][k] for k in ("suite", "task_id", "trial_id")},
                   rollout_id=call["uid"], global_step=end.get("global_step"),
                   group_id=end.get("group_id"), turn=call.get("turn"), action=action,
                   target_kind=d.get("target_kind"), role=pair.get("role"),
                   pair_id=pair.get("pair_id"), residual=pair.get("residual"),
                   violation=pair.get("violation"), threshold=pair.get("threshold"),
                   reanchor=bool(d["reanchors"]) if d else None,
                   reprobe=bool(d["reprobes"]) if d else None, single_view=d.get("single_view"),
                   exit_reason=d.get("exit_reason"), final_error=final.get("weighted_rms"),
                   views=final.get("views"), success=success,
                   # Concordance with a fitted J is not an independent annotation of correctness.
                   target_geometry="inconsistent_under_J" if pair.get("violation") else
                                   ("consistent_under_J" if pair else None),
                   tracking_bias=None, correct_target_servo_miss=None,
                   aligned_then_failure=(not success if success is not None and d.get("converged")
                                         and final.get("views") == 2 and final.get("rank") == 3
                                         and d.get("exit_reason") == "converged" else None),
                   cause="unknown")


def avg(vals):
    vals = [v for v in vals if v is not None]
    return mean(vals) if vals else None


def stratify(calls, logs, dest):
    ends = {}
    for log in logs:
        with open(log) as f:
            for line in f:
                if "WIGGLE_EXECUTOR_END " in line:
                    literal = line.split("WIGGLE_EXECUTOR_END ", 1)[1]
                    end = ast.literal_eval(literal[:literal.rfind("}") + 1])
                    ends[end["rollout_id"]] = end
    rows = [row for path in calls for c in records(path) for row in strata(c, ends.get(c["uid"], {}))]
    write(dest / "pair_evidence.csv", rows)
    # Count each pair once even if a worker log was supplied twice.
    groups = defaultdict(dict)
    dims = ["suite", "task_id", "trial_id", "rollout_id", "global_step", "action",
            "target_kind", "role", "reanchor", "reprobe", "single_view", "violation", "success"]
    for r in rows:
        if r["pair_id"] is None:
            continue
        for k in ["overall", *dims, "joint"]:
            v = tuple(r[f] for f in dims) if k == "joint" else r.get(k, "all")
            groups[k, v][r["rollout_id"], r["pair_id"]] = r
    write(dest / "strata.csv", (dict(dimension=k, value=json.dumps(dict(zip(dims, v))) if k=="joint" else v,
                                    pairs=len(g), violation_rate=avg(x["violation"] for x in g.values()),
                                    mean_residual=avg(x["residual"] for x in g.values()),
                                    mean_control_error=avg(x["final_error"] for x in g.values()))
                               for (k, v), g in groups.items()))


def summarize(rows):
    turns = [x for r in rows for x in r["actions"]]
    clicks = [x for x in turns if x["action"] == "click"]
    traces = [x["executor"] for x in turns if x.get("executor") and x["action"] in ("click", "drag")]
    controls = [endpoint(d) for d in traces if endpoint(d)]
    errors = sorted(e["weighted_rms"] for e in controls if e["weighted_rms"] is not None)
    phases = [p for d in traces for p in d["phases"]]
    pairs = [g for d in traces for g in d["grounding"]]
    closes = [[x["empty"] for x in r["actions"] if "empty" in x] for r in rows]
    seconds = sum(r["seconds"] for r in rows)
    return dict(n=len(rows), success_rate=avg(r["success"] for r in rows),
                mean_turns=avg(r["turns"] for r in rows), clicks=len(clicks),
                moves_per_click=avg(c["moves"] for c in clicks), finite_errors=len(errors),
                mean_error=avg(errors), p95_error=errors[math.ceil(len(errors)*.95)-1] if errors else None,
                endpoints=len(controls), dual_view_rate=avg(e["views"] == 2 for e in controls),
                reanchors=sum(d["reanchors"] for d in traces), reprobes=sum(d["reprobes"] for d in traces),
                phases=len(phases), max_steps_rate=avg(p["exit_reason"] == "max_steps" for p in phases),
                zero_command_rate=avg(p["exit_reason"] == "zero_command" for p in phases),
                empty_first=avg(c[0] for c in closes if c), empty_later=avg(x for c in closes for x in c[1:]),
                epi_pairs=len(pairs), epi_violation_rate=avg(p["violation"] for p in pairs),
                mean_rollout_s=seconds/len(rows), rollouts_per_hour=3600*len(rows)/seconds)


def compare(a, b, dest):
    import runpy
    validation = runpy.run_path(str(Path(__file__).resolve().parents[1] / "wiggle2click/libero_validation.py"))
    key, expected = validation["key"], validation["expected"]
    def index(path):
        rows = list(records(path))
        by_id = {key(r): r for r in rows}
        if set(by_id) != expected() or len(rows) != 400:
            raise ValueError("Expected exactly the fixed 400 unique states per arm")
        return by_id

    left, right = index(a), index(b)
    if len({r["checkpoint"] for arm in (left, right) for r in arm.values()}) != 1:
        raise ValueError("Mismatched checkpoints")
    groups = defaultdict(list)
    for k in left:
        for level in ("overall", k[0], f"{k[0]}/{k[1]:02d}"):
            groups[level].append(k)
    scores = []
    for level, keys in groups.items():
        before, after = [summarize([arm[k] for k in keys]) for arm in (left, right)]
        scores.append(dict(group=level,
                           fail_to_win=sum(not left[k]["success"] and right[k]["success"] for k in keys),
                           win_to_fail=sum(left[k]["success"] and not right[k]["success"] for k in keys),
                           throughput_change=after["rollouts_per_hour"]/before["rollouts_per_hour"]-1,
                           **{"a_"+k: v for k,v in before.items()}, **{"b_"+k: v for k,v in after.items()}))
    write(dest / "paired.csv", scores)
    write(dest / "clicks.csv", (dict(arm=r["arm"], suite=r["suite"], task_id=r["task_id"],
        trial_id=r["trial_id"], turn=x["turn"], steps=x["moves"], reason=x["reason"])
        for arm in (left, right) for r in arm.values() for x in r["actions"] if x["action"] == "click"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--paired", nargs=2)
    mode.add_argument("--calls", nargs="+")
    p.add_argument("--end-log", nargs="+", default=[])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if args.paired:
        compare(*args.paired, args.output)
    else:
        stratify(args.calls, args.end_log, args.output)
