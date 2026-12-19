"""Fixed, in-distribution LIBERO monitor, evaluated by PEAR's live rollout replicas."""
import json
import random
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SEED = 42


def manifest():
    rng = random.Random(SEED)
    tasks = [
        {"suite": [suite], "task_id": [task], "trial_id": rng.sample(range(50), 10)}
        for suite in SUITES for task in range(10)
    ]
    return {"env_class": "pear.envs.wiggle_libero.env.WiggleLiberoEnv",
            "data_source": "suite", "seed": SEED, "env": tasks}


def key(env):
    return env["suite"], int(env["task_id"]), int(env["trial_id"])


def expected():
    return {(t["suite"][0], t["task_id"][0], trial)
            for t in manifest()["env"] for trial in t["trial_id"]}


def summarize(rows):
    ids = [key(row) for row in rows]
    if len(ids) != 400 or set(ids) != expected():
        raise ValueError("Incomplete, duplicate or unexpected LIBERO validation states")
    groups = defaultdict(list)
    for row in rows:
        suite, task, _ = key(row)
        for name in ("overall", suite, f"{suite}/task_{task}"):
            groups[name].append(int(row["success"]))
    return {name: {"success": sum(vals), "total": len(vals), "sr": sum(vals) / len(vals)}
            for name, vals in sorted(groups.items())}


def episode_row(extra):
    """Keep terminal diagnostics alongside the outcome without reading or retrying the action."""
    ep = extra["episode"]
    counts = extra.get("planner_format_counts")
    issues = extra.get("planner_format_issues")
    return {
        **ep["env"], "uid": ep["uid"], "success": bool(ep["success"]), "turns": ep["num_chunks"],
        "end_reason": extra.get("end_reason") or "unknown",
        "planner_format_counts": counts,
        "planner_format_issues": issues,
        "planner_finish_reason": extra.get("planner_finish_reason"),
        "last_response_tokens": extra.get("last_response_tokens"),
        # A budget stop can also be flagged as a truncation. Keep these dimensions separate.
        "format_invalid": bool(counts.get("invalid_turns", 0)) if counts is not None else None,
    }


def diagnostics(rows):
    result = {}
    for name in ("overall", *SUITES):
        group = [r for r in rows if name == "overall" or r["suite"] == name]
        failed = [r for r in group if not r["success"]]
        result[name] = {
            "total": len(group),
            "failures": len(failed),
            "failure_end_reasons": dict(Counter(r["end_reason"] for r in failed)),
            "format_failures": sum(r["format_invalid"] is True for r in failed),
            "format_unknown": sum(r["format_invalid"] is None for r in group),
            "failure_issues": dict(Counter(issue for r in failed for issue in r["planner_format_issues"] or [])),
        }
    return result


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def validate(trainer):
    import numpy as np
    import transfer_queue as tq
    from verl.utils import tensordict_utils as tu

    step = int(trainer.global_steps)
    dest = Path(trainer.config.trainer.validation_data_dir)
    dest.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    rows = {}
    print(f"LIBERO_VAL_BEGIN step={step} seed={SEED} expected=400", flush=True)
    for batch in trainer.val_dataloader:
        info = batch["extra_info"]
        selected = [key(json.loads(item["env"])) for item in info]
        for item in info:
            item["wiggle_val400"] = True
        # Retry only missing simulator results. A completed failed episode is a real score.
        pending = list(range(len(info)))
        for attempt in range(3):
            ids = [str(uuid.uuid4()) for _ in pending]
            payload = {k: v[pending] for k, v in batch.items()}
            payload["uid"] = np.array(ids, dtype=object)
            prompts = tu.get_tensordict(payload)
            tu.assign_non_tensor_data(prompts, "global_steps", step)
            tu.assign_non_tensor_data(prompts, "validate", True)
            tags = [{"is_prompt": True, "status": "pending", "global_steps": step} for _ in ids]
            tq.kv_batch_put(keys=ids, partition_id="val", tags=tags)
            trainer.agent_loop_manager.generate_sequences(prompts)
            result, _ = trainer.replay_buffer.sample(global_steps=step, partition_id="val", batch_size=len(ids))
            wanted = dict(zip(ids, pending))
            if result.keys:
                try:
                    fields = tq.kv_batch_get(keys=result.keys, partition_id="val", select_fields=["extra_fields"])
                    for k, field in zip(result.keys, fields["extra_fields"], strict=True):
                        extra = getattr(field, "data", field)
                        ep = extra["episode"]
                        uid, session, index = k.rsplit("_", 2)
                        state = key(ep["env"])
                        if (session, index) != ("0", "0") or state != selected[wanted.pop(uid)] or state in rows:
                            raise ValueError(f"Unexpected validation episode {state} for {k}")
                        rows[state] = episode_row(extra)
                finally:
                    tq.kv_clear(keys=result.keys, partition_id="val")
            pending = list(wanted.values())
            print(f"LIBERO_VAL_PROGRESS step={step} complete={len(rows)}/400 missing={len(pending)} attempt={attempt+1}", flush=True)
            if not pending:
                break
        if pending:
            raise RuntimeError(f"Missing LIBERO validation trials: {[selected[i] for i in pending]}")
    records = [rows[k] for k in sorted(rows)]
    scores = summarize(records)
    report = {"step": step, "seed": SEED, "seconds": round(time.monotonic() - started, 2), "scores": scores}
    report["diagnostics"] = diagnostics(records)
    write_json(dest / f"step_{step:03d}.json", {**report, "episodes": records})
    with (dest / "history.jsonl").open("a") as f:
        f.write(json.dumps(report) + "\n")
    print(f"LIBERO_VAL_END step={step} " + " ".join(
        f"{k}={scores[k]['success']}/{scores[k]['total']}" for k in ("overall", *SUITES)), flush=True)
    metrics = {f"val400/{k}/success_rate": v["sr"] for k, v in scores.items()}
    for name, group in report["diagnostics"].items():
        for key_name in ("format_failures", "format_unknown"):
            metrics[f"val400/{name}/{key_name}"] = group[key_name]
        if not group["format_unknown"]:
            metrics[f"val400/{name}/format_failure_rate"] = group["format_failures"] / group["total"]
    print("LIBERO_VAL_DIAGNOSTICS", json.dumps(report["diagnostics"]["overall"]), flush=True)
    return metrics


if __name__ == "__main__":
    path = Path(sys.argv[1])
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text()) != manifest():
        raise ValueError(f"Refusing to change validation states in {path}")
    write_json(path, manifest())
