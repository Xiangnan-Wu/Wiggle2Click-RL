"""Verify the deployed B3 sampler artifacts without importing the training stack."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

GOALS = {"libero_spatial": 600, "libero_object": 400, "libero_goal": 1000, "libero_10": 1100}


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def quotas(path, goals):
    with path.open(encoding="utf-8-sig", newline="") as f:
        items = [((r["suite"], int(r["task_id"])), int(r["target_unique_success_episodes_soft"]))
                 for r in csv.DictReader(f)]
    targets = dict(items)
    check(len(items) == len(targets) == 40 and all(n > 0 for n in targets.values()), "invalid target rows")
    check(set(targets) == {(s, t) for s in goals for t in range(10)}, "invalid target coverage")
    check({s: sum(targets[s, t] for t in range(10)) for s in goals} == goals, "unexpected suite totals")
    return targets


def png(folder, name, sha=None):
    check(isinstance(name, str) and re.fullmatch(r"(?:decision-\d{2}-\d+|grounder-\d{4,})\.png", name),
          f"unexpected image name: {name}")
    with (folder / name).open("rb") as f:
        check(f.read(8) == b"\x89PNG\r\n\x1a\n", f"invalid PNG header: {name}")
        f.seek(-12, 2)
        check(f.read() == b"\x00\x00\x00\x00IEND\xaeB`\x82", f"incomplete PNG: {name}")
        if sha is not None:
            f.seek(0)
            check(hashlib.sha256(f.read()).hexdigest() == sha, f"Grounder image hash mismatch: {name}")


def assistant(response):
    return response["choices"][0]["message"]


def planner_action(raw):
    body = raw.rpartition("</think>")[-1].removesuffix("<|im_end|>").strip()
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", body, re.S)
    return json.loads(fenced[-1] if fenced else body)


def verify_episode(folder, result):
    suite, task, attempt = (result[k] for k in ("suite", "task", "tried"))
    check(folder.name == f"{suite}-t{task:02d}-{attempt + 1:05d}", "episode identity mismatch")
    check(load(folder / "reset.json")["trial_id"] == result["trial"], "reset trial mismatch")
    decisions = rows(folder / "decisions.jsonl")
    check(len(decisions) == result["executed_actions"] and 1 <= len(decisions) <= 24, "invalid turn count")
    actions = []
    for turn, row in enumerate(decisions, 1):
        feedback = row["feedback"]
        check(row["turn"] == turn and feedback["done"] is (turn == len(decisions)), "invalid terminal ordering")
        check(row["system_prompt"] and row["user_text"] and "state" in row["pre"], "missing Planner input")
        images = row["pre"]["images"]
        check(images == [f"decision-{turn-1:02d}-{i}.png" for i in range(3)], "bad view references")
        for name in images:
            png(folder, name)
        action = row["planner_action"]
        check(planner_action(assistant(row["planner_response"])["content"]) == action, "Planner action mismatch")
        actions.append({k: v for k, v in action.items() if k not in ("thought", "reasoning")})
    check(decisions[-1]["physical_success"] is True, "missing physical success")
    digest = hashlib.sha256(json.dumps(actions, sort_keys=True, ensure_ascii=True,
                                       separators=(",", ":")).encode()).hexdigest()
    check(digest == result["fingerprint"], "fingerprint mismatch")
    substeps = rows(folder / "substeps.jsonl")
    check(substeps and all(0 <= r["decision_turn"] < len(decisions) for r in substeps), "invalid control trace")
    calls = []
    for row in rows(folder / "grounder.jsonl"):
        check(0 <= row["decision_turn"] < len(decisions), "invalid Grounder turn")
        if "request_id" not in row:
            check("group" in row and "end_request_id" in row and ("result" in row or "error" in row),
                  "incomplete Grounder group")
            continue
        calls.append(row["request_id"])
        check(("response" in row) != ("request_error" in row), "missing Grounder response/error")
        images = [p for m in row["messages"] for p in m["content"] if p["type"] == "image"]
        check(len(images) == 1, "invalid single-image Grounder request")
        for image in images:
            png(folder, image["path"], image["sha256"])
    # Concurrent views are logged in completion order; IDs are allocated at request start.
    check(sorted(calls) == list(range(1, len(calls) + 1)), "Grounder request sequence mismatch")
    return digest


def inspect(root, targets_file, goals=GOALS):
    targets = quotas(targets_file, goals)
    check(root.is_dir(), f"RFT path not accessible: {root}")
    check((root / "targets.csv").read_bytes() == targets_file.read_bytes(), "deployed target file mismatch")
    counts, results, errors, fingerprints = Counter(), [], [], set()
    for folder in sorted((root / "episodes").iterdir()):
        if not folder.is_dir():
            continue
        try:
            result = load(folder / "result.json")
        except FileNotFoundError:
            # A worker may have died before publishing its result. It cannot count.
            continue
        except ValueError as exc:
            errors.append((folder.name, str(exc)))
            continue
        if result.get("accepted_unique_success") is not True:
            continue
        try:
            key = result["suite"], result["task"]
            check(key in targets and result["done"] is True and result["success"] is True
                  and result["error"] is None and result["error_stage"] is None, "invalid accepted result")
            signature = (*key, verify_episode(folder, result))
            check(signature not in fingerprints, "duplicate accepted trajectory")
            fingerprints.add(signature)
            counts[key] += 1
            results.append((folder, result))
        except (FileNotFoundError, ValueError, KeyError, TypeError, IndexError) as exc:
            errors.append((folder.name, str(exc)))

    summary = None
    try:
        summary = load(root / "summary.json")
    except FileNotFoundError:
        pass
    if summary is not None:
        totals = {(r["suite"], r["task"]): (r["kept"], r["target"], r["pending"]) for r in summary["tasks"]}
        if (len(summary["tasks"]) != len(targets) or
                totals != {key: (counts[key], q, 0) for key, q in targets.items()} or
                summary["accepted"] != len(results) or summary["soft_target"] != sum(goals.values())):
            errors.append(("summary.json", "task totals or pending counts disagree with artifacts"))
    # A terminal job with every accepted result verified on disk is also valid
    # if it exited before writing the optional aggregate summary.
    report = dict(complete=counts == targets and not errors,
                  summary_present=summary is not None,
                  suites={s: sum(counts[s, t] for t in range(10)) for s in goals},
                  tasks={f"{s}:{t}": {"verified": counts[s, t], "target": q} for (s, t), q in targets.items()},
                  valid_total=len(results), validation_errors=errors)
    return report, results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("--phase", required=True, choices=("Succeeded", "Failed", "Stopped"))
    a = p.parse_args()
    try:
        report, _ = inspect(a.root, a.targets)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(json.dumps({"complete": None, "error": str(exc), "phase": a.phase}), flush=True)
        return 20  # Cannot verify the source. Never treat an unreachable mount as an incomplete RFT.
    print(json.dumps({"phase": a.phase, **report}), flush=True)
    return 0 if report["complete"] else 10


if __name__ == "__main__":
    raise SystemExit(main())
