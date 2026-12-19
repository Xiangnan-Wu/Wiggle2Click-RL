"""Convert verified B3 records to the existing robot SFT schema, without inference."""

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

from rft_gate import assistant, check, inspect, planner_action, rows

VIEWS = ("Image 1 — VIEW 1:", "Image 2 — VIEW 2:",
         "Image 3 — WRIST VIEW (close-up eye-in-hand camera looking directly between the fingers):")


def signature(actions):
    normalized = [{k: v for k, v in action.items() if k not in ("thought", "reasoning")} for action in actions]
    return hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()


def planner_row(folder, result, prefix, decisions):
    system = decisions[0]["system_prompt"]
    messages = [dict(role="system", content=system)]
    for row in decisions:
        check(row["system_prompt"] == system, "Planner system prompt changed within an episode")
        content = []
        for label, image in zip(VIEWS, row["pre"]["images"], strict=True):
            content.extend([dict(type="text", text=label), dict(type="image", image=f"{prefix}/{image}")])
        content.append(dict(type="text", text=row["user_text"]))
        reply = assistant(row["planner_response"])
        text = reply["content"]
        if reply.get("reasoning") and "</think>" not in text:
            text = "<think>\n" + reply["reasoning"] + "\n</think>\n" + text
        thought, _, _ = text.rpartition("</think>")
        check("```" not in thought and not re.search(r'"action"\s*:', thought),
              f"RFT reasoning still contains an action or code fence: {folder.name} turn {row['turn']}")
        check(planner_action(text) == row["planner_action"], "SFT label differs from executed Planner action")
        messages.extend([dict(role="user", content=content), dict(role="assistant", content=text)])
    uid = f"b3-retry2-{folder.name}"
    return dict(id=uid, episode_uid=uid, source="rft_b3_retry2", suite=result["suite"], task_id=result["task"],
                trial_id=result["trial"], instruction=decisions[0]["feedback"]["instruction"],
                success=True, pure_air_avoidance=True, enable_thinking=True, turns=len(decisions), messages=messages)


def grounder_rows(folder, episode, prefix, decisions, rejected):
    records = rows(folder / "grounder.jsonl")
    calls = {r["request_id"]: r for r in records if "request_id" in r}
    accepted_ids = set()
    for item in records:
        if "group" not in item:
            continue
        value = item.get("result")
        fb = decisions[item["decision_turn"]]["feedback"]
        group = item["group"]
        command = fb.get("resolved_command") or {}
        if (group["name"] != "ground_target_dual_view" or not isinstance(value, dict)
                or value.get("epipolar_consistent") is not True or fb.get("epipolar_rejected") is not False
                or not fb.get("executed") or command.get("target") != group.get("query")):
            continue
        kind = value.get("grounder_format")
        if kind not in ("point_2d", "bbox_2d") or command.get("grounder_mode") != kind:
            continue
        if any(command.get(f"view{i}") != value.get(f"center_v{i}_norm1000") for i in (1, 2)):
            continue
        pair = {}
        for request_id in range(group["start_request_id"], item["end_request_id"] + 1):
            r = calls.get(request_id, {})
            h = {k.lower(): v for k, v in r.get("view_headers", {}).items()}
            v = h.get("x-wiggle-view")
            if (r.get("decision_turn") != item["decision_turn"] or v not in ("v1", "v2")
                    or h.get("x-wiggle-expected-format") != kind or not h.get("x-wiggle-pair-id")
                    or r.get("request", {}).get("extra_body", {}).get("chat_template_kwargs", {}).get("enable_thinking") is not False
                    or "response" not in r):
                continue
            raw = assistant(r["response"])["content"]
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                continue
            key = f"{kind.split('_')[0]}_{v}"
            coords = parsed.get(kind) if isinstance(parsed, dict) else None
            if (not isinstance(coords, list) or len(coords) != (2 if kind == "point_2d" else 4)
                    or not all(type(c) in (int, float) and 0 <= c <= 1000 for c in coords)
                    or coords != value.get(key)):
                continue
            pair.setdefault(h["x-wiggle-pair-id"], {}).setdefault(v, []).append((r, raw))
        matched = [p for p in pair.values() if set(p) == {"v1", "v2"} and all(len(x) == 1 for x in p.values())]
        if len(matched) != 1:
            continue
        for v, [(r, raw)] in matched[0].items():
            rid = r["request_id"]
            if rid in accepted_ids:
                continue
            accepted_ids.add(rid)
            messages = [dict(role=m["role"], content=[dict(type="image", image=f"{prefix}/{p['path']}")
                        if p["type"] == "image" else p for p in m["content"]]) for m in r["messages"]]
            messages.append(dict(role="assistant", content=raw))
            yield dict(id=f"{episode['id']}-g{rid}", episode_id=episode["id"], source=episode["source"],
                       suite=episode["suite"], task_id=episode["task_id"], trial_id=episode["trial_id"],
                       query=group["query"], view=v, format=kind, epipolar_consistent=True,
                       epipolar_residual=value["epipolar_residual"], enable_thinking=False, messages=messages)
    rejected["unverified_or_not_used_grounder_calls"] += len(calls) - len(accepted_ids)


def copy_images(row, destination, origin, source_prefix=""):
    for m in row["messages"]:
        if not isinstance(m["content"], list):
            continue
        for part in m["content"]:
            if part["type"] != "image":
                continue
            path = Path(part["image"])
            check(not path.is_absolute() and ".." not in path.parts, f"unsafe image path: {path}")
            src = origin / (path.name if source_prefix else path)
            dst = destination / path
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            check(dst.stat().st_size > 0, f"empty image: {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("original", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    check(not a.out.exists(), f"refusing to overwrite {a.out}")
    report, verified = inspect(a.root, a.targets)
    check(report["complete"], json.dumps(report))
    original_p = rows(a.original / "planner_sft.jsonl")
    original_g = rows(a.original / "grounder_sft.jsonl")
    check(len(original_p) == 1400 and len(original_g) == 12718, "unexpected original robot data")
    seen = set()
    signatures = {(r["suite"], r["task_id"], signature([planner_action(m["content"]) for m in r["messages"]
                    if m["role"] == "assistant"])) for r in original_p if r["suite"] in report["suites"]}
    manifest, counts = [], Counter()
    work = Path(mkdtemp(prefix=f".{a.out.name}-", dir=a.out.parent))

    def emit(f, row, origin, prefix=""):
        check(row["id"] not in seen, f"duplicate ID {row['id']}")
        seen.add(row["id"])
        copy_images(row, work, origin, prefix)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (work / "planner_sft.jsonl").open("x") as planner, (work / "grounder_sft.jsonl").open("x") as grounder:
        for f, data in ((planner, original_p), (grounder, original_g)):
            for row in data:
                emit(f, row, a.original)
        for folder, result in verified:
            check(not (result["suite"] == "libero_goal" and result["trial"] >= 40), "RL held-out trial overlap")
            check((result["suite"], result["task"], result["fingerprint"]) not in signatures,
                  f"trajectory duplicates original data: {folder}")
            decisions = rows(folder / "decisions.jsonl")
            prefix = f"images/b3-retry2/{folder.name}"
            check(not (work / prefix).exists(), "image namespace collision")
            episode = planner_row(folder, result, prefix, decisions)
            emit(planner, episode, folder, prefix)
            counts["rft_planner_rows"] += len(decisions)
            for row in grounder_rows(folder, episode, prefix, decisions, counts):
                emit(grounder, row, folder, prefix)
                counts["rft_grounder_rows"] += 1
            manifest.append(dict(episode_uid=episode["id"], path=str(folder), result=result))
    (work / "manifest.json").write_text(json.dumps({"original_episodes": 1400, "rft": manifest}, indent=2))
    (work / "coverage_report.json").write_text(json.dumps({"episodes": 4500, **report, **counts}, indent=2))
    check(not a.out.exists(), "destination appeared during merge")
    work.rename(a.out)


if __name__ == "__main__":
    main()
