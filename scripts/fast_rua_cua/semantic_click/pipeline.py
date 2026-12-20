"""Collect Fast-RUA demonstrations or reconvert existing ones. Publish only audited SFT rows."""

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from pose3d import write_dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def eligible(suite, task, seed, index=Path("audit/state_join.csv")):
    with index.open(encoding="utf-8-sig") as f:
        row = next(
            (
                r
                for r in csv.DictReader(f)
                if (r["suite"], int(r["task_id"]), int(r["initial_state_id"])) == (suite, task, seed)
            ),
            None,
        )
    if row is None or row["in_val400"] != "0" or (suite == "libero_goal" and seed >= 40):
        raise ValueError(f"Missing or held-out state {suite} {task} {seed}")
    return row


def plan_jobs(episodes, tasks):
    jobs = {}
    for path in episodes:
        path = path.resolve()
        rec = json.loads((path / "teacher.json").read_text())
        key = (rec["suite"], int(rec["task"]), int(rec["seed"]))
        if eligible(*key)["state_hash"] != rec["state_hash"]:
            raise ValueError(f"Initial state mismatch in {path}")
        jobs[path.name] = path
    for spec in tasks:
        name, suite, task, seed = spec.split(":")
        eligible(suite, int(task), int(seed))
        jobs[name] = spec
    if len(jobs) != len(episodes) + len(tasks) or not jobs:
        raise ValueError("Supply at least one episode. Each name must be unique.")
    if any(not re.fullmatch(r"[a-zA-Z0-9][\w.-]*", n) for n in jobs):
        raise ValueError("Invalid episode name")
    return jobs


def worker(name, src, args):
    out = args.output / name
    out.mkdir()
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [
                str(ROOT),
                str(ROOT / "scripts"),
                str(HERE),
                str(HERE / "calibrated"),
                os.environ.get("PYTHONPATH", ""),
            ]
        ),
    )
    env.pop("TEACHER_TRACE", None)
    if args.processor:
        env["W2C_PROCESSOR"] = str(args.processor.resolve())
    work = out / "replay"
    record = dict(name=name, source=str(src), status="started")

    def save():
        (out / "status.json").write_text(json.dumps(record, indent=2))

    def run(step, *params):
        record.update(stage=step)
        save()
        with (out / f"{step}.log").open("w") as f:
            subprocess.run(
                [sys.executable, "-u", str(HERE / f"{step}.py"), *map(str, params)],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=True,
            )

    try:
        if isinstance(src, str):
            run("sample", out / "teacher", src)
            src = out / "teacher" / name
        if not json.loads((src / "stats.json").read_text())["success"]:
            raise ValueError("unsuccessful teacher")
        run("convert", src, work)
        run("replay_semantic", work)
        proof = json.loads((work / "boundaries/validation.json").read_text())
        if not proof["stability"]["stable"] or proof["stability"]["success_ticks_40"] != 40:
            raise ValueError("unstable release")
        if args.replay_only:
            record.update(status="replayed")
        else:
            run("progress_reverse", work, work / "drafts")
            run("build_sft", work, "--from-drafts")
            loader = json.loads((work / "loader.json").read_text())
            if args.check_harness:
                run("check_harness", work / "sft", out / "recorded_eval")
            record.update(
                status="ready",
                episode=proof["episode"],
                planner=loader["planner"],
                grounder=loader["grounder"],
                pose3d=loader["pose3d"],
            )
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        (out / "failure.log").write_text(traceback.format_exc())
    save()
    print(name, record["status"], record.get("stage"), flush=True)
    return record


def publish(root, records):
    """An atomic dataset containing only final verified rows, never intermediate replay labels."""
    ready = [r for r in records if r["status"] == "ready"]
    if not ready:
        return

    def paired_episodes(tmp, p, g):
        for rec in ready:
            src = root / rec["name"] / "replay" / "sft"
            eid = rec["episode"]
            if Path(eid).name != eid or eid in ("", ".", ".."):
                raise ValueError("Invalid episode id")
            row = (src / "planner_sft.jsonl").read_bytes()
            plan = json.loads(row)
            if plan["id"] != eid or not (plan["turns"] == rec["planner"] == rec["pose3d"]):
                raise ValueError(f"Planner/Pose audit mismatch for {eid}")
            pose = json.loads((src / "pose3d/planner_sft.jsonl").read_bytes())
            trajectory = json.loads((src / "pose3d/trajectories.jsonl").read_bytes())
            shutil.copytree(src / "images" / eid, tmp / "images" / eid)
            p.write(row)
            g.write((src / "grounder_sft.jsonl").read_bytes())
            yield tmp, plan, pose, trajectory

    with TemporaryDirectory(dir=root, prefix=".sft.partial-") as stage:
        tmp = Path(stage) / "sft"
        (tmp / "images").mkdir(parents=True)
        with (tmp / "planner_sft.jsonl").open("wb") as p, (tmp / "grounder_sft.jsonl").open("wb") as g:
            write_dataset(tmp / "pose3d", paired_episodes(tmp, p, g))
        tmp.rename(root / "sft")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", default=[], metavar="NAME:SUITE:TASK:STATE")
    parser.add_argument(
        "--episode", type=Path, action="append", default=[], help="Existing Fast-RUA episode directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--processor", type=Path, help="Local Qwen3.5-9B processor for SFT audit")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--replay-only", action="store_true", help="Stop before text generation and SFT export"
    )
    parser.add_argument(
        "--check-harness", action="store_true", help="Compare online requests to training rows in LIBERO"
    )
    args = parser.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE") or args.workers < 1:
        parser.error("Use a positive worker count and Python assertions on")
    if not args.replay_only and not (args.processor or os.getenv("W2C_PROCESSOR")):
        parser.error("Set --processor or W2C_PROCESSOR for training export")
    if args.replay_only and args.check_harness:
        parser.error("--check-harness requires SFT export")
    jobs = plan_jobs(args.episode, args.task)
    if set(jobs) & {"sft", "manifest.json"}:
        parser.error("Reserved episode name")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        records = list(ex.map(lambda job: worker(*job, args), jobs.items()))
    (args.output / "manifest.json").write_text(json.dumps(records, indent=2))
    publish(args.output, records)
    return int(any(r["status"] == "failed" for r in records))


if __name__ == "__main__":
    sys.exit(main())
