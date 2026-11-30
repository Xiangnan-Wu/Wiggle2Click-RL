"""Persistent Multi-GPU Worker Pool for Full LIBERO 4-Suite Evaluation (SAM 2.1 + Qwen3.5-9B).

Features:
  - Loads SAM 2.1 Hiera-Large ONCE per worker process and reuses weights across all episodes;
  - Dynamic atomic file-lock task claiming (zero stragglers, auto load-balanced across 14 workers!);
  - Trial-major scheduling (completes trial 0 across all 40 tasks first, then trial 1, ..., trial 24);
  - Resume-safe: skips any episode whose `trial_XX.json` already exists without fatal error;
  - Strict fail-only video policy: deletes temp video on SUCCESS, saves MP4 ONLY on FAIL.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from scripts.eval_libero_gui_sam2 import run_episode_gui_sam2
from wiggle2click.tracker import SAM2HandMaskTracker


DEFAULT_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def build_manifest(
    suites: list[str],
    tasks: list[int],
    trials: list[int],
    out_dir: Path,
) -> list[dict]:
    """Build trial-major job list so all suites progress evenly from trial 0 upward."""
    jobs: list[dict] = []
    for tr in trials:
        for s in suites:
            for tid in tasks:
                res_p = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
                if res_p.exists():
                    try:
                        d = json.loads(res_p.read_text())
                        if d.get("error") is None:
                            continue
                    except Exception:
                        pass
                jobs.append({"suite": s, "task_id": tid, "trial": tr})
    return jobs


def claim_next_job(queue_file: Path, lock_file: Path) -> dict | None:
    """Atomically pop one job from the shared JSONL queue file using POSIX flock."""
    with open(lock_file, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not queue_file.exists():
                return None
            lines = queue_file.read_text().splitlines()
            if not lines:
                return None
            job = json.loads(lines[0])
            queue_file.write_text("\n".join(lines[1:]) + ("\n" if len(lines) > 1 else ""))
            return job
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def aggregate_report(out_dir: Path, suites: list[str], n_tasks: int, n_trials: int) -> dict:
    """Compute exact per-suite & per-task success rates + video audit."""
    summary: dict = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expected_total": len(suites) * n_tasks * n_trials,
        "completed": 0,
        "successes": 0,
        "errors": 0,
        "fail_videos_saved": 0,
        "success_videos_found": 0,
        "suites": {},
    }
    for s in suites:
        s_comp = s_succ = s_err = 0
        tasks_map = {}
        for tid in range(n_tasks):
            t_comp = t_succ = 0
            instr = ""
            t_dir = out_dir / s / f"t{tid:02d}"
            if t_dir.exists():
                for tr in range(n_trials):
                    jp = t_dir / f"trial_{tr:02d}.json"
                    if not jp.exists():
                        continue
                    try:
                        d = json.loads(jp.read_text())
                    except Exception:
                        continue
                    t_comp += 1
                    if d.get("instruction"):
                        instr = d["instruction"]
                    if d.get("success"):
                        t_succ += 1
                        if d.get("video_path") and Path(d["video_path"]).exists():
                            summary["success_videos_found"] += 1
                    else:
                        vp = t_dir / f"fail_trial_{tr:02d}.mp4"
                        if vp.exists():
                            summary["fail_videos_saved"] += 1
                    if d.get("error"):
                        s_err += 1
            s_comp += t_comp
            s_succ += t_succ
            tasks_map[f"t{tid:02d}"] = {
                "instruction": instr,
                "completed": t_comp,
                "success": t_succ,
                "sr_pct": round(100.0 * t_succ / t_comp, 1) if t_comp > 0 else 0.0,
            }
        summary["completed"] += s_comp
        summary["successes"] += s_succ
        summary["errors"] += s_err
        summary["suites"][s] = {
            "completed": s_comp,
            "success": s_succ,
            "sr_pct": round(100.0 * s_succ / s_comp, 1) if s_comp > 0 else 0.0,
            "tasks": tasks_map,
        }
    summary["overall_sr_pct"] = (
        round(100.0 * summary["successes"] / summary["completed"], 2)
        if summary["completed"] > 0 else 0.0
    )
    rep_p = out_dir / "summary_report.json"
    tmp_p = out_dir / "summary_report.json.tmp"
    tmp_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    os.replace(tmp_p, rep_p)
    return summary


def run_worker(args: argparse.Namespace) -> None:
    from libero.libero import benchmark  # type: ignore

    out_dir = Path(args.out_dir)
    queue_file = out_dir / "_queue.jsonl"
    lock_file = out_dir / "_queue.lock"

    print(f"[Worker {args.worker_id}] Loading shared SAM 2.1 on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {args.base_url}", flush=True)
    shared_pred = SAM2HandMaskTracker.load_shared_predictor(checkpoint=args.sam2_ckpt, device="cuda")
    print(f"[Worker {args.worker_id}] SAM 2.1 ready! Entering dynamic job loop...", flush=True)

    # Cache suite & init_states objects per worker to avoid repeated torch.load overhead
    suite_cache: dict[str, tuple[object, dict[int, object]]] = {}
    bd = benchmark.get_benchmark_dict()

    done_cnt = 0
    while True:
        job = claim_next_job(queue_file, lock_file)
        if job is None:
            print(f"[Worker {args.worker_id}] Queue empty after {done_cnt} episodes. Exiting cleanly.", flush=True)
            break
        s, tid, tr = job["suite"], int(job["task_id"]), int(job["trial"])
        res_p = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
        if res_p.exists():
            try:
                if json.loads(res_p.read_text()).get("error") is None:
                    continue
            except Exception:
                pass

        if s not in suite_cache:
            suite_cache[s] = (bd[s](), {})
        s_obj, init_map = suite_cache[s]
        if tid not in init_map:
            init_map[tid] = s_obj.get_task_init_states(tid)

        t0 = time.time()
        res = run_episode_gui_sam2(
            suite_name=s,
            task_id=tid,
            trial=tr,
            base_url=args.base_url,
            model=args.model,
            out_dir=out_dir,
            sam2_ckpt=args.sam2_ckpt,
            shared_predictor=shared_pred,
            suite_obj=s_obj,
            init_states=init_map[tid],
            save_fail_video=True,
        )
        done_cnt += 1
        st = "SUCCESS" if res["success"] else ("ERROR" if res.get("error") else "FAIL")
        print(
            f"[W{args.worker_id:02d}] {s} T{tid:02d} tr{tr:02d} -> {st} "
            f"(vlm={res['vlm_time_s']}s, tot={time.time()-t0:.1f}s, vid={'KEPT' if res['video_path'] else 'DEL'})",
            flush=True,
        )
        if done_cnt % 4 == 0:
            try:
                aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init_queue")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_init.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    p_init.add_argument("--trials", nargs="+", type=int, default=list(range(25)))

    p_work = sub.add_parser("worker")
    p_work.add_argument("--worker-id", type=int, required=True)
    p_work.add_argument("--out-dir", required=True)
    p_work.add_argument("--base-url", required=True)
    p_work.add_argument("--model", default="qwen35-9b")
    p_work.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    p_work.add_argument("--n-trials", type=int, default=25)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--n-trials", type=int, default=25)

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "init_queue":
        jobs = build_manifest(args.suites, args.tasks, args.trials, out_dir)
        q_file = out_dir / "_queue.jsonl"
        q_file.write_text("\n".join(json.dumps(j) for j in jobs) + ("\n" if jobs else ""))
        print(f"Initialized queue with {len(jobs)} pending episodes at {q_file}", flush=True)
    elif args.cmd == "worker":
        run_worker(args)
    elif args.cmd == "report":
        rep = aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
