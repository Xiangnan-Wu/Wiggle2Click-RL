"""Persistent Multi-GPU Worker Pool for Full 1,000-Episode LIBERO Evaluation of True Multi-Turn CUA (v9.3).

Features:
  - Runs the EXACT zero-hack, zero-magic genuine multi-turn CUA (`WiggleToClickAgent`, v9.3-hold-reanchor,
    full Planner thinking `max_tokens=2048`) across all 4 LIBERO suites x 10 tasks x 25 trials = 1,000 episodes.
  - Loads SAM 2.1 Hiera-Large ONCE per persistent worker process and reuses weights across all episodes.
  - Dynamic atomic POSIX flock job claiming (zero stragglers, auto load-balanced across 24-28 workers).
  - Trial-major scheduling (trial 0 across all 40 tasks first, then trial 1, ..., trial 24).
  - Resume-safe: skips any episode whose `trial_XX.json` already exists cleanly (`error is None`).
  - Bounded fail-only diagnostic video policy:
      * Deletes temp rollout video immediately on SUCCESS (0 success videos stored).
      * Keeps up to `--max-fail-videos-per-task` (default: 3) compact H.264 failure videos per task
        (<= 120 fail videos total across all 40 tasks, ~200-350 MB total!), with a live disk safety floor
        (`--min-free-gb 3.0`) so disk space can never exhaust overnight.
      * Always stores full trajectory JSON (`trial_XX.json`) and final dual-view JPEG (`final_trial_XX.jpg`)
        for every episode.
  - Continuously writes atomic `summary_report.json` and human-readable `BENCHMARK_REPORT.md`.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import shutil
import time
import traceback

from scripts.eval_libero_true_cua import run_true_cua_episode
from wiggle2click.tracker import SAM2HandMaskTracker


DEFAULT_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def build_manifest(
    suites: list[str],
    tasks: list[int],
    trials: list[int],
    out_dir: Path,
) -> list[dict]:
    """Build trial-major job list so all 4 suites progress evenly from trial 0 upward."""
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


def requeue_job(queue_file: Path, lock_file: Path, job: dict) -> None:
    """Atomically append a transiently failed job back to the tail of the shared queue."""
    with open(lock_file, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            lines = [ln for ln in queue_file.read_text().splitlines() if ln.strip()] if queue_file.exists() else []
            lines.append(json.dumps(job))
            queue_file.write_text("\n".join(lines) + "\n")
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def should_record_fail_video(
    task_dir: Path,
    out_dir: Path,
    max_fail_videos_per_task: int,
    min_free_gb: float,
) -> bool:
    """Check whether we should record a bounded fail-only diagnostic video for this episode."""
    if max_fail_videos_per_task <= 0:
        return False
    try:
        free_gb = shutil.disk_usage(out_dir).free / (1024.0 ** 3)
        if free_gb < min_free_gb:
            return False
    except Exception:
        return False
    if not task_dir.exists():
        return True
    existing = list(task_dir.glob("fail_trial_*.mp4"))
    return len(existing) < max_fail_videos_per_task


def enforce_task_fail_video_cap(
    task_dir: Path,
    lock_file: Path,
    saved_vid_path: str | None,
    max_fail_videos_per_task: int,
) -> str | None:
    """Under a brief flock, trim any overshoot if two workers failed the same task concurrently."""
    if not saved_vid_path:
        return None
    p = Path(saved_vid_path)
    if not p.exists():
        return None
    with open(lock_file, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            vids = sorted(task_dir.glob("fail_trial_*.mp4"))
            if len(vids) > max_fail_videos_per_task and p in vids[max_fail_videos_per_task:]:
                p.unlink(missing_ok=True)
                return None
            return str(p)
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def render_markdown_report(summary: dict) -> str:
    """Render a concise, publication-ready BENCHMARK_REPORT.md."""
    ver = summary.get("version", "v9.7-placement-fixes")
    lines = [
        f"# LIBERO 4-Suite 1,000-Episode Benchmark Report — True Multi-Turn CUA (`{ver}`)",
        "",
        f"- **Updated**: `{summary['updated_at']}`",
        f"- **Progress**: **{summary['completed']} / {summary['expected_total']}** "
        f"({100.0 * summary['completed'] / max(1, summary['expected_total']):.1f}%)",
        f"- **Overall Success Rate**: **{summary['successes']} / {summary['completed']} "
        f"({summary['overall_sr_pct']:.2f}%)**",
        f"- **Runtime Errors**: `{summary['errors']} / {summary['completed']}`",
        f"- **Timing**: mean total `{summary['mean_time_s']}s` / ep, mean VLM `{summary['mean_vlm_time_s']}s` / ep, "
        f"mean turns `{summary['mean_turns']}`",
        f"- **Diagnostic Fail Videos Saved**: `{summary['fail_videos_saved']}` "
        f"(success videos on disk: `{summary['success_videos_found']}`, disk free: `{summary['disk_free_gb']} GB`)",
        "",
        "---",
        "",
        "## 1. Per-Suite Summary",
        "",
        "| Suite | Completed | Successes | Success Rate (%) | Mean Turns | Mean Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s, sd in summary["suites"].items():
        lines.append(
            f"| `{s}` | {sd['completed']} | {sd['success']} | **{sd['sr_pct']:.1f}%** | "
            f"{sd['mean_turns']:.2f} | {sd['mean_time_s']:.1f} |"
        )
    lines.append(
        f"| **Overall (4 Suites)** | **{summary['completed']}** | **{summary['successes']}** | "
        f"**{summary['overall_sr_pct']:.2f}%** | **{summary['mean_turns']:.2f}** | **{summary['mean_time_s']:.1f}** |"
    )
    lines.extend(["", "---", "", "## 2. Full 40-Task Breakdown", ""])
    for s, sd in summary["suites"].items():
        lines.extend([
            f"### `{s}` — {sd['success']} / {sd['completed']} ({sd['sr_pct']:.1f}%)",
            "",
            "| Task | Instruction | Succ / Done | SR (%) | Fail Videos |",
            "|---|---|---:|---:|---:|",
        ])
        for tkey, td in sd["tasks"].items():
            lines.append(
                f"| `{tkey}` | {td['instruction']} | {td['success']} / {td['completed']} | "
                f"{td['sr_pct']:.1f}% | {td['fail_videos']} |"
            )
        lines.append("")
    return "\n".join(lines)


def aggregate_report(
    out_dir: Path,
    suites: list[str],
    n_tasks: int,
    n_trials: int,
    version: str = "v9.7-placement-fixes",
) -> dict:
    """Compute exact per-suite & per-task success rates + timing + video audit."""
    try:
        disk_free_gb = round(shutil.disk_usage(out_dir).free / (1024.0 ** 3), 2)
    except Exception:
        disk_free_gb = -1.0

    summary: dict = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": version,
        "mode": "true_multiturn_cua_zero_hack",
        "expected_total": len(suites) * n_tasks * n_trials,
        "completed": 0,
        "successes": 0,
        "errors": 0,
        "fail_videos_saved": 0,
        "success_videos_found": 0,
        "disk_free_gb": disk_free_gb,
        "mean_time_s": 0.0,
        "mean_vlm_time_s": 0.0,
        "mean_turns": 0.0,
        "suites": {},
    }
    all_times: list[float] = []
    all_vlm: list[float] = []
    all_turns: list[float] = []

    for s in suites:
        s_comp = s_succ = s_err = 0
        s_times: list[float] = []
        s_turns: list[float] = []
        tasks_map = {}
        for tid in range(n_tasks):
            t_comp = t_succ = t_fvids = 0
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
                    if d.get("total_time_s") is not None:
                        tv = float(d["total_time_s"])
                        all_times.append(tv)
                        s_times.append(tv)
                    if d.get("total_vlm_time_s") is not None:
                        all_vlm.append(float(d["total_vlm_time_s"]))
                    if d.get("turns") is not None:
                        tu = float(d["turns"])
                        all_turns.append(tu)
                        s_turns.append(tu)
                    if d.get("success"):
                        t_succ += 1
                        if d.get("video_path") and Path(d["video_path"]).exists():
                            summary["success_videos_found"] += 1
                    else:
                        vp = t_dir / f"fail_trial_{tr:02d}.mp4"
                        if vp.exists():
                            t_fvids += 1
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
                "fail_videos": t_fvids,
            }
        summary["completed"] += s_comp
        summary["successes"] += s_succ
        summary["errors"] += s_err
        summary["suites"][s] = {
            "completed": s_comp,
            "success": s_succ,
            "sr_pct": round(100.0 * s_succ / s_comp, 1) if s_comp > 0 else 0.0,
            "mean_turns": round(sum(s_turns) / len(s_turns), 2) if s_turns else 0.0,
            "mean_time_s": round(sum(s_times) / len(s_times), 1) if s_times else 0.0,
            "tasks": tasks_map,
        }

    summary["overall_sr_pct"] = (
        round(100.0 * summary["successes"] / summary["completed"], 2)
        if summary["completed"] > 0 else 0.0
    )
    summary["mean_time_s"] = round(sum(all_times) / len(all_times), 1) if all_times else 0.0
    summary["mean_vlm_time_s"] = round(sum(all_vlm) / len(all_vlm), 1) if all_vlm else 0.0
    summary["mean_turns"] = round(sum(all_turns) / len(all_turns), 2) if all_turns else 0.0

    rep_p = out_dir / "summary_report.json"
    tmp_p = out_dir / f"summary_report.json.tmp.{os.getpid()}"
    tmp_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    os.replace(tmp_p, rep_p)

    md_p = out_dir / "BENCHMARK_REPORT.md"
    tmp_md = out_dir / f"BENCHMARK_REPORT.md.tmp.{os.getpid()}"
    tmp_md.write_text(render_markdown_report(summary))
    os.replace(tmp_md, md_p)
    return summary


def run_worker(args: argparse.Namespace) -> None:
    from libero.libero import benchmark  # type: ignore

    out_dir = Path(args.out_dir)
    queue_file = out_dir / "_queue.jsonl"
    lock_file = out_dir / "_queue.lock"
    vid_lock_file = out_dir / "_vidcap.lock"

    print(
        f"[Worker {args.worker_id:02d}] Loading shared SAM 2.1 on CUDA_VISIBLE_DEVICES="
        f"{os.environ.get('CUDA_VISIBLE_DEVICES')} (EGL={os.environ.get('MUJOCO_EGL_DEVICE_ID')}) -> {args.base_url}",
        flush=True,
    )
    shared_pred = SAM2HandMaskTracker.load_shared_predictor(checkpoint=args.sam2_ckpt, device="cuda")
    print(f"[Worker {args.worker_id:02d}] SAM 2.1 ready! Entering dynamic job loop...", flush=True)

    suite_cache: dict[str, tuple[object, dict[int, object]]] = {}
    bd = benchmark.get_benchmark_dict()

    done_cnt = 0
    while True:
        job = claim_next_job(queue_file, lock_file)
        if job is None:
            print(f"[Worker {args.worker_id:02d}] Queue empty after {done_cnt} episodes. Exiting cleanly.", flush=True)
            break
        s, tid, tr = job["suite"], int(job["task_id"]), int(job["trial"])
        t_dir = out_dir / s / f"t{tid:02d}"
        t_dir.mkdir(parents=True, exist_ok=True)
        res_p = t_dir / f"trial_{tr:02d}.json"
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

        rec_fail_vid = should_record_fail_video(
            task_dir=t_dir,
            out_dir=out_dir,
            max_fail_videos_per_task=args.max_fail_videos_per_task,
            min_free_gb=args.min_free_gb,
        )
        v_mode = "fail_only" if rec_fail_vid else "none"
        fail_vid_p = t_dir / f"fail_trial_{tr:02d}.mp4"
        final_jpg_p = t_dir / f"final_trial_{tr:02d}.jpg"

        t0 = time.time()
        try:
            res = run_true_cua_episode(
                suite_name=s,
                task_id=tid,
                trial=tr,
                base_url=args.base_url,
                model=args.model,
                out_dir=out_dir,
                sam2_ckpt=args.sam2_ckpt,
                shared_predictor=shared_pred,
                max_turns=args.max_turns,
                enable_thinking=not args.no_thinking,
                max_tokens=args.max_tokens,
                device="cuda",
                suite_obj=s_obj,
                init_states=init_map[tid],
                episode_dir=t_dir,
                result_json_path=res_p,
                video_mode=v_mode,
                fail_video_path=fail_vid_p,
                video_crf=args.video_crf,
                video_substep_stride=args.video_substep_stride,
                save_turn_pngs=False,
                save_final_frame=True,
                final_frame_path=final_jpg_p,
                vlm_timeout=args.vlm_timeout,
                verbose=False,
                prompt_mode=args.prompt_mode,
                rigid_3pt_guard=(not args.no_rigid_3pt_guard),
                experiment_tag=args.version,
            )
            if not res["success"] and res.get("video_path"):
                kept = enforce_task_fail_video_cap(
                    t_dir, vid_lock_file, res["video_path"], args.max_fail_videos_per_task
                )
                if kept != res["video_path"]:
                    res["video_path"] = kept
                    tmp_j = res_p.with_suffix(res_p.suffix + f".tmp.{os.getpid()}")
                    tmp_j.write_text(json.dumps(res, indent=2, ensure_ascii=False))
                    os.replace(tmp_j, res_p)
        except Exception as exc:
            elapsed = round(time.time() - t0, 2)
            tb = traceback.format_exc(limit=8)
            err_s = repr(exc)
            retries = int(job.get("retries", 0))
            is_transient = any(
                tok in err_s
                for tok in (
                    "OutOfMemoryError",
                    "CUDA out of memory",
                    "CUDNN_STATUS",
                    "framebuffer is not complete",
                    "APIConnectionError",
                    "APITimeoutError",
                    "ReadTimeout",
                    "RemoteProtocolError",
                )
            )
            if is_transient and retries < 2:
                # Free VRAM/cache, back off briefly, and re-queue to tail so another healthy GPU finishes it cleanly!
                gc.collect()
                try:
                    import torch  # type: ignore
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                retry_job = {"suite": s, "task_id": tid, "trial": tr, "retries": retries + 1}
                requeue_job(queue_file, lock_file, retry_job)
                print(
                    f"[W{args.worker_id:02d}] {s} T{tid:02d} tr{tr:02d} -> TRANSIENT RETRY {retries + 1}/2 "
                    f"(tot={elapsed:.1f}s, err={err_s[:80]})",
                    flush=True,
                )
                time.sleep(5.0)
                continue
            res = {
                "mode": "true_multiturn_cua_zero_hack",
                "pinch_experiment": args.version,
                "suite": s,
                "task_id": tid,
                "trial": tr,
                "instruction": s_obj.get_task(tid).language,
                "model": args.model,
                "enable_thinking": not args.no_thinking,
                "success": False,
                "error": err_s,
                "traceback": tb,
                "turns": 0,
                "total_servo_steps": 0,
                "total_sim_steps": 0,
                "total_reprobes": 0,
                "epipolar_rejections": 0,
                "total_vlm_time_s": 0.0,
                "total_time_s": elapsed,
                "video_path": None,
                "traces": [],
            }
            tmp_j = res_p.with_suffix(res_p.suffix + f".tmp.{os.getpid()}")
            tmp_j.write_text(json.dumps(res, indent=2, ensure_ascii=False))
            os.replace(tmp_j, res_p)
        finally:
            # Release fragmented PyTorch CUDA cache between episodes so high-concurrency overnight pools stay OOM-free
            gc.collect()
            try:
                import torch  # type: ignore
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

        done_cnt += 1
        st = "SUCCESS" if res["success"] else ("ERROR" if res.get("error") else "FAIL")
        vid_tag = "KEPT" if res.get("video_path") else ("SKIP" if v_mode == "none" else "DEL")
        print(
            f"[W{args.worker_id:02d}] {s} T{tid:02d} tr{tr:02d} -> {st} "
            f"(turns={res.get('turns', 0)}, vlm={res.get('total_vlm_time_s', 0)}s, "
            f"tot={time.time()-t0:.1f}s, vid={vid_tag}"
            f"{', err=' + str(res['error'])[:80] if res.get('error') else ''})",
            flush=True,
        )
        if done_cnt % 2 == 0:
            try:
                aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials, version=args.version)
            except Exception:
                pass

    try:
        aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials, version=args.version)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU 1,000-Episode True-CUA LIBERO Benchmark Pool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init_queue")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_init.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    p_init.add_argument("--trials", nargs="+", type=int, default=list(range(25)))
    p_init.add_argument("--specs", nargs="+", default=None, help="Optional explicit suite:task_id:trial list")

    p_work = sub.add_parser("worker")
    p_work.add_argument("--worker-id", type=int, required=True)
    p_work.add_argument("--out-dir", required=True)
    p_work.add_argument("--base-url", required=True)
    p_work.add_argument("--model", default="qwen35-9b")
    p_work.add_argument("--version", default="v9.8a-rigid3pt-legacy")
    p_work.add_argument("--prompt-mode", choices=["legacy", "pure"], default="legacy")
    p_work.add_argument("--no-rigid-3pt-guard", action="store_true")
    p_work.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    p_work.add_argument("--n-trials", type=int, default=25)
    p_work.add_argument("--max-turns", type=int, default=12)
    p_work.add_argument("--max-tokens", type=int, default=2048)
    p_work.add_argument("--no-thinking", action="store_true")
    p_work.add_argument("--vlm-timeout", type=float, default=300.0)
    p_work.add_argument("--max-fail-videos-per-task", type=int, default=3)
    p_work.add_argument("--min-free-gb", type=float, default=3.0)
    p_work.add_argument("--video-crf", type=int, default=27)
    p_work.add_argument("--video-substep-stride", type=int, default=4)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--n-trials", type=int, default=25)
    p_rep.add_argument("--version", default="v9.8a-rigid3pt-legacy")

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "init_queue":
        if args.specs:
            jobs = []
            for sp in args.specs:
                s, tid_s, tr_s = sp.split(":")
                tid, tr = int(tid_s), int(tr_s)
                res_p = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
                if res_p.exists():
                    try:
                        if json.loads(res_p.read_text()).get("error") is None:
                            continue
                    except Exception:
                        pass
                jobs.append({"suite": s, "task_id": tid, "trial": tr})
        else:
            jobs = build_manifest(args.suites, args.tasks, args.trials, out_dir)
        q_file = out_dir / "_queue.jsonl"
        q_file.write_text("\n".join(json.dumps(j) for j in jobs) + ("\n" if jobs else ""))
        print(f"Initialized queue with {len(jobs)} pending episodes at {q_file}", flush=True)
    elif args.cmd == "worker":
        run_worker(args)
    elif args.cmd == "report":
        rep = aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials, version=args.version)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
