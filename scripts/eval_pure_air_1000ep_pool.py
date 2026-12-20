#!/usr/bin/env python3
"""Multi-GPU Concurrent LIBERO 4-Suite Evaluation Pool for Pure-Air (`hover=0.0`, `SAM2`) & Standard Models.

Supports both standard LIBERO benchmark protocols with 100% train-eval parity:
  - Full LIBERO 4-Suite (`--n-trials 50`): 4 suites x 10 tasks x 50 official init states = 2,000 episodes
  - Fast LIBERO 4-Suite (`--n-trials 25`): 4 suites x 10 tasks x 25 official init states = 1,000 episodes

Key properties:
  - Zero external collection-script dependencies (self-contained `_make_env` matching `WiggleLiberoEnv`).
  - Trial-major scheduling (trial 0 across all 40 tasks first, then trial 1, ... -> early unbiased SR estimates).
  - Pure-Air parity (`--mode pure_air`, default):
      * `PURE_AIR_SYSTEM_PROMPT` (`prompt_mode="pure"`, `grounder_format="hybrid"`, `disable_epipolar_overlay=True`)
      * `WiggleToClickConfig(dof=4, hover_meters=0.0, pure_air_avoidance=True, tau_epi=0.22, max_vlm_turns=24)`
      * `SAM2HandMaskTracker(rigid_3pt_guard=True)` with shared preloaded SAM 2.1 Hiera-Large
      * 3 views (`VIEW 1` 512x512 + `VIEW 2` 512x512 + `WRIST` 256x256) + floor-arena sideview z-adjust (`ws_z < 0.85`)
  - Resume-safe atomic POSIX flock queue + live `summary_report.json` & `BENCHMARK_REPORT.md`
  - Fail-only MP4 diagnostic videos capped at `--max-fail-videos-per-task` (gracefully skipped if `ffmpeg` absent)
  - Built-in `summarize_many` subcommand to produce a paper-ready multi-checkpoint Markdown/JSON comparison table.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
try:
    import torch as _torch

    _orig_torch_load = _torch.load

    def _compat_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    _torch.load = _compat_torch_load  # type: ignore[assignment]
except Exception:
    pass

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _make_env(suite: str, task_id: int, trial_id: int, gpu_id: int = 0):
    """Create a 512x512 dual-view + 256x256 wrist LIBERO env matching `WiggleLiberoEnv` 1:1."""
    from libero.libero import benchmark as lb, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore
    from wiggle2click.envs.libero_env import LiberoEnvAdapter

    bench = lb.get_benchmark_dict()[suite]()
    task = bench.get_task(int(task_id))
    instruction = str(task.language)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = bench.get_task_init_states(int(task_id))
    init_state = init_states[int(trial_id) % len(init_states)]

    skip_cam_obs = os.environ.get("WIGGLE_SKIP_UNUSED_CAM_OBS", "1").strip().lower() in ("1", "true", "yes")
    env_kwargs: dict[str, Any] = {
        "bddl_file_name": bddl,
        "camera_names": ["agentview", "sideview", "robot0_eye_in_hand"],
        "camera_heights": 512,
        "camera_widths": 512,
        "hard_reset": False,
    }
    if skip_cam_obs:
        env_kwargs["use_camera_obs"] = False
    # Respect MUJOCO_EGL_DEVICE_ID when set (matches WiggleLiberoEnv on multi-GPU nodes);
    # otherwise fall back to explicit render_gpu_device_id.
    if not os.environ.get("MUJOCO_EGL_DEVICE_ID") and int(gpu_id) >= 0:
        env_kwargs["render_gpu_device_id"] = int(gpu_id)

    raw_env = OffScreenRenderEnv(**env_kwargs)
    raw_env.seed(42 + int(trial_id))
    adapter = LiberoEnvAdapter(
        raw_env,
        layout="dual_fixed",
        cam1_name="agentview",
        cam2_name="sideview",
        render_size=512,
        include_wrist=True,
        wrist_render_size=256,
    )
    adapter.reset(init_state=init_state)
    for _ in range(10):
        adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)
    ws_z = float(adapter._ee_pos()[2])
    if ws_z < 0.85:
        cid = adapter.sim.model.camera_name2id("sideview")
        adapter.sim.model.cam_pos[cid, 2] -= 1.15 - ws_z
        adapter.sim.forward()
    return raw_env, adapter, instruction


class _CompactFailVideoRecorder:
    """Streams lightweight dual-view MP4 to temp path; keeps ONLY on failure up to cap."""

    def __init__(self, tmp_path: Path, size: int = 320, fps: int = 12, header: str = ""):
        self.tmp_path = tmp_path
        self.size = size
        self.header = header
        self.header_h = 28
        self.out_w = size * 2 + 4
        self.out_h = size + self.header_h
        self.phase = "INIT"
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.out_w}x{self.out_h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "26",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(tmp_path),
        ]
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def add_frame(self, batch: Any, repeat: int = 1) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        v1 = cv2.resize(batch.view1, (self.size, self.size), interpolation=cv2.INTER_AREA)
        v2 = cv2.resize(batch.view2, (self.size, self.size), interpolation=cv2.INTER_AREA)
        sep = np.full((self.size, 4, 3), 230, dtype=np.uint8)
        canvas = np.full((self.out_h, self.out_w, 3), 22, dtype=np.uint8)
        canvas[self.header_h :, :] = np.concatenate([v1, sep, v2], axis=1)
        label = f"{self.header} | {self.phase}"
        cv2.putText(canvas, label[:105], (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (238, 242, 255), 1, cv2.LINE_AA)
        raw = canvas.tobytes()
        try:
            for _ in range(max(1, repeat)):
                self._proc.stdin.write(raw)
        except BrokenPipeError:
            pass

    def finalize(self, keep_path: Optional[Path]) -> Optional[str]:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            self._proc = None
        if keep_path is None:
            self.tmp_path.unlink(missing_ok=True)
            return None
        if self.tmp_path.exists():
            keep_path.parent.mkdir(parents=True, exist_ok=True)
            os.replace(self.tmp_path, keep_path)
            return str(keep_path)
        return None


def _count_existing_fail_videos(task_dir: Path) -> int:
    if not task_dir.exists():
        return 0
    return sum(1 for _ in task_dir.glob("fail_trial_*.mp4"))


def _build_manifest(suites: list[str], tasks: list[int], trials: list[int], out_dir: Path) -> list[dict[str, Any]]:
    """Build trial-major queue skipping already completed error-free trials (resume-safe)."""
    jobs: list[dict[str, Any]] = []
    for tr in trials:
        for s in suites:
            for tid in tasks:
                jp = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
                if jp.exists():
                    try:
                        if json.loads(jp.read_text(encoding="utf-8")).get("error") is None:
                            continue
                    except Exception:
                        pass
                jobs.append({"suite": s, "task_id": tid, "trial": tr})
    return jobs


def _claim_job(queue_file: Path, lock_file: Path) -> Optional[dict[str, Any]]:
    with open(lock_file, "a+", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not queue_file.exists():
                return None
            lines = queue_file.read_text(encoding="utf-8").splitlines()
            if not lines:
                return None
            job = json.loads(lines[0])
            queue_file.write_text("\n".join(lines[1:]) + ("\n" if len(lines) > 1 else ""), encoding="utf-8")
            return job
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _eval_one_episode(
    *,
    suite: str,
    task_id: int,
    trial: int,
    base_url: str,
    model: str,
    out_dir: Path,
    sam2_ckpt: str,
    shared_pred: Any,
    eval_mode: str,
    max_turns: int,
    planner_temp: float,
    grounder_temp: float,
    max_tokens: int,
    max_fail_videos_per_task: int,
    gpu_id: int,
) -> dict[str, Any]:
    from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
    from wiggle2click.planner_format import PlannerFormatError, count_planner_turn, planner_format_mode
    from wiggle2click.tracker import SAM2HandMaskTracker
    from wiggle2click.types import CameraBatch
    from wiggle2click.vlm import (
        OpenAICompatibleGUIAgent,
        PURE_AIR_SYSTEM_PROMPT,
        PURE_SYSTEM_PROMPT,
        render_cursor_overlay,
    )

    t0 = time.time()
    t_dir = out_dir / suite / f"t{task_id:02d}"
    t_dir.mkdir(parents=True, exist_ok=True)
    res_p = t_dir / f"trial_{trial:02d}.json"
    vid_lock = out_dir / "_vidcap.lock"

    has_ffmpeg = shutil.which("ffmpeg") is not None
    want_video = has_ffmpeg and max_fail_videos_per_task > 0 and (_count_existing_fail_videos(t_dir) < max_fail_videos_per_task)
    tmp_vid = t_dir / f"_tmp_{os.getpid()}_tr{trial:02d}.mp4" if want_video else None
    rec: Optional[_CompactFailVideoRecorder] = None

    raw_env = None
    instruction = ""
    turns_log: list[dict[str, Any]] = []
    vlm_time_s = 0.0
    parse_errs = 0
    semantic = eval_mode == "semantic_click"
    format_mode = "strict" if semantic else planner_format_mode()
    format_counts = Counter()
    epi_rejs = 0
    succeeded = False
    err_str: Optional[str] = None
    saved_video: Optional[str] = None
    is_pure_air = semantic or eval_mode == "pure_air"

    try:
        raw_env, adapter, instruction = _make_env(suite, task_id, trial, gpu_id=gpu_id)
        if tmp_vid is not None:
            rec = _CompactFailVideoRecorder(
                tmp_vid, size=320, fps=12, header=f"{model} | {suite} t{task_id:02d} tr{trial:02d}"
            )
            tick = [0]

            def _on_sub(b: CameraBatch) -> None:
                tick[0] += 1
                if tick[0] % 3 == 0 and rec is not None:
                    rec.add_frame(b)

            adapter.on_substep_callback = _on_sub
            rec.add_frame(adapter.read_cameras(), repeat=4)

        if semantic:
            from wiggle2click.calibrated import CalibratedHand
            from wiggle2click.semantic import history_line
            tracker = CalibratedHand(adapter)
        else:
            tracker = SAM2HandMaskTracker(
                checkpoint=sam2_ckpt, device="cuda", predictor=shared_pred, rigid_3pt_guard=True,
            )
        vlm = OpenAICompatibleGUIAgent(
            model=model,
            base_url=base_url,
            api_key="EMPTY",
            temperature=planner_temp,
            grounding_temperature=grounder_temp,
            max_tokens=max_tokens,
            grounding_max_tokens=160,
            enable_thinking=True,
            planner_output_mode=format_mode,
            grounding_enable_thinking=False,
            system_prompt=PURE_AIR_SYSTEM_PROMPT if is_pure_air else PURE_SYSTEM_PROMPT,
            prompt_mode="semantic_click" if semantic else "pure",
            grounder_format="hybrid",
            timeout=120.0,
        )
        vlm.disable_epipolar_overlay = True

        cfg = WiggleToClickConfig(
            dof=4,
            mode="hand_keypoints",
            max_vlm_turns=max_turns,
            tau_epi=0.22,
            hover_meters=0.0 if is_pure_air else 0.11,
            pure_air_avoidance=is_pure_air,
            pinch_pad_depth_m=0.012,
            enable_epipolar_check=True,
            enable_self_discovery=not semantic,
            track_wrist_handle=True,
            early_stop_on_success=semantic,
        )
        agent = WiggleToClickAgent(vlm=vlm, tracker=tracker, config=cfg)
        agent.initialize(adapter)

        history: list[str] = []
        epi_line_v2 = None
        last_click_v1 = None

        for ti in range(max_turns):
            batch = adapter.read_cameras()
            if batch.wrist is None and hasattr(adapter, "render_wrist"):
                batch.wrist = adapter.render_wrist()
            agent.state = tracker.update(batch)
            prompt_img = render_cursor_overlay(
                batch, agent.state, epipolar_line_v2=epi_line_v2, last_click_v1=last_click_v1
            )
            grip_status = agent._gripper_status_str(adapter)

            t_v0 = time.time()
            try:
                cmd = vlm.predict(
                    prompt_img,
                    instruction,
                    history,
                    batch=batch,
                    state=agent.state,
                    gripper_status=grip_status,
                )
            except Exception as exc:
                vlm_time_s += time.time() - t_v0
                parse_errs += 1
                history.append(f"Turn {ti + 1} [PARSE_ERROR]: {exc}")
                turns_log.append({"turn": ti + 1, "action": "PARSE_ERROR", "msg": str(exc)[:180]})
                if (format_mode == "strict" and isinstance(exc, PlannerFormatError)) or parse_errs >= 3:
                    break
                continue
            finally:
                for issues, finish_reason, boundary_observed in vlm.last_planner_format_events:
                    count_planner_turn(format_counts, issues, finish_reason, boundary_observed=boundary_observed)
            vlm_time_s += time.time() - t_v0

            if cmd.action == "done":
                succeeded = bool(adapter.is_success())
                turns_log.append({"turn": ti + 1, "action": "done", "succ": succeeded})
                break

            summ = WiggleToClickAgent.format_action_summary(cmd)
            if rec is not None:
                rec.phase = f"T{ti+1}: {summ[:48]}"
                rec.add_frame(batch, repeat=2)

            t_s0 = time.time()
            out, epi_line_v2, last_click_v1, ep_done, slip_alert = agent.step_turn(
                adapter, cmd, batch, turn_idx=ti, max_turns=max_turns
            )
            if semantic:
                history.append(history_line(ti+1, vlm.last_semantic_action, out.message))
            else:
                history.append(f"Turn {ti + 1} [{summ}]: {out.message}")
            if slip_alert:
                history.append(slip_alert)
            if out.epipolar_rejected:
                epi_rejs += 1

            succ_now = bool(adapter.is_success())
            turns_log.append(
                {
                    "turn": ti + 1,
                    "action": summ,
                    "epi_rej": bool(out.epipolar_rejected),
                    "contact": bool(out.contact_triggered),
                    "succ": succ_now,
                    "step_s": round(time.time() - t_s0, 2),
                    "msg": out.message[:160],
                }
            )
            if succ_now:
                succeeded = True
                break
            if ep_done:
                break

        if rec is not None:
            if not succeeded:
                rec.phase = "FAIL"
                rec.add_frame(adapter.read_cameras(), repeat=8)
                keep_p: Optional[Path] = None
                with open(vid_lock, "a+", encoding="utf-8") as vlf:
                    fcntl.flock(vlf.fileno(), fcntl.LOCK_EX)
                    try:
                        if _count_existing_fail_videos(t_dir) < max_fail_videos_per_task:
                            keep_p = t_dir / f"fail_trial_{trial:02d}.mp4"
                    finally:
                        fcntl.flock(vlf.fileno(), fcntl.LOCK_UN)
                saved_video = rec.finalize(keep_p)
            else:
                rec.finalize(None)
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-500:]}"
        if rec is not None:
            rec.finalize(None)
    finally:
        if raw_env is not None:
            try:
                raw_env.close()
            except Exception:
                pass

    tot_s = round(time.time() - t0, 2)
    result = {
        "suite": suite,
        "task_id": task_id,
        "trial": trial,
        "instruction": instruction,
        "model": model,
        "mode": "semantic_click" if eval_mode == "semantic_click" else "pure_air_hover0_sam2_hybrid" if is_pure_air else "standard_hover11_sam2_hybrid",
        "success": bool(succeeded),
        "turns": len(turns_log),
        "parse_errors": parse_errs,
        "planner_format_mode": format_mode,
        "planner_format_counts": dict(format_counts),
        "epipolar_rejections": epi_rejs,
        "vlm_time_s": round(vlm_time_s, 2),
        "total_time_s": tot_s,
        "video_path": saved_video,
        "error": err_str,
        "history": turns_log,
    }
    tmp_j = res_p.with_suffix(".json.tmp")
    tmp_j.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_j, res_p)
    return result


def aggregate_report(
    out_dir: Path,
    suites: list[str],
    n_tasks: int,
    n_trials: int,
    model_label: str,
    eval_mode: str = "pure_air",
) -> dict[str, Any]:
    from wiggle2click.planner_format import planner_format_metrics

    disk_gb = round(shutil.disk_usage(out_dir).free / (1024**3), 2)
    expected_total = len(suites) * n_tasks * n_trials
    summary: dict[str, Any] = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "version": model_label,
        "mode": "semantic_click" if eval_mode == "semantic_click" else "pure_air_hover0_sam2_hybrid" if eval_mode == "pure_air" else "standard_hover11_sam2_hybrid",
        "n_suites": len(suites),
        "n_tasks": n_tasks,
        "n_trials": n_trials,
        "expected_total": expected_total,
        "completed": 0,
        "successes": 0,
        "errors": 0,
        "fail_videos_saved": 0,
        "success_videos_found": 0,
        "disk_free_gb": disk_gb,
        "mean_time_s": 0.0,
        "mean_vlm_time_s": 0.0,
        "mean_turns": 0.0,
        "suites": {},
    }
    all_t, all_v, all_tr = [], [], []
    formats_by_mode = defaultdict(lambda: defaultdict(Counter))
    for s in suites:
        s_comp = s_succ = s_err = 0
        s_t, s_tr = [], []
        tasks_map = {}
        for tid in range(n_tasks):
            t_comp = t_succ = 0
            instr = ""
            t_dir = out_dir / s / f"t{tid:02d}"
            f_vids = _count_existing_fail_videos(t_dir)
            if t_dir.exists():
                for tr in range(n_trials):
                    jp = t_dir / f"trial_{tr:02d}.json"
                    if not jp.exists():
                        continue
                    try:
                        d = json.loads(jp.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    t_comp += 1
                    if d.get("planner_format_mode") and d.get("planner_format_counts"):
                        formats_by_mode[d["planner_format_mode"]][s].update(d["planner_format_counts"])
                    if d.get("instruction"):
                        instr = d["instruction"]
                    if d.get("success"):
                        t_succ += 1
                        if d.get("video_path") and Path(d["video_path"]).exists():
                            summary["success_videos_found"] += 1
                    if d.get("error"):
                        s_err += 1
                    if isinstance(d.get("total_time_s"), (int, float)):
                        s_t.append(float(d["total_time_s"]))
                        all_t.append(float(d["total_time_s"]))
                    if isinstance(d.get("vlm_time_s"), (int, float)):
                        all_v.append(float(d["vlm_time_s"]))
                    if isinstance(d.get("turns"), (int, float)):
                        s_tr.append(float(d["turns"]))
                        all_tr.append(float(d["turns"]))
            summary["fail_videos_saved"] += f_vids
            s_comp += t_comp
            s_succ += t_succ
            tasks_map[f"t{tid:02d}"] = {
                "instruction": instr,
                "completed": t_comp,
                "success": t_succ,
                "sr_pct": round(100.0 * t_succ / t_comp, 1) if t_comp > 0 else 0.0,
                "fail_videos": f_vids,
            }
        summary["completed"] += s_comp
        summary["successes"] += s_succ
        summary["errors"] += s_err
        summary["suites"][s] = {
            "completed": s_comp,
            "success": s_succ,
            "sr_pct": round(100.0 * s_succ / s_comp, 1) if s_comp > 0 else 0.0,
            "mean_turns": round(float(np.mean(s_tr)), 2) if s_tr else 0.0,
            "mean_time_s": round(float(np.mean(s_t)), 1) if s_t else 0.0,
            "tasks": tasks_map,
        }
    summary["overall_sr_pct"] = (
        round(100.0 * summary["successes"] / summary["completed"], 2) if summary["completed"] else 0.0
    )
    gso_c = sum(
        summary["suites"][s]["completed"]
        for s in ("libero_spatial", "libero_object", "libero_goal")
        if s in summary["suites"]
    )
    gso_s = sum(
        summary["suites"][s]["success"]
        for s in ("libero_spatial", "libero_object", "libero_goal")
        if s in summary["suites"]
    )
    summary["gso_3suite_completed"] = gso_c
    summary["gso_3suite_success"] = gso_s
    summary["gso_3suite_sr_pct"] = round(100.0 * gso_s / gso_c, 2) if gso_c else 0.0
    summary["mean_time_s"] = round(float(np.mean(all_t)), 1) if all_t else 0.0
    summary["mean_vlm_time_s"] = round(float(np.mean(all_v)), 1) if all_v else 0.0
    summary["mean_turns"] = round(float(np.mean(all_tr)), 2) if all_tr else 0.0
    summary["planner_format"] = {
        mode: planner_format_metrics(counts, "eval/planner_format")
        for mode, counts in sorted(formats_by_mode.items())
    }

    rep_p = out_dir / "summary_report.json"
    tmp_p = out_dir / f"summary_report_{os.getpid()}.json.tmp"
    tmp_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_p, rep_p)

    mode_title = "Calibrated semantic click" if eval_mode == "semantic_click" else "Pure-Air" if eval_mode == "pure_air" else "Standard"
    lines = [
        f"# LIBERO {len(suites)}-Suite {expected_total:,}-Episode Benchmark Report — {mode_title} (`{model_label}`)",
        "",
        f"- **Updated**: `{summary['updated_at']}`",
        f"- **Protocol**: `{len(suites)} suites x {n_tasks} tasks x {n_trials} trials = {expected_total:,} episodes` (`{summary['mode']}`)",
        f"- **Progress**: **{summary['completed']} / {expected_total}** ({100.0 * summary['completed'] / max(1, expected_total):.1f}%)",
        f"- **Overall {len(suites)}-Suite SR**: **{summary['successes']} / {summary['completed']} ({summary['overall_sr_pct']:.2f}%)**",
        f"- **In-Domain 3-Suite (G/S/O) SR**: **{gso_s} / {gso_c} ({summary['gso_3suite_sr_pct']:.2f}%)**",
        f"- **Runtime Errors**: `{summary['errors']} / {summary['completed']}`",
        f"- **Timing**: mean total `{summary['mean_time_s']}s` / ep, mean VLM `{summary['mean_vlm_time_s']}s` / ep, mean turns `{summary['mean_turns']}`",
        f"- **Diagnostic Fail Videos Saved**: `{summary['fail_videos_saved']}` (disk free: `{disk_gb} GB`)",
        "",
        "## 1. Per-Suite Summary",
        "",
        "| Suite | Completed | Successes | Success Rate (%) | Mean Turns | Mean Time (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for s in suites:
        sd = summary["suites"][s]
        lines.append(
            f"| `{s}` | {sd['completed']} | {sd['success']} | **{sd['sr_pct']:.1f}%** | {sd['mean_turns']} | {sd['mean_time_s']} |"
        )
    lines.append(
        f"| **In-Domain G/S/O (3 Suites)** | **{gso_c}** | **{gso_s}** | **{summary['gso_3suite_sr_pct']:.2f}%** | - | - |"
    )
    lines.append(
        f"| **Overall ({len(suites)} Suites)** | **{summary['completed']}** | **{summary['successes']}** | **{summary['overall_sr_pct']:.2f}%** | **{summary['mean_turns']}** | **{summary['mean_time_s']}** |"
    )
    lines.append("")
    lines.append(f"## 2. Full {len(suites) * n_tasks}-Task Breakdown")
    for s in suites:
        sd = summary["suites"][s]
        lines.extend(
            [
                "",
                f"### `{s}` — {sd['success']} / {sd['completed']} ({sd['sr_pct']:.1f}%)",
                "",
                "| Task | Instruction | Succ / Done | SR (%) | Fail Videos |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for tk, td in sd["tasks"].items():
            lines.append(
                f"| `{tk}` | {td['instruction']} | {td['success']} / {td['completed']} | {td['sr_pct']:.1f}% | {td['fail_videos']} |"
            )
    md_tmp = out_dir / f"BENCHMARK_REPORT_{os.getpid()}.md.tmp"
    md_tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(md_tmp, out_dir / "BENCHMARK_REPORT.md")
    return summary


def summarize_many(eval_dirs: list[Path], out_md: Path, out_json: Optional[Path] = None) -> list[dict[str, Any]]:
    """Aggregate multiple checkpoint `summary_report.json` files into one paper-ready comparison table."""
    rows: list[dict[str, Any]] = []
    for d in eval_dirs:
        sp = d / "summary_report.json" if d.is_dir() else d
        if not sp.exists():
            continue
        rep = json.loads(sp.read_text(encoding="utf-8"))
        suites_d = rep.get("suites", {})
        rows.append(
            {
                "label": str(rep.get("version") or sp.parent.name),
                "dir": str(sp.parent),
                "mode": str(rep.get("mode", "")),
                "completed": int(rep.get("completed", 0)),
                "expected_total": int(rep.get("expected_total", 0)),
                "libero_spatial": float(suites_d.get("libero_spatial", {}).get("sr_pct", 0.0)),
                "libero_object": float(suites_d.get("libero_object", {}).get("sr_pct", 0.0)),
                "libero_goal": float(suites_d.get("libero_goal", {}).get("sr_pct", 0.0)),
                "libero_10": float(suites_d.get("libero_10", {}).get("sr_pct", 0.0)),
                "gso_3suite_sr_pct": float(rep.get("gso_3suite_sr_pct", 0.0)),
                "overall_sr_pct": float(rep.get("overall_sr_pct", 0.0)),
                "mean_turns": float(rep.get("mean_turns", 0.0)),
                "mean_time_s": float(rep.get("mean_time_s", 0.0)),
                "errors": int(rep.get("errors", 0)),
            }
        )

    lines = [
        "# LIBERO Full 4-Suite Benchmark Comparison",
        "",
        f"- **Generated**: `{time.strftime('%Y-%m-%d %H:%M:%S')}`",
        "",
        "| Checkpoint | Done / Total | Spatial (%) | Object (%) | Goal (%) | LIBERO-10 (%) | G/S/O Avg (%) | **Overall 4-Suite (%)** | Mean Turns | Sec/Ep | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['label']}` | {r['completed']}/{r['expected_total']} | "
            f"{r['libero_spatial']:.1f} | {r['libero_object']:.1f} | {r['libero_goal']:.1f} | "
            f"{r['libero_10']:.1f} | {r['gso_3suite_sr_pct']:.2f} | **{r['overall_sr_pct']:.2f}** | "
            f"{r['mean_turns']:.2f} | {r['mean_time_s']:.1f} | {r['errors']} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main() -> int:
    default_sam2 = os.environ.get("SAM2_CHECKPOINT", str(REPO_ROOT / "weights" / "sam2.1_hiera_large.pt"))

    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init_queue")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_init.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    p_init.add_argument("--n-trials", type=int, default=None, help="Shorthand for --trials 0..(n-1) (e.g. 50 for full 2000-ep LIBERO)")
    p_init.add_argument("--trials", nargs="+", type=int, default=None)

    p_work = sub.add_parser("worker")
    p_work.add_argument("--worker-id", type=int, required=True)
    p_work.add_argument("--out-dir", required=True)
    p_work.add_argument("--base-url", required=True)
    p_work.add_argument("--model", required=True)
    p_work.add_argument("--model-label", default="wiggle2click_pure_air")
    p_work.add_argument("--sam2-ckpt", default=default_sam2)
    p_work.add_argument("--mode", choices=("pure_air", "standard", "semantic_click"), default="pure_air")
    p_work.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_work.add_argument("--n-tasks", type=int, default=10)
    p_work.add_argument("--max-turns", type=int, default=24)
    p_work.add_argument("--planner-temp", type=float, default=0.0)
    p_work.add_argument("--grounder-temp", type=float, default=0.0)
    p_work.add_argument("--max-tokens", type=int, default=4096)
    p_work.add_argument("--max-fail-videos-per-task", type=int, default=2)
    p_work.add_argument("--n-trials", type=int, default=50)
    p_work.add_argument("--gpu-id", type=int, default=0)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--model-label", default="wiggle2click_pure_air")
    p_rep.add_argument("--mode", choices=("pure_air", "standard", "semantic_click"), default="pure_air")
    p_rep.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_rep.add_argument("--n-tasks", type=int, default=10)
    p_rep.add_argument("--n-trials", type=int, default=50)

    p_sum = sub.add_parser("summarize_many")
    p_sum.add_argument("--eval-dirs", nargs="+", required=True)
    p_sum.add_argument("--out-md", required=True)
    p_sum.add_argument("--out-json", default="")

    args = ap.parse_args()

    if args.cmd == "summarize_many":
        rows = summarize_many(
            [Path(p) for p in args.eval_dirs],
            Path(args.out_md),
            Path(args.out_json) if args.out_json else None,
        )
        print(f"[EvalPool] Wrote comparison table for {len(rows)} checkpoints -> {args.out_md}", flush=True)
        return 0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "init_queue":
        if args.trials is not None:
            trials = list(args.trials)
        elif args.n_trials is not None:
            trials = list(range(int(args.n_trials)))
        else:
            trials = list(range(50))
        jobs = _build_manifest(args.suites, args.tasks, trials, out_dir)
        qf = out_dir / "_queue.jsonl"
        qf.write_text("\n".join(json.dumps(j) for j in jobs) + ("\n" if jobs else ""), encoding="utf-8")
        total_spec = len(args.suites) * len(args.tasks) * len(trials)
        print(
            f"[EvalPool] Initialized trial-major queue: {len(jobs)} pending / {total_spec} total "
            f"({len(args.suites)} suites x {len(args.tasks)} tasks x {len(trials)} trials) -> {qf}",
            flush=True,
        )
        return 0

    if args.cmd == "report":
        rep = aggregate_report(out_dir, args.suites, args.n_tasks, args.n_trials, args.model_label, eval_mode=args.mode)
        print(
            json.dumps(
                {
                    "version": rep["version"],
                    "completed": rep["completed"],
                    "expected_total": rep["expected_total"],
                    "overall_sr_pct": rep["overall_sr_pct"],
                    "gso_3suite_sr_pct": rep["gso_3suite_sr_pct"],
                    "errors": rep["errors"],
                    "suites": {
                        k: {"done": v["completed"], "succ": v["success"], "sr": v["sr_pct"]}
                        for k, v in rep["suites"].items()
                    },
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    # worker mode
    from wiggle2click.tracker import SAM2HandMaskTracker

    qf = out_dir / "_queue.jsonl"
    lf = out_dir / "_queue.lock"
    shared_pred = None
    if args.mode != "semantic_click":
        shared_pred = SAM2HandMaskTracker.load_shared_predictor(args.sam2_ckpt, device="cuda")
    print(f"[W{args.worker_id:02d}] Claiming episodes (mode={args.mode})...", flush=True)

    done_cnt = 0
    while True:
        job = _claim_job(qf, lf)
        if job is None:
            print(f"[W{args.worker_id:02d}] Queue empty after {done_cnt} episodes. Done!", flush=True)
            break
        s, tid, tr = job["suite"], int(job["task_id"]), int(job["trial"])
        res = _eval_one_episode(
            suite=s,
            task_id=tid,
            trial=tr,
            base_url=args.base_url,
            model=args.model,
            out_dir=out_dir,
            sam2_ckpt=args.sam2_ckpt,
            shared_pred=shared_pred,
            eval_mode=args.mode,
            max_turns=args.max_turns,
            planner_temp=args.planner_temp,
            grounder_temp=args.grounder_temp,
            max_tokens=args.max_tokens,
            max_fail_videos_per_task=args.max_fail_videos_per_task,
            gpu_id=args.gpu_id,
        )
        done_cnt += 1
        st = "SUCCESS" if res["success"] else ("ERROR" if res.get("error") else "FAIL")
        print(
            f"[W{args.worker_id:02d}] {s:14s} t{tid:02d} tr{tr:02d} -> {st:7s} "
            f"({res['turns']:2d}t, vlm={res['vlm_time_s']:5.1f}s, tot={res['total_time_s']:5.1f}s, "
            f"er={res['epipolar_rejections']}, vid={'KEPT' if res['video_path'] else 'DEL'})",
            flush=True,
        )
        if done_cnt % 4 == 0:
            try:
                aggregate_report(out_dir, args.suites, args.n_tasks, args.n_trials, args.model_label, eval_mode=args.mode)
            except Exception:
                pass

    try:
        aggregate_report(out_dir, args.suites, args.n_tasks, args.n_trials, args.model_label, eval_mode=args.mode)
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
