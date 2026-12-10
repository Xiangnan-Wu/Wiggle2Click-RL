#!/usr/bin/env python3
"""Detached server-side PEAR Phase A GRPO curriculum supervisor & 4-suite curve plotter.

Supports both standalone mode and hybrid_engine=True (3x vLLM across GPUs 5,6,7 + 16 concurrent SAM 2.1
workers across GPUs 4 & 5 = 2 full N=8 groups in flight simultaneously, preserving WIGGLE_MAX_TURN_TOKENS=8192).

Workflow:
  1. Ensures Frozen Grounder is healthy and Ray head (RAY_GPUS=5,6,7) is running.
  2. Launches Stage 1 GRPO on `libero_gso_all.json` (libero_spatial + libero_object + libero_goal)
     with verified ResearchBoost-Agent rollout engine optimizations enabled (optionally resuming from
     `--resume-from` into `--stage1-subdir`, while merging any prior `stage1/metrics_*.jsonl` into the
     unified 4-suite curve!).
  3. On every training step (dynamically for any batch_size and rollout.n, covering all judged rollout
     samples before filter_groups eviction), writes unified `suite_success_curve.csv`,
     `suite_success_curve.jsonl`, `curriculum_status.json`, and redraws `suite_success_curve.png`.
  4. When all three Stage-1 suites (`libero_spatial`, `libero_object`, `libero_goal`) reach >= 60%
     rolling per-group success rate (with >= 6 cumulative judged groups each), waits for the next
     completed `global_step_K` actor checkpoint, cleanly stops Stage 1, builds a clean handoff
     checkpoint (actor weights + optimizer state ONLY, fresh dataloader & transfer_queue), and
     launches Stage 2 on `libero_4suite_all.json` (+ `libero_10`).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
from typing import Any

SUITES_STAGE1 = ("libero_spatial", "libero_object", "libero_goal")
SUITES_ALL = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

CSV_FIELDS = [
    "step",
    "stage",
    "overall_step",
    "overall_macro",
    "overall_samples",
    "overall_groups",
    "avg_at_n",
    "zero_rate",
    "one_rate",
    "libero_spatial_step",
    "libero_spatial_rolling",
    "libero_spatial_macro",
    "libero_spatial_groups",
    "libero_spatial_samples",
    "libero_object_step",
    "libero_object_rolling",
    "libero_object_macro",
    "libero_object_groups",
    "libero_object_samples",
    "libero_goal_step",
    "libero_goal_rolling",
    "libero_goal_macro",
    "libero_goal_groups",
    "libero_goal_samples",
    "libero_10_step",
    "libero_10_rolling",
    "libero_10_macro",
    "libero_10_groups",
    "libero_10_samples",
]


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[curriculum {ts}] {msg}", flush=True)


def check_grounder_health(url: str) -> bool:
    health_url = url.rstrip("/")
    if health_url.endswith("/v1"):
        health_url = health_url[:-3] + "/health"
    else:
        health_url += "/health"
    try:
        with urllib.request.urlopen(health_url, timeout=5.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def ray_is_up(verl_env: str) -> bool:
    ray_bin = os.path.join(verl_env, "bin", "ray")
    r = subprocess.run([ray_bin, "status"], capture_output=True, text=True, timeout=15)
    return r.returncode == 0


def restart_ray_head(cfg: dict[str, str], log_dir: Path) -> None:
    verl_env = cfg["WORK_DIR"] + "/envs/verl"
    ray_bin = os.path.join(verl_env, "bin", "ray")
    log(
        "Stopping any prior Ray instance and starting clean Ray head on GPUs "
        + cfg["RAY_GPUS"]
        + f" (wiggle_libero={cfg['WIGGLE_SESSION_CAP']})"
    )
    subprocess.run([ray_bin, "stop", "--force"], capture_output=True, text=True, timeout=30)
    time.sleep(3)

    ray_env = os.environ.copy()
    ray_env.update({
        "WORK_DIR": cfg["WORK_DIR"],
        "MODEL": cfg["MODEL"],
        "LOCAL_DIR": cfg["LOCAL_DIR"],
        "RAY_GPUS": cfg["RAY_GPUS"],
        "START_GROUNDER": "0",
        "GROUNDER_PORT": cfg["GROUNDER_PORT"],
        "WIGGLE_SERVERS": cfg["WIGGLE_SESSION_CAP"],
        "LIBERO_SERVERS": cfg["WIGGLE_SESSION_CAP"],
        "PEAR_ROOT": cfg["PEAR_ROOT"],
    })
    ray_log = open(log_dir / "ray_head.log", "ab")
    subprocess.Popen(
        ["bash", f"{cfg['WIGGLE2CLICK_ROOT']}/pear_bridge/recipes/start_ray_4xh100.sh"],
        stdin=subprocess.DEVNULL,
        stdout=ray_log,
        stderr=ray_log,
        env=ray_env,
        start_new_session=True,
        close_fds=True,
    )
    for _ in range(40):
        time.sleep(2)
        if ray_is_up(verl_env):
            log("Ray head is UP and healthy.")
            return
    raise RuntimeError("Ray head failed to start within 80s; check ray_head.log")


def build_hybrid_hydra_args(cfg: dict[str, str]) -> list[str]:
    base = [f"trainer.max_actor_ckpt_to_keep={cfg.get('MAX_CKPT_TO_KEEP', '1')}"]
    if cfg.get("HYBRID_ENGINE", "0") != "1":
        return base
    return base + [
        "actor_rollout_ref.hybrid_engine=True",
        "trainer.v1.separate_async.hybrid_rollout.enable_switch=True",
        "actor_rollout_ref.rollout.enable_sleep_mode=True",
        "actor_rollout_ref.rollout.free_cache_engine=True",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={cfg['HYBRID_GPU_MEM_UTIL']}",
    ]


def launch_pear_stage(
    stage_name: str,
    stage_run_dir: Path,
    episodes_json: str,
    cfg: dict[str, str],
    extra_hydra_args: list[str] | None = None,
) -> subprocess.Popen:
    stage_run_dir.mkdir(parents=True, exist_ok=True)
    Path(cfg["WORK_DIR"], "cache", "inductor").mkdir(parents=True, exist_ok=True)
    Path(cfg["WORK_DIR"], "cache", "triton").mkdir(parents=True, exist_ok=True)
    # Reset deterministic round-robin counter inside fresh sim/ dir so worker->GPU split is exact
    rr_file = stage_run_dir / "sim" / ".sam2_gpu_rr"
    if rr_file.exists():
        try:
            rr_file.unlink()
        except OSError:
            pass

    env = os.environ.copy()
    env.update({
        "PEAR_ROOT": cfg["PEAR_ROOT"],
        "WORK_DIR": cfg["WORK_DIR"],
        "MODEL": cfg["MODEL"],
        "RUN": str(stage_run_dir),
        "LOCAL_DIR": cfg["LOCAL_DIR"],
        "LIBERO_PYTHON": cfg["LIBERO_PYTHON"],
        "LIBERO_CONFIG_PATH": cfg["LIBERO_CONFIG_PATH"],
        "WIGGLE2CLICK_ROOT": cfg["WIGGLE2CLICK_ROOT"],
        "SAM2_CHECKPOINT": cfg["SAM2_CHECKPOINT"],
        "WIGGLE_GROUNDER_URL": cfg["WIGGLE_GROUNDER_URL"],
        "WIGGLE_GROUNDER_MODEL": cfg["WIGGLE_GROUNDER_MODEL"],
        "WIGGLE_GROUNDER_TEMPERATURE": cfg.get("WIGGLE_GROUNDER_TEMPERATURE", "0.0"),
        "WIGGLE_GROUNDER_FORMAT": cfg.get("WIGGLE_GROUNDER_FORMAT", "hybrid"),
        "WIGGLE_PURE_AIR_AVOIDANCE": cfg.get("WIGGLE_PURE_AIR_AVOIDANCE", "0"),
        "WIGGLE_SHAPED_SUCCESS_REWARD": cfg.get("WIGGLE_SHAPED_SUCCESS_REWARD", cfg.get("WIGGLE_PURE_AIR_AVOIDANCE", "0")),
        "WIGGLE_JOINT_GROUNDER": cfg.get("WIGGLE_JOINT_GROUNDER", "0"),
        "WIGGLE_GROUNDER_ADV_SCALE": cfg.get("WIGGLE_GROUNDER_ADV_SCALE", "2.5"),
        "WIGGLE_MAX_GROUNDER_SUBTRAJS": cfg.get("WIGGLE_MAX_GROUNDER_SUBTRAJS", "12"),
        "WIGGLE_DISABLE_EPIPOLAR_OVERLAY": cfg.get("WIGGLE_DISABLE_EPIPOLAR_OVERLAY", "1" if cfg.get("WIGGLE_JOINT_GROUNDER", "0") == "1" else "0"),
        "WIGGLE_GROUNDER_EPI_GATING": cfg.get("WIGGLE_GROUNDER_EPI_GATING", "1"),
        "WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE": cfg.get("WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE", "0.05"),
        "WIGGLE_GROUNDER_EPI_PENALTY": cfg.get("WIGGLE_GROUNDER_EPI_PENALTY", "0.65"),
        "WIGGLE_GROUNDER_PARSE_PENALTY": cfg.get("WIGGLE_GROUNDER_PARSE_PENALTY", "1.0"),
        "WIGGLE_GROUNDER_EPI_TAU": cfg.get("WIGGLE_GROUNDER_EPI_TAU", "0.22"),
        "WIGGLE_GROUNDER_ADV_MEAN_CAP": cfg.get("WIGGLE_GROUNDER_ADV_MEAN_CAP", "0.0"),
        "ACTOR_LR": cfg.get("ACTOR_LR", "1e-6"),
        "ACTOR_ENTROPY_COEFF": cfg.get("ACTOR_ENTROPY_COEFF", "0.0"),
        "ACTOR_USE_KL_LOSS": cfg.get("ACTOR_USE_KL_LOSS", "True"),
        "ACTOR_KL_LOSS_COEFF": cfg.get("ACTOR_KL_LOSS_COEFF", "0.002"),
        "ACTOR_KL_LOSS_TYPE": cfg.get("ACTOR_KL_LOSS_TYPE", "low_var_kl"),
        "WIGGLE_ADAPTIVE_SAMPLING": cfg.get("WIGGLE_ADAPTIVE_SAMPLING", "0"),
        "WIGGLE_ADAPTIVE_ALPHA": cfg.get("WIGGLE_ADAPTIVE_ALPHA", "0.5"),
        "WIGGLE_ADAPTIVE_BETA": cfg.get("WIGGLE_ADAPTIVE_BETA", "1.5"),
        "WIGGLE_ADAPTIVE_FLOOR": cfg.get("WIGGLE_ADAPTIVE_FLOOR", "0.06"),
        "WIGGLE_ADAPTIVE_WINDOW": cfg.get("WIGGLE_ADAPTIVE_WINDOW", "8"),
        "WIGGLE_ADAPTIVE_WARMUP_GROUPS": cfg.get("WIGGLE_ADAPTIVE_WARMUP_GROUPS", "2"),
        "WIGGLE_ADAPTIVE_INIT_STATS": cfg.get("WIGGLE_ADAPTIVE_INIT_STATS", ""),
        "WIGGLE_SAM2_GPUS": cfg["WIGGLE_SAM2_GPUS"],
        "WIGGLE_SESSION_CAP": cfg["WIGGLE_SESSION_CAP"],
        "SESSIONS_PER_REPLICA": cfg["WIGGLE_SESSION_CAP"],
        "ROLLOUT_GPU_MEM_UTIL": cfg["ROLLOUT_GPU_MEM_UTIL"],
        "WIGGLE_EXTRA_PYTHONPATH": cfg["WIGGLE_EXTRA_PYTHONPATH"],
        "EPISODES": episodes_json,
        "VAL_EPISODES": cfg["VAL_EPISODES"],
        "BATCH": cfg["BATCH"],
        "N": cfg["N"],
        "STEPS": cfg["STEPS"],
        "EPOCHS": cfg["EPOCHS"],
        "SAVE_FREQ": cfg["SAVE_FREQ"],
        # Verified ResearchBoost-Agent optimizations (2.077x with CUDAGRAPH=1, 2.06x with CUDAGRAPH=0)
        "WIGGLE_SKIP_UNUSED_CAM_OBS": "1",
        "WIGGLE_SAM2_BF16_CACHE": "1",
        "WIGGLE_SAM2_BATCH_COMPILE_ENC": "1",
        "WIGGLE_SAM2_CUDNN_SDPA": "1",
        "WIGGLE_SAM2_BATCH_TRACK": "1",
        "WIGGLE_REUSE_MUJOCO_ENV": "1",
        "WIGGLE_SAM2_CUDAGRAPH_ENC": cfg.get("WIGGLE_SAM2_CUDAGRAPH_ENC", "1"),
        "WIGGLE_SAM2_FAST_MEM_ATTN": "1",
        "WIGGLE_SAM2_FAST_MEM_KV": "1",
        "WIGGLE_FAST_MUJOCO_STEP": "1",
        "TORCHINDUCTOR_CACHE_DIR": cfg["WORK_DIR"] + "/cache/inductor",
        "TRITON_CACHE_DIR": cfg["WORK_DIR"] + "/cache/triton",
    })
    cmd = ["bash", f"{cfg['WIGGLE2CLICK_ROOT']}/pear_bridge/recipes/run_phase_a_4xh100.sh"]
    hydra_args = build_hybrid_hydra_args(cfg)
    if extra_hydra_args:
        hydra_args.extend(extra_hydra_args)
    cmd.extend(hydra_args)

    launcher_log = open(stage_run_dir / "launcher.log", "ab")
    log(
        f"Launching {stage_name}: episodes={episodes_json} run={stage_run_dir} "
        f"hybrid={cfg.get('HYBRID_ENGINE','0')} session_cap={cfg['WIGGLE_SESSION_CAP']} "
        f"sam2_gpus={cfg['WIGGLE_SAM2_GPUS']} cudagraph={cfg.get('WIGGLE_SAM2_CUDAGRAPH_ENC','1')} "
        f"extra={hydra_args}"
    )
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=launcher_log,
        stderr=launcher_log,
        env=env,
        start_new_session=True,
        close_fds=True,
    )
    (stage_run_dir / "launcher.pid").write_text(f"{proc.pid}\n")
    return proc


def stop_process_group(proc: subprocess.Popen, label: str) -> None:
    if proc.poll() is not None:
        return
    log(f"Stopping {label} (pgid={proc.pid}) cleanly with SIGTERM...")
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    for _ in range(30):
        if proc.poll() is not None:
            log(f"{label} exited cleanly (rc={proc.returncode}).")
            return
        time.sleep(1)
    log(f"{label} did not exit after 30s; sending SIGKILL.")
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def parse_metrics_rows(stage_dir: Path, stage_idx: int) -> list[dict[str, Any]]:
    rows_by_step: dict[int, dict[str, Any]] = {}
    if not stage_dir.is_dir():
        return []
    for mf in sorted(glob.glob(str(stage_dir / "metrics_*.jsonl"))):
        try:
            with open(mf, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    step = rec.get("step")
                    data = rec.get("data") or {}
                    if step is None:
                        continue
                    step_i = int(step)
                    row: dict[str, Any] = {
                        "step": step_i,
                        "stage": stage_idx,
                        "overall_step": data.get("training/suite_success/overall", data.get("training/filter_groups/avg@n")),
                        "overall_macro": data.get("training/suite_macro_success/overall"),
                        "overall_samples": data.get("training/suite_samples/overall"),
                        "overall_groups": data.get("training/suite_groups/overall"),
                        "avg_at_n": data.get("training/filter_groups/avg@n"),
                        "zero_rate": data.get("training/filter_groups/passrate/zero"),
                        "one_rate": data.get("training/filter_groups/passrate/one"),
                    }
                    for s in SUITES_ALL:
                        row[f"{s}_step"] = data.get(f"training/suite_success/{s}")
                        row[f"{s}_rolling"] = data.get(f"training/suite_success_rolling/{s}")
                        row[f"{s}_macro"] = data.get(f"training/suite_macro_success/{s}")
                        row[f"{s}_groups"] = data.get(f"training/suite_groups/{s}")
                        row[f"{s}_samples"] = data.get(f"training/suite_samples/{s}")
                        row[f"{s}_cum_groups"] = data.get(f"training/suite_groups_cumulative/{s}")
                    rows_by_step[step_i] = row
        except OSError:
            continue
    return [rows_by_step[k] for k in sorted(rows_by_step)]


def write_curve_artifacts(
    base_run: Path,
    all_rows: list[dict[str, Any]],
    promotion_step: int | None,
    threshold: float,
) -> None:
    csv_path = base_run / "suite_success_curve.csv"
    jsonl_path = base_run / "suite_success_curve.jsonl"
    png_path = base_run / "suite_success_curve.png"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in CSV_FIELDS})

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r) + "\n")

    if not all_rows:
        return

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {
            "libero_spatial": "#1f77b4",
            "libero_object": "#ff7f0e",
            "libero_goal": "#2ca02c",
            "libero_10": "#d62728",
            "overall": "#222222",
        }
        labels = {
            "libero_spatial": "LIBERO-Spatial",
            "libero_object": "LIBERO-Object",
            "libero_goal": "LIBERO-Goal",
            "libero_10": "LIBERO-10 (Long)",
            "overall": "Overall (All Samples)",
        }

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.3]})

        for s in SUITES_ALL:
            xs = [r["step"] for r in all_rows if r.get(f"{s}_rolling") is not None]
            ys = [r[f"{s}_rolling"] * 100.0 for r in all_rows if r.get(f"{s}_rolling") is not None]
            if xs:
                ax1.plot(xs, ys, marker="o", markersize=3.5, linewidth=2.0, color=colors[s], label=f"{labels[s]} (rolling 16 grp)")
        xs_o = [r["step"] for r in all_rows if r.get("overall_step") is not None]
        ys_o = [r["overall_step"] * 100.0 for r in all_rows if r.get("overall_step") is not None]
        if xs_o:
            ax1.plot(xs_o, ys_o, linestyle="--", linewidth=1.4, alpha=0.65, color=colors["overall"], label="Overall (per-step)")

        ax1.axhline(threshold * 100.0, color="#666666", linestyle=":", linewidth=1.4, label=f"Promotion threshold ({threshold*100:.0f}%)")
        if promotion_step is not None:
            ax1.axvline(promotion_step, color="#9467bd", linestyle="-.", linewidth=1.6, label=f"LIBERO-10 added (step {promotion_step})")
            ax2.axvline(promotion_step, color="#9467bd", linestyle="-.", linewidth=1.6)

        ax1.set_ylabel("Success Rate (%)")
        ax1.set_ylim(-3, 105)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper left", fontsize=8.5, ncol=2)
        ax1.set_title("Wiggle-to-Click x PEAR GRPO: LIBERO 4-Suite Rollout Success Rate (All Samples Pre-Update)")

        for s in SUITES_ALL:
            xs = [r["step"] for r in all_rows if r.get(f"{s}_step") is not None]
            ys = [r[f"{s}_step"] * 100.0 for r in all_rows if r.get(f"{s}_step") is not None]
            if xs:
                ax2.scatter(xs, ys, s=26, alpha=0.8, color=colors[s], label=f"{labels[s]} (step)")
        ax2.set_xlabel("GRPO Training Step")
        ax2.set_ylabel("Per-Step Suite Rate (%)")
        ax2.set_ylim(-3, 105)
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper left", fontsize=8, ncol=4)

        fig.tight_layout()
        tmp_png = base_run / ".suite_success_curve.tmp.png"
        fig.savefig(tmp_png, dpi=150)
        plt.close(fig)
        tmp_png.replace(png_path)
    except Exception as exc:
        log(f"Warning: matplotlib plot failed: {exc}")


def find_ready_checkpoint(stage_dir: Path, min_step: int) -> tuple[int, Path] | None:
    ckpt_root = stage_dir / "ckpt"
    tracker = ckpt_root / "latest_checkpointed_iteration.txt"
    if not tracker.is_file():
        return None
    try:
        step = int(tracker.read_text().strip())
    except ValueError:
        return None
    if step < min_step:
        return None
    step_dir = ckpt_root / f"global_step_{step}"
    actor_dir = step_dir / "actor"
    if actor_dir.is_dir():
        return step, step_dir
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-run", required=True)
    ap.add_argument("--stage1-subdir", default="stage1")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--min-groups-per-suite", type=int, default=6)
    ap.add_argument("--poll-seconds", type=int, default=15)
    ap.add_argument("--batch", default="8")
    ap.add_argument("--rollout-n", default="8")
    ap.add_argument("--session-cap", default="")
    ap.add_argument("--save-freq", default="5")
    ap.add_argument("--steps", default="500")
    ap.add_argument("--sam2-gpus", default="4,4,4,5")
    ap.add_argument("--cudagraph-enc", default="1")
    ap.add_argument("--rollout-gpu-mem-util", default="0.68")
    ap.add_argument("--hybrid-engine", action="store_true")
    ap.add_argument("--hybrid-gpu-mem-util", default="0.68")
    ap.add_argument("--ray-gpus", default="5,6,7")
    ap.add_argument("--grounder-temperature", default="1.0")
    ap.add_argument("--grounder-format", default="hybrid")
    ap.add_argument("--pure-air-avoidance", action="store_true", default=False)
    ap.add_argument("--no-pure-air-avoidance", dest="pure_air_avoidance", action="store_false")
    ap.add_argument("--shaped-success-reward", action="store_true", default=False)
    ap.add_argument("--no-shaped-success-reward", dest="shaped_success_reward", action="store_false")
    ap.add_argument("--joint-grounder", action="store_true")
    ap.add_argument("--grounder-adv-scale", default="2.5")
    ap.add_argument("--max-grounder-subtrajs", default="12")
    ap.add_argument("--disable-epipolar-overlay", action="store_true")
    ap.add_argument("--enable-epipolar-overlay", action="store_true")
    ap.add_argument("--grounder-epi-gating", action="store_true", default=True)
    ap.add_argument("--no-grounder-epi-gating", dest="grounder_epi_gating", action="store_false")
    ap.add_argument("--grounder-neg-consistent-scale", default="0.05")
    ap.add_argument("--grounder-epi-penalty", default="0.65")
    ap.add_argument("--grounder-parse-penalty", default="1.0")
    ap.add_argument("--grounder-epi-tau", default="0.22")
    ap.add_argument("--grounder-adv-mean-cap", default="0.0")
    ap.add_argument("--lr", default="1e-6")
    ap.add_argument("--entropy-coeff", default="0.0")
    ap.add_argument("--use-kl-loss", default="True")
    ap.add_argument("--kl-loss-coeff", default="0.002")
    ap.add_argument("--kl-loss-type", default="low_var_kl")
    ap.add_argument("--reset-optimizer", action="store_true")
    ap.add_argument("--skip-grounder-health", action="store_true")
    ap.add_argument("--adaptive-sampling", action="store_true")
    ap.add_argument("--adaptive-alpha", default="0.5")
    ap.add_argument("--adaptive-beta", default="1.5")
    ap.add_argument("--adaptive-floor", default="0.06")
    ap.add_argument("--adaptive-window", default="8")
    ap.add_argument("--adaptive-warmup-groups", default="2")
    ap.add_argument("--adaptive-init-stats", default="")
    args = ap.parse_args()

    base_run = Path(args.base_run).resolve()
    base_run.mkdir(parents=True, exist_ok=True)
    stage1_orig_dir = base_run / "stage1"
    stage1_dir = base_run / args.stage1_subdir
    stage2_dir = base_run / "stage2"
    session_cap = args.session_cap or args.rollout_n

    cfg = {
        "PEAR_ROOT": "/DATA/wxn/code/pear",
        "WORK_DIR": "/DATA/wxn/pear_work",
        "MODEL": "/DATA/wxn/checkpoints/Qwen3.5-9B",
        "LOCAL_DIR": "/DATA/wxn/pear_work/local_tmp",
        "LIBERO_PYTHON": "/DATA/wxn/code/LIBERO/.venv/bin/python",
        "LIBERO_CONFIG_PATH": "/DATA/wxn/code/LIBERO/.libero",
        "WIGGLE2CLICK_ROOT": "/DATA/wxn/code/ICML-2027-RL",
        "SAM2_CHECKPOINT": "/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt",
        "WIGGLE_GROUNDER_URL": "http://127.0.0.1:18022/v1",
        "WIGGLE_GROUNDER_MODEL": "qwen35-9b",
        "WIGGLE_GROUNDER_TEMPERATURE": args.grounder_temperature,
        "WIGGLE_GROUNDER_FORMAT": args.grounder_format,
        "WIGGLE_PURE_AIR_AVOIDANCE": "1" if args.pure_air_avoidance else "0",
        "WIGGLE_SHAPED_SUCCESS_REWARD": "1" if args.shaped_success_reward else "0",
        "WIGGLE_JOINT_GROUNDER": "1" if args.joint_grounder else "0",
        "WIGGLE_GROUNDER_ADV_SCALE": args.grounder_adv_scale,
        "WIGGLE_MAX_GROUNDER_SUBTRAJS": args.max_grounder_subtrajs,
        "WIGGLE_DISABLE_EPIPOLAR_OVERLAY": (
            "0"
            if args.enable_epipolar_overlay
            else ("1" if (args.disable_epipolar_overlay or args.joint_grounder) else "0")
        ),
        "WIGGLE_GROUNDER_EPI_GATING": "1" if args.grounder_epi_gating else "0",
        "WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE": args.grounder_neg_consistent_scale,
        "WIGGLE_GROUNDER_EPI_PENALTY": args.grounder_epi_penalty,
        "WIGGLE_GROUNDER_PARSE_PENALTY": args.grounder_parse_penalty,
        "WIGGLE_GROUNDER_EPI_TAU": args.grounder_epi_tau,
        "WIGGLE_GROUNDER_ADV_MEAN_CAP": args.grounder_adv_mean_cap,
        "ACTOR_LR": args.lr,
        "ACTOR_ENTROPY_COEFF": args.entropy_coeff,
        "ACTOR_USE_KL_LOSS": args.use_kl_loss,
        "ACTOR_KL_LOSS_COEFF": args.kl_loss_coeff,
        "ACTOR_KL_LOSS_TYPE": args.kl_loss_type,
        "WIGGLE_ADAPTIVE_SAMPLING": "1" if args.adaptive_sampling else "0",
        "WIGGLE_ADAPTIVE_ALPHA": args.adaptive_alpha,
        "WIGGLE_ADAPTIVE_BETA": args.adaptive_beta,
        "WIGGLE_ADAPTIVE_FLOOR": args.adaptive_floor,
        "WIGGLE_ADAPTIVE_WINDOW": args.adaptive_window,
        "WIGGLE_ADAPTIVE_WARMUP_GROUPS": args.adaptive_warmup_groups,
        "WIGGLE_ADAPTIVE_INIT_STATS": args.adaptive_init_stats,
        "GROUNDER_PORT": "18022",
        "WIGGLE_SAM2_GPUS": args.sam2_gpus,
        "WIGGLE_SESSION_CAP": session_cap,
        "WIGGLE_SAM2_CUDAGRAPH_ENC": args.cudagraph_enc,
        "ROLLOUT_GPU_MEM_UTIL": args.rollout_gpu_mem_util,
        "HYBRID_ENGINE": "1" if args.hybrid_engine else "0",
        "HYBRID_GPU_MEM_UTIL": args.hybrid_gpu_mem_util,
        "WIGGLE_EXTRA_PYTHONPATH": "/DATA/wxn/code/LIBERO:/DATA/wxn/code/sam2_pylib",
        "VAL_EPISODES": "/DATA/wxn/code/pear/pear/envs/wiggle_libero/configs/libero_goal_val.json",
        "BATCH": args.batch,
        "N": args.rollout_n,
        "STEPS": args.steps,
        "EPOCHS": "100",
        "SAVE_FREQ": args.save_freq,
        "RAY_GPUS": args.ray_gpus,
    }

    ep_stage1 = "/DATA/wxn/code/pear/pear/envs/wiggle_libero/configs/libero_gso_all.json"
    ep_stage2 = "/DATA/wxn/code/pear/pear/envs/wiggle_libero/configs/libero_4suite_all.json"

    if args.joint_grounder or args.skip_grounder_health:
        log(
            f"Phase B.1 Joint Grounder enabled={args.joint_grounder} (format={args.grounder_format}, "
            f"adv_scale={args.grounder_adv_scale}, adv_mean_cap={args.grounder_adv_mean_cap}, "
            f"max_subtrajs={args.max_grounder_subtrajs}, T={args.grounder_temperature}, lr={args.lr}, "
            f"entropy_coeff={args.entropy_coeff}, disable_epi_overlay={cfg['WIGGLE_DISABLE_EPIPOLAR_OVERLAY']}, "
            f"epi_gating={cfg['WIGGLE_GROUNDER_EPI_GATING']}, "
            f"neg_consistent_scale={cfg['WIGGLE_GROUNDER_NEG_CONSISTENT_SCALE']}, "
            f"epi_penalty={cfg['WIGGLE_GROUNDER_EPI_PENALTY']}, tau={cfg['WIGGLE_GROUNDER_EPI_TAU']}): "
            "routing Grounder calls directly to live trained vLLM engines (no external Frozen Grounder needed)."
        )
    else:
        if not check_grounder_health(cfg["WIGGLE_GROUNDER_URL"]):
            log(f"ERROR: Frozen Grounder is NOT healthy at {cfg['WIGGLE_GROUNDER_URL']}")
            return 2
        log(f"Frozen Grounder healthy at {cfg['WIGGLE_GROUNDER_URL']}.")

    restart_ray_head(cfg, base_run)
    stage1_extra: list[str] = []
    if args.resume_from:
        stage1_extra = [
            "trainer.resume_mode=resume_path",
            f"trainer.resume_from_path={args.resume_from}",
        ]
        if args.reset_optimizer:
            stage1_extra.append("actor_rollout_ref.actor.checkpoint.load_contents=[model]")
    stage1_proc = launch_pear_stage(
        f"Stage 1 ({args.stage1_subdir}: spatial+object+goal)",
        stage1_dir,
        ep_stage1,
        cfg,
        extra_hydra_args=stage1_extra,
    )

    status_path = base_run / "curriculum_status.json"
    stage = 1
    active_proc = stage1_proc
    promotion_armed_step: int | None = None
    promotion_step: int | None = None
    promotion_ckpt: str | None = None
    last_row_count = -1

    while True:
        # Merge history from original stage1 (if distinct) + current stage1_dir + stage2
        rows_hist = parse_metrics_rows(stage1_orig_dir, 1) if stage1_dir != stage1_orig_dir else []
        rows1 = parse_metrics_rows(stage1_dir, 1)
        rows2 = parse_metrics_rows(stage2_dir, 2) if stage == 2 else []
        merged_map: dict[int, dict[str, Any]] = {}
        for r in rows_hist:
            merged_map[r["step"]] = r
        for r in rows1:
            merged_map[r["step"]] = r
        for r in rows2:
            merged_map[r["step"]] = r
        all_rows = [merged_map[k] for k in sorted(merged_map)]

        if len(all_rows) != last_row_count:
            write_curve_artifacts(base_run, all_rows, promotion_step, args.threshold)
            last_row_count = len(all_rows)
            if all_rows:
                lr = all_rows[-1]
                rates_str = ", ".join(
                    f"{s.replace('libero_', '')}={lr[f'{s}_rolling']*100:.1f}%({int(lr.get(f'{s}_cum_groups') or 0)}g)"
                    for s in SUITES_ALL
                    if lr.get(f"{s}_rolling") is not None
                )
                log(
                    f"Step {lr['step']} (stage {stage}, hybrid={cfg['HYBRID_ENGINE']}): "
                    f"overall_step={(lr.get('overall_step') or 0)*100:.1f}% "
                    f"({int(lr.get('overall_samples') or 0)} samples) | rolling: {rates_str}"
                )

        latest = all_rows[-1] if all_rows else {}
        latest_stage1 = rows1[-1] if rows1 else {}
        status_doc = {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stage": stage,
            "stage1_subdir": args.stage1_subdir,
            "hybrid_engine": bool(args.hybrid_engine),
            "adaptive_sampling": bool(args.adaptive_sampling),
            "session_cap": int(session_cap),
            "active_pid": active_proc.pid,
            "active_alive": active_proc.poll() is None,
            "current_step": latest.get("step", 0),
            "threshold": args.threshold,
            "min_groups_per_suite": args.min_groups_per_suite,
            "promotion_armed_step": promotion_armed_step,
            "promotion_step": promotion_step,
            "promotion_ckpt": promotion_ckpt,
            "latest_rolling": {s: latest.get(f"{s}_rolling") for s in SUITES_ALL},
            "latest_macro": {s: latest.get(f"{s}_macro") for s in SUITES_ALL},
            "latest_cum_groups": {s: latest.get(f"{s}_cum_groups") for s in SUITES_ALL},
            "latest_overall_step": latest.get("overall_step"),
            "latest_overall_macro": latest.get("overall_macro"),
            "latest_overall_samples": latest.get("overall_samples"),
        }
        status_path.write_text(json.dumps(status_doc, indent=2) + "\n")

        # Check Stage 1 -> Stage 2 promotion rule (use unbiased macro rate under adaptive sampling when present)
        if stage == 1 and latest_stage1:
            if promotion_armed_step is None:
                all_ready = True
                for s in SUITES_STAGE1:
                    r_val = latest_stage1.get(f"{s}_macro") if args.adaptive_sampling else None
                    if r_val is None:
                        r_val = latest_stage1.get(f"{s}_rolling")
                    g_cnt = latest_stage1.get(f"{s}_cum_groups") or 0
                    if r_val is None or r_val < args.threshold or g_cnt < args.min_groups_per_suite:
                        all_ready = False
                        break
                if all_ready:
                    promotion_armed_step = int(latest_stage1["step"])
                    log(
                        f"PROMOTION ARMED at step {promotion_armed_step}! All 3 Stage-1 suites >= {args.threshold*100:.0f}%: "
                        + ", ".join(
                            f"{s}={(latest_stage1.get(f'{s}_macro') if (args.adaptive_sampling and latest_stage1.get(f'{s}_macro') is not None) else latest_stage1[f'{s}_rolling'])*100:.1f}%"
                            for s in SUITES_STAGE1
                        )
                        + ". Waiting for next completed checkpoint..."
                    )

            if promotion_armed_step is not None:
                ckpt_info = find_ready_checkpoint(stage1_dir, promotion_armed_step)
                if ckpt_info is not None:
                    ckpt_step, ckpt_dir = ckpt_info
                    log(f"Found completed checkpoint global_step_{ckpt_step} at {ckpt_dir}. Promoting to Stage 2 (+ libero_10)!")
                    stop_process_group(stage1_proc, "Stage 1 PEAR")
                    time.sleep(5)

                    handoff_step_dir = base_run / "stage2_handoff" / f"global_step_{ckpt_step}"
                    handoff_step_dir.mkdir(parents=True, exist_ok=True)
                    actor_link = handoff_step_dir / "actor"
                    if actor_link.is_symlink() or actor_link.exists():
                        actor_link.unlink()
                    actor_link.symlink_to((ckpt_dir / "actor").resolve())
                    log(f"Created clean Stage-2 handoff checkpoint (actor-only, fresh 4-suite dataloader): {handoff_step_dir}")

                    restart_ray_head(cfg, base_run)
                    promotion_step = ckpt_step
                    promotion_ckpt = str(handoff_step_dir)
                    stage = 2
                    active_proc = launch_pear_stage(
                        "Stage 2 (spatial+object+goal+libero_10)",
                        stage2_dir,
                        ep_stage2,
                        cfg,
                        extra_hydra_args=[
                            "trainer.resume_mode=resume_path",
                            f"trainer.resume_from_path={handoff_step_dir}",
                        ],
                    )
                    write_curve_artifacts(base_run, all_rows, promotion_step, args.threshold)
                    continue

        if active_proc.poll() is not None:
            log(f"Stage {stage} process exited with code {active_proc.returncode}. Manager exiting.")
            write_curve_artifacts(base_run, all_rows, promotion_step, args.threshold)
            return int(active_proc.returncode or 0)

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    sys.exit(main())
