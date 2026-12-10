"""Unit tests for the decoupled Pure-Air LIBERO evaluation pool and 8xB300 full LIBERO runner."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import eval_pure_air_1000ep_pool as ev  # noqa: E402


def test_init_queue_trial_major_full_2000_and_resume_skip(tmp_path: Path) -> None:
    # 1. Full LIBERO protocol: 4 suites x 10 tasks x 50 trials = 2,000 episodes
    jobs_2000 = ev._build_manifest(ev.DEFAULT_SUITES, list(range(10)), list(range(50)), tmp_path)
    assert len(jobs_2000) == 2000
    # Verify trial-major ordering: first 40 jobs are all trial 0 across all 4 suites x 10 tasks
    assert all(j["trial"] == 0 for j in jobs_2000[:40])
    assert jobs_2000[40]["trial"] == 1
    assert jobs_2000[-1]["trial"] == 49

    # 2. Mark trial 0 of libero_spatial t00 as completed (error=None), and t01 as errored (error="timeout")
    d0 = tmp_path / "libero_spatial" / "t00"
    d1 = tmp_path / "libero_spatial" / "t01"
    d0.mkdir(parents=True)
    d1.mkdir(parents=True)
    (d0 / "trial_00.json").write_text(json.dumps({"success": True, "error": None}), encoding="utf-8")
    (d1 / "trial_00.json").write_text(json.dumps({"success": False, "error": "TimeoutError"}), encoding="utf-8")

    # Resume-safe manifest must skip error-free t00/trial_00, but MUST re-queue errored t01/trial_00!
    jobs_resumed = ev._build_manifest(ev.DEFAULT_SUITES, list(range(10)), list(range(25)), tmp_path)
    assert len(jobs_resumed) == 999
    assert not any(j["suite"] == "libero_spatial" and j["task_id"] == 0 and j["trial"] == 0 for j in jobs_resumed)
    assert any(j["suite"] == "libero_spatial" and j["task_id"] == 1 and j["trial"] == 0 for j in jobs_resumed)


def test_aggregate_report_and_summarize_many_cli(tmp_path: Path) -> None:
    def _write_ckpt_eval(eval_dir: Path, label: str, n_trials: int, suite_succ_counts: dict[str, int]) -> None:
        for s in ev.DEFAULT_SUITES:
            rem = suite_succ_counts[s]
            for tid in range(10):
                tdir = eval_dir / s / f"t{tid:02d}"
                tdir.mkdir(parents=True, exist_ok=True)
                for tr in range(n_trials):
                    ok = rem > 0
                    if ok:
                        rem -= 1
                    row = {
                        "suite": s,
                        "task_id": tid,
                        "trial": tr,
                        "instruction": f"do {s} task {tid}",
                        "success": ok,
                        "turns": 8 if ok else 16,
                        "vlm_time_s": 4.0,
                        "total_time_s": 12.0,
                        "error": None,
                    }
                    (tdir / f"trial_{tr:02d}.json").write_text(json.dumps(row), encoding="utf-8")
        rep = ev.aggregate_report(eval_dir, ev.DEFAULT_SUITES, 10, n_trials, label, eval_mode="pure_air")
        assert rep["expected_total"] == 4 * 10 * n_trials
        assert rep["completed"] == 4 * 10 * n_trials

    d_ep1 = tmp_path / "epoch_1.0"
    d_ep2 = tmp_path / "epoch_2.0"
    # Full 50-trial (2,000-ep) check on tiny 2-trial synthetic mock + check title formatting
    _write_ckpt_eval(d_ep1, "sft_epoch_1.0", 2, {"libero_spatial": 14, "libero_object": 12, "libero_goal": 10, "libero_10": 6})
    _write_ckpt_eval(d_ep2, "sft_epoch_2.0", 2, {"libero_spatial": 16, "libero_object": 15, "libero_goal": 14, "libero_10": 10})

    md_ep2 = (d_ep2 / "BENCHMARK_REPORT.md").read_text(encoding="utf-8")
    assert "80-Episode Benchmark Report — Pure-Air (`sft_epoch_2.0`)" in md_ep2
    assert "4 suites x 10 tasks x 2 trials = 80 episodes" in md_ep2

    out_md = tmp_path / "LIBERO_FULL_COMPARISON.md"
    out_json = tmp_path / "LIBERO_FULL_COMPARISON.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "eval_pure_air_1000ep_pool.py"),
            "summarize_many",
            "--eval-dirs",
            str(d_ep1),
            str(d_ep2),
            "--out-md",
            str(out_md),
            "--out-json",
            str(out_json),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    comp_md = out_md.read_text(encoding="utf-8")
    assert "sft_epoch_1.0" in comp_md and "sft_epoch_2.0" in comp_md
    comp_rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(comp_rows) == 2
    assert comp_rows[0]["overall_sr_pct"] == 52.5
    assert comp_rows[1]["overall_sr_pct"] == 68.75
    assert comp_rows[1]["libero_spatial"] == 80.0
    assert comp_rows[1]["libero_10"] == 50.0


def test_eval_libero_full_8xb300_script_syntax_and_dry_run(tmp_path: Path) -> None:
    sh = ROOT / "pear_bridge" / "recipes" / "eval_libero_full_8xb300.sh"
    res_syn = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
    assert res_syn.returncode == 0, res_syn.stderr

    # Verify default full LIBERO protocol (N_TRIALS=50 -> 2,000 eps) & FSDP2 auto-merger wiring
    txt = sh.read_text(encoding="utf-8")
    assert "N_TRIALS=${N_TRIALS:-50}" in txt
    assert 'SUITES=${SUITES:-"libero_spatial libero_object libero_goal libero_10"}' in txt
    assert "EVAL_MODE=${EVAL_MODE:-pure_air}" in txt
    assert "MAX_TOKENS=${MAX_TOKENS:-4096}" in txt
    assert "verl.model_merger merge" in txt
    assert "summarize_many" in txt

    # Exercise end-to-end EVAL_DRY_RUN=1 sweeping SFT epoch_0.5..2.0 + RL global_step_300
    sft_dir = tmp_path / "sft_full_a3_2ep"
    for tag in ("epoch_0.5", "epoch_1.0", "epoch_1.5", "epoch_2.0"):
        (sft_dir / tag).mkdir(parents=True)
    rl_ckpt = tmp_path / "rl_run" / "ckpt" / "global_step_300"
    rl_ckpt.mkdir(parents=True)
    out_root = tmp_path / "eval_out"

    proc = subprocess.run(
        ["bash", str(sh)],
        env={
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "WORK_DIR": str(tmp_path / "work"),
            "SFT_OUT_DIR": str(sft_dir),
            "MODELS": str(rl_ckpt),
            "OUT_ROOT": str(out_root),
            "EVAL_DRY_RUN": "1",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "4 suites (libero_spatial libero_object libero_goal libero_10) x 10 tasks x 50 trials = 2000 eps" in out
    assert "Checkpoints (5):" in out
    idx_05 = out.index("epoch_0.5")
    idx_10 = out.index("epoch_1.0")
    idx_15 = out.index("epoch_1.5")
    idx_20 = out.index("epoch_2.0")
    idx_rl = out.index("global_step_300")
    assert idx_05 < idx_10 < idx_15 < idx_20 < idx_rl
