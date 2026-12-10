"""Unit tests for multi-source full-pool SFT scheduling, fractional checkpointing, and FP32MasterAdamW."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "sft_data"))

from schedule import (  # noqa: E402
    ABLATION_PRESETS,
    ALL_BUCKETS,
    build_epoch_schedule,
    compute_checkpoint_steps,
    compute_microstep_loss_scale,
    format_epoch_tag,
    load_general_buckets,
    load_robot_buckets,
)


def test_per_bucket_loss_normalization_exactness() -> None:
    weights = ABLATION_PRESETS["A3"]["weights"]
    step_counts = {
        "robot_planner": 2,
        "robot_grounder": 2,
        "nat_grounding": 1,
        "cua_grounding": 1,
        "cua_traj": 1,
        "vqa_distill": 1,
    }
    bucket_losses = {
        "robot_planner": 0.20,
        "robot_grounder": 0.40,
        "nat_grounding": 0.50,
        "cua_grounding": 0.60,
        "cua_traj": 0.30,
        "vqa_distill": 0.80,
    }
    accum = 0.0
    for b, cnt in step_counts.items():
        sc = compute_microstep_loss_scale(b, step_counts, weights)
        accum += cnt * sc * bucket_losses[b]
    expected = sum(weights[b] * bucket_losses[b] for b in step_counts) / sum(weights[b] for b in step_counts)
    assert math.isclose(accum, expected, rel_tol=1e-9, abs_tol=1e-9)


def test_use_all_pool_100pct_coverage_real_dataset_sizes() -> None:
    """Verify --use-all-pool trains 100% of all 42,243 samples across all 6 buckets every epoch on 8xB300."""
    real_sizes = {
        "robot_planner": 11025,
        "robot_grounder": 12718,
        "nat_grounding": 6000,
        "cua_grounding": 2500,
        "cua_traj": 1500,
        "vqa_distill": 8500,
    }
    pools = {b: [{"bucket": b, "id": f"{b}_{i}"} for i in range(n)] for b, n in real_sizes.items()}
    ratios = ABLATION_PRESETS["A3"]["ratios"]
    world_size, grad_accum = 8, 8

    s0, c0 = build_epoch_schedule(
        pools, ratios, world_size=world_size, grad_accum=grad_accum, epoch=0, seed=42, use_all_pool=True
    )
    s1, c1 = build_epoch_schedule(
        pools, ratios, world_size=world_size, grad_accum=grad_accum, epoch=1, seed=42, use_all_pool=True
    )

    assert len(s0) == len(c0) * grad_accum * world_size
    assert len(c0) == len(c1) == 661

    # 1. Every world_size=8 micro-batch is strictly homogeneous in bucket (zero DDP straggler wait)
    for i in range(0, len(s0), world_size):
        bs = {s0[i + r]["bucket"] for r in range(world_size)}
        assert len(bs) == 1

    # 2. Literally 100% of EVERY bucket's unique samples appear in BOTH epoch 0 and epoch 1
    for b, expected_n in real_sizes.items():
        seen0 = {x["id"] for x in s0 if x["bucket"] == b}
        seen1 = {x["id"] for x in s1 if x["bucket"] == b}
        assert len(seen0) == expected_n, f"ep0 {b}: expected {expected_n}, got {len(seen0)}"
        assert len(seen1) == expected_n, f"ep1 {b}: expected {expected_n}, got {len(seen1)}"

    # 3. Last optimizer step still mixes multiple buckets (zero epoch-tail single-bucket drift)
    assert len(c0[-1]) >= 4
    assert "robot_planner" in c0[-1]

    # 4. Exact 0.5-epoch checkpoint boundaries across 2 epochs
    ckpt_map = compute_checkpoint_steps([len(c0), len(c1)], save_every_epochs=0.5)
    assert ckpt_map == {
        330: (0.5, "epoch_0.5"),
        661: (1.0, "epoch_1.0"),
        991: (1.5, "epoch_1.5"),
        1322: (2.0, "epoch_2.0"),
    }


def test_ratio_mode_backwards_compat_and_vqa_rotation() -> None:
    def _mk(b: str, n: int) -> list[dict]:
        return [{"bucket": b, "id": f"{b}_{i}"} for i in range(n)]

    pools = {
        "robot_planner": _mk("robot_planner", 840),
        "robot_grounder": _mk("robot_grounder", 1080),
        "nat_grounding": _mk("nat_grounding", 600),
        "cua_grounding": _mk("cua_grounding", 250),
        "cua_traj": _mk("cua_traj", 150),
        "vqa_distill": _mk("vqa_distill", 850),
    }
    ratios = ABLATION_PRESETS["A3"]["ratios"]
    s0, c0 = build_epoch_schedule(pools, ratios, world_size=2, grad_accum=16, epoch=0, seed=42, use_all_pool=False)
    s1, _ = build_epoch_schedule(pools, ratios, world_size=2, grad_accum=16, epoch=1, seed=42, use_all_pool=False)

    assert len(s0) == len(c0) * 16 * 2
    vqa_ep0 = {x["id"] for x in s0 if x["bucket"] == "vqa_distill"}
    vqa_ep1 = {x["id"] for x in s1 if x["bucket"] == "vqa_distill"}
    # Under ratio mode (0.54 * 840 = 454 < 850), ep0 + ep1 rotate to cover nearly all 850 rows
    assert len(vqa_ep0) < 500
    assert len(vqa_ep0 | vqa_ep1) >= 800


def test_compute_checkpoint_steps_variants() -> None:
    assert format_epoch_tag(0.5) == "epoch_0.5"
    assert format_epoch_tag(1.0) == "epoch_1.0"
    assert format_epoch_tag(2.0) == "epoch_2.0"
    assert format_epoch_tag(0.25) == "epoch_0.25"

    assert compute_checkpoint_steps([100, 100], 0.5) == {
        50: (0.5, "epoch_0.5"),
        100: (1.0, "epoch_1.0"),
        150: (1.5, "epoch_1.5"),
        200: (2.0, "epoch_2.0"),
    }
    assert compute_checkpoint_steps([100, 100], 1.0) == {
        100: (1.0, "epoch_1.0"),
        200: (2.0, "epoch_2.0"),
    }
    assert compute_checkpoint_steps([100, 100], 0.0) == {
        200: (2.0, "epoch_2.0"),
    }


def test_fp32_master_adamw_prevents_bf16_underflow_and_skips_nan() -> None:
    torch = pytest.importorskip("torch")
    from train_multisource_sft import FP32MasterAdamW  # noqa: E402

    # Demonstrate that at lr=1e-5 with weight=1.0, naive bf16 AdamW underflows completely while
    # FP32MasterAdamW accumulates small updates accurately and syncs them back to bf16!
    w_naive = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    opt_naive = torch.optim.AdamW([w_naive], lr=1e-5, weight_decay=0.0, betas=(0.9, 0.95))

    w_master = torch.nn.Parameter(torch.ones((16, 16), dtype=torch.bfloat16))
    opt_master = FP32MasterAdamW([("layer.weight", w_master)], lr=1e-5, weight_decay=0.0, betas=(0.9, 0.95))

    # 500 steps of lr=1e-5 -> expected total shift ~ -5e-3 (clearly visible in bf16: 1.0 -> ~0.996)
    for _ in range(500):
        w_naive.grad = torch.ones_like(w_naive)
        opt_naive.step()
        opt_naive.zero_grad(set_to_none=True)

        w_master.grad = torch.ones_like(w_master)
        gn, did_step = opt_master.step_with_clip(max_grad_norm=100.0, world_size=1)
        assert did_step is True
        assert math.isfinite(gn)

    naive_delta = float((1.0 - w_naive.detach().float()).mean().item())
    master_delta = float((1.0 - w_master.detach().float()).mean().item())
    assert naive_delta == 0.0, f"Expected naive bf16 underflow to 0, got {naive_delta}"
    assert master_delta > 3e-3, f"Expected FP32MasterAdamW to advance bf16 weights, got delta={master_delta}"

    # Verify non-finite gradient is cleanly skipped without corrupting bf16 weights
    snap = w_master.detach().clone()
    w_master.grad = torch.full_like(w_master, float("nan"))
    gn_nan, did_step_nan = opt_master.step_with_clip(max_grad_norm=1.0, world_size=1)
    assert did_step_nan is False
    assert not math.isfinite(gn_nan)
    assert torch.equal(w_master.detach(), snap)


def test_loader_and_train_script_dry_run(tmp_path: Path) -> None:
    """Create a tiny valid 6-bucket dataset and verify train_multisource_sft.py --dry-run end-to-end."""
    robot_dir = tmp_path / "wiggle_pure_air_sft_merged_1400"
    gen_dir = tmp_path / "wiggle_general_cotrain_v1"
    out_dir = tmp_path / "sft_out"
    robot_dir.mkdir(parents=True)
    gen_dir.mkdir(parents=True)

    with open(robot_dir / "planner_sft.jsonl", "w", encoding="utf-8") as f:
        for i in range(16):
            row = {
                "suite": "libero_goal",
                "task_id": i % 4,
                "success": True,
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": '{"action": "done"}'},
                ],
            }
            f.write(json.dumps(row) + "\n")

    with open(robot_dir / "grounder_sft.jsonl", "w", encoding="utf-8") as f:
        for i in range(20):
            row = {
                "suite": "libero_goal",
                "task_id": i % 4,
                "epipolar_consistent": True,
                "messages": [
                    {"role": "user", "content": "locate bowl"},
                    {"role": "assistant", "content": '{"bbox_2d": [100, 100, 200, 200]}'},
                ],
            }
            f.write(json.dumps(row) + "\n")

    gen_counts = {
        "nat_grounding": ("bucket_nat_grounding.jsonl", 12),
        "cua_grounding": ("bucket_cua_grounding.jsonl", 8),
        "cua_traj": ("bucket_cua_traj.jsonl", 8),
        "vqa_distill": ("bucket_vqa_distill.jsonl", 24),
    }
    for b, (fname, n) in gen_counts.items():
        with open(gen_dir / fname, "w", encoding="utf-8") as f:
            for i in range(n):
                row = {
                    "enable_thinking": False,
                    "messages": [
                        {"role": "user", "content": f"q {b} {i}"},
                        {"role": "assistant", "content": f"a {b} {i}"},
                    ],
                }
                f.write(json.dumps(row) + "\n")

    rp, rg = load_robot_buckets(robot_dir)
    gb = load_general_buckets(gen_dir)
    assert len(rp) == 16 and len(rg) == 20
    assert {k: len(v) for k, v in gb.items()} == {k: n for k, (_, n) in gen_counts.items()}

    # Verify CLI --dry-run works end-to-end (even on login/CPU nodes without PyTorch!)
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "train_multisource_sft.py"),
            "--train-mode",
            "full",
            "--ablation",
            "A3",
            "--use-all-pool",
            "--robot-dataset-dir",
            str(robot_dir),
            "--general-dataset-dir",
            str(gen_dir),
            "--out-dir",
            str(out_dir),
            "--epochs",
            "2",
            "--save-every-epochs",
            "0.5",
            "--grad-accum",
            "2",
            "--dry-run",
            "--dry-run-world-size",
            "4",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    out = proc.stdout
    assert "mode=full ablation=A3 use_all_pool=True" in out
    assert "sum=88" in out
    for tag in ("epoch_0.5", "epoch_1.0", "epoch_1.5", "epoch_2.0"):
        assert tag in out, f"Missing {tag} in dry-run output:\n{out}"

    # Also exercise the unified 8xB300 shell script in SFT_DRY_RUN=1 mode end-to-end!
    fake_pear = tmp_path / "pear"
    fake_work = tmp_path / "work"
    fake_base = tmp_path / "Qwen3.5-9B"
    fake_run = tmp_path / "run_root"
    fake_pear.mkdir()
    fake_work.mkdir()
    fake_base.mkdir()
    sft_env_dir = Path(sys.executable).parent.parent
    sh_proc = subprocess.run(
        ["bash", str(ROOT / "pear_bridge" / "recipes" / "run_sft_then_rl_8xb300.sh")],
        env={
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "PEAR_ROOT": str(fake_pear),
            "WORK_DIR": str(fake_work),
            "SFT_ENV": str(sft_env_dir),
            "BASE_MODEL": str(fake_base),
            "DATA_ROOT": str(tmp_path),
            "RUN_ROOT": str(fake_run),
            "AUTO_DOWNLOAD_DATA": "0",
            "INSTALL_BRIDGE": "0",
            "SFT_DRY_RUN": "1",
            "SFT_GRAD_ACCUM": "2",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Stage 0A OK: All 6 SFT bucket JSONLs verified." in sh_proc.stdout
    assert "mode=full ablation=A3 use_all_pool=True" in sh_proc.stdout
    for tag in ("epoch_0.5", "epoch_1.0", "epoch_1.5", "epoch_2.0"):
        assert tag in sh_proc.stdout, f"Missing {tag} in shell dry-run output:\n{sh_proc.stdout}"
