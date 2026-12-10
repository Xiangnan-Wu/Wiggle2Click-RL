#!/usr/bin/env python3
"""Multi-GPU DDP Multi-Source SFT (Full-Parameter or LoRA) for Qwen3.5-VL.

Jointly trains up to 6 orthogonal buckets (`robot_planner`, `robot_grounder`,
`nat_grounding`, `cua_grounding`, `cua_traj`, `vqa_distill`) with:
  1. Full-pool mode (`--use-all-pool`, 100% of every active bucket every epoch) OR
     Planner-anchored dynamic sampling (default when `--use-all-pool` is unset).
  2. Exact per-bucket normalized weighted loss (Fast-RUA Eq. 2), preventing long
     VQA / CUA responses from drowning out short 2D Grounder (~15 tok) gradients.
  3. Proportional optimizer-step bucket scheduling (keeps all DDP ranks on the exact
     same bucket per micro-step for zero straggler stalls).
  4. Native bf16 model forward/backward + FP32MasterAdamW (fp32 master weights & Adam
     moments) for Full-Parameter SFT (`--train-mode full`): eliminates bf16 underflow
     at lr=1e-5 while keeping native bf16 forward/backward (100% compatible with Qwen3.5
     GatedDeltaNet kernels and comfortably fitting ~150-170 GB / 288 GB on 8xB300).
  5. Fractional-epoch standalone HF checkpointing (`--save-every-epochs 0.5` ->
     `epoch_0.5`, `epoch_1.0`, `epoch_1.5`, `epoch_2.0`), ready to hand directly into
     vLLM / PEAR RL without any post-hoc merge step.

Example (8xB300 Full-Pool Full-Param SFT, 2 epochs, save every 0.5 epoch):
  torchrun --nproc_per_node=8 scripts/train_multisource_sft.py \
    --train-mode full --ablation A3 --use-all-pool \
    --robot-dataset-dir /data/wiggle_pure_air_sft_merged_1400 \
    --general-dataset-dir /data/wiggle_general_cotrain_v1 \
    --base-model /data/checkpoints/Qwen3.5-9B \
    --out-dir /data/runs/sft_full_8xb300 \
    --epochs 2 --save-every-epochs 0.5 --lr 1e-5 --grad-accum 8 --no-grad-ckpt
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # Allow `--dry-run` schedule inspection on login/CPU nodes without PyTorch
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    DDP = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment,misc]

sys.path.insert(0, str(Path(__file__).resolve().parent / "sft_data"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from schedule import (  # noqa: E402
    ABLATION_PRESETS,
    ALL_BUCKETS,
    build_epoch_schedule,
    compute_checkpoint_steps,
    compute_microstep_loss_scale,
    load_general_buckets,
    load_robot_buckets,
)

TARGET_MODULE_REGEX = (
    r".*language_model\.layers\.\d+\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|"
    r"in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)$"
)


class FP32MasterAdamW:
    """Native bf16 model forward/backward with fp32 master parameters & fp32 AdamW moments.

    Prevents bfloat16 mantissa underflow on small full-parameter SFT updates (lr ~ 1e-5)
    while keeping the model weights in bfloat16 during forward/backward (so custom Qwen3.5
    GatedDeltaNet / Vision kernels never hit fp32 dtype mismatches) and keeping peak GPU
    memory around ~150-170 GB on 8xB300 (288 GB HBM3e).
    """

    def __init__(
        self,
        named_trainable_params: list[tuple[str, torch.nn.Parameter]],
        *,
        lr: float,
        weight_decay: float = 0.01,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        self._pairs: list[tuple[torch.nn.Parameter, torch.nn.Parameter]] = []
        decay_masters: list[torch.nn.Parameter] = []
        no_decay_masters: list[torch.nn.Parameter] = []

        for name, bf16_p in named_trainable_params:
            master_p = torch.nn.Parameter(bf16_p.detach().to(dtype=torch.float32).clone())
            self._pairs.append((bf16_p, master_p))
            lname = name.lower()
            is_no_decay = (
                bf16_p.ndim < 2
                or lname.endswith(".bias")
                or "norm" in lname
                or "a_log" in lname
                or "dt_bias" in lname
            )
            if is_no_decay:
                no_decay_masters.append(master_p)
            else:
                decay_masters.append(master_p)

        param_groups: list[dict[str, Any]] = []
        if decay_masters:
            param_groups.append({"params": decay_masters, "weight_decay": float(weight_decay)})
        if no_decay_masters:
            param_groups.append({"params": no_decay_masters, "weight_decay": 0.0})

        all_cuda = bool(self._pairs) and all(m.is_cuda for _, m in self._pairs)
        opt_kwargs: dict[str, Any] = {"lr": float(lr), "betas": betas, "eps": float(eps)}
        if all_cuda:
            try:
                self.inner_opt = torch.optim.AdamW(param_groups, fused=True, **opt_kwargs)
            except (TypeError, RuntimeError):
                self.inner_opt = torch.optim.AdamW(param_groups, **opt_kwargs)
        else:
            self.inner_opt = torch.optim.AdamW(param_groups, **opt_kwargs)

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self.inner_opt.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for bf16_p, master_p in self._pairs:
            if set_to_none:
                bf16_p.grad = None
                master_p.grad = None
            else:
                if bf16_p.grad is not None:
                    bf16_p.grad.zero_()
                if master_p.grad is not None:
                    master_p.grad.zero_()

    def step_with_clip(
        self,
        max_grad_norm: float = 1.0,
        *,
        world_size: int = 1,
    ) -> tuple[float, bool]:
        """Clip grads in fp32, step AdamW on fp32 masters, and sync weights back to bf16.

        Returns `(grad_norm, did_step)`. If any gradient norm is non-finite across any rank,
        skips the optimizer step cleanly without corrupting weights.
        """
        sq_norm_sum: torch.Tensor | None = None
        for bf16_p, _ in self._pairs:
            g = bf16_p.grad
            if g is None:
                continue
            gn = g.detach().norm(2, dtype=torch.float32)
            sq = gn * gn
            sq_norm_sum = sq if sq_norm_sum is None else (sq_norm_sum + sq)

        if sq_norm_sum is None:
            return 0.0, False

        total_norm_t = torch.sqrt(sq_norm_sum)
        is_finite_t = torch.tensor(
            1.0 if bool(torch.isfinite(total_norm_t).item()) else 0.0,
            device=total_norm_t.device,
            dtype=torch.float32,
        )
        if world_size > 1 and dist.is_initialized():
            # Strict MIN consensus across ranks: if ANY rank saw NaN/Inf, EVERY rank skips the step
            dist.all_reduce(is_finite_t, op=dist.ReduceOp.MIN)
        if float(is_finite_t.item()) < 0.5:
            self.zero_grad(set_to_none=True)
            return float("nan"), False

        if world_size > 1 and dist.is_initialized():
            dist.all_reduce(total_norm_t, op=dist.ReduceOp.MAX)

        total_norm = float(total_norm_t.item())

        clip_coef = 1.0
        if max_grad_norm > 0.0 and total_norm > max_grad_norm:
            clip_coef = float(max_grad_norm) / (total_norm + 1e-6)

        with torch.no_grad():
            for bf16_p, master_p in self._pairs:
                g = bf16_p.grad
                if g is None:
                    master_p.grad = None
                    continue
                mg = g.detach().to(dtype=torch.float32)
                if clip_coef < 1.0:
                    mg.mul_(clip_coef)
                master_p.grad = mg
                # Immediately release bf16 grad buffer to minimize peak VRAM during AdamW step
                bf16_p.grad = None

        self.inner_opt.step()
        self.inner_opt.zero_grad(set_to_none=True)

        with torch.no_grad():
            for bf16_p, master_p in self._pairs:
                bf16_p.copy_(master_p)

        return total_norm, True


def _init_dist() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend="nccl",
            init_method="env://",
            timeout=datetime.timedelta(minutes=30),
        )
        return rank, local_rank, world_size
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    return 0, 0, 1


def _materialize_messages(msgs: list[dict[str, Any]], root: Path) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    out_msgs: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    for m in msgs:
        content = m["content"]
        if isinstance(content, str):
            out_msgs.append({"role": m["role"], "content": content})
        else:
            new_blocks: list[dict[str, Any]] = []
            for blk in content:
                if blk.get("type") == "image":
                    img_path = root / str(blk["image"])
                    with Image.open(img_path) as im_raw:
                        im = im_raw.convert("RGB")
                    images.append(im)
                    new_blocks.append({"type": "image"})
                else:
                    new_blocks.append({"type": "text", "text": str(blk.get("text", ""))})
            out_msgs.append({"role": m["role"], "content": new_blocks})
    return out_msgs, images


class RankShardedMultiSourceDataset(Dataset):
    """Per-rank slice of the rank-aligned `flat_samples` schedule (`samples[rank::world_size]`)."""

    def __init__(
        self,
        flat_samples: list[dict[str, Any]],
        rank: int,
        world_size: int,
        processor: Any,
        max_length: int = 4096,
    ):
        self.samples = flat_samples[rank::world_size]
        self.processor = processor
        self.max_length = max_length
        self.tok = processor.tokenizer

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        ethink = bool(s["enable_thinking"])
        root = Path(s["root"])
        prompt_msgs, images = _materialize_messages(s["prompt_messages"], root)
        full_msgs = prompt_msgs + [{"role": "assistant", "content": s["assistant_content"]}]

        prompt_text = self.processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=ethink
        )
        full_text = self.processor.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=ethink
        )

        full_inputs = self.processor(
            text=[full_text],
            images=images if images else None,
            return_tensors="pt",
            padding=False,
        )
        input_ids = full_inputs["input_ids"][0]
        attention_mask = full_inputs["attention_mask"][0]

        if full_text.startswith(prompt_text):
            ans_str = full_text[len(prompt_text) :]
            ans_ids = self.tok(ans_str, add_special_tokens=False)["input_ids"]
            n_ans = len(ans_ids)
            prompt_len = max(0, int(input_ids.shape[0]) - n_ans)
            if n_ans > 0 and input_ids[prompt_len:].tolist() != ans_ids:
                p_tail_ids = self.tok(prompt_text[-32:], add_special_tokens=False)["input_ids"]
                seq_list = input_ids.tolist()
                found = -1
                if p_tail_ids:
                    for pos in range(len(seq_list) - len(p_tail_ids), -1, -1):
                        if seq_list[pos : pos + len(p_tail_ids)] == p_tail_ids:
                            found = pos + len(p_tail_ids)
                            break
                if found >= 0:
                    prompt_len = found
        else:
            p_inputs = self.processor(
                text=[prompt_text],
                images=images if images else None,
                return_tensors="pt",
                padding=False,
            )
            prompt_len = int(p_inputs["input_ids"].shape[1])

        labels = input_ids.clone()
        labels[:prompt_len] = -100

        if input_ids.shape[0] > self.max_length:
            input_ids = input_ids[: self.max_length]
            attention_mask = attention_mask[: self.max_length]
            labels = labels[: self.max_length]

        out: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "bucket": s["bucket"],
        }
        if "mm_token_type_ids" in full_inputs and full_inputs["mm_token_type_ids"] is not None:
            out["mm_token_type_ids"] = full_inputs["mm_token_type_ids"][0][: self.max_length]
        if "pixel_values" in full_inputs and full_inputs["pixel_values"] is not None:
            out["pixel_values"] = full_inputs["pixel_values"]
        if "image_grid_thw" in full_inputs and full_inputs["image_grid_thw"] is not None:
            out["image_grid_thw"] = full_inputs["image_grid_thw"]
        return out


def _collate_single(batch: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(batch) == 1
    item = batch[0]
    out: dict[str, Any] = {
        "input_ids": item["input_ids"].unsqueeze(0),
        "attention_mask": item["attention_mask"].unsqueeze(0),
        "labels": item["labels"].unsqueeze(0),
        "bucket": item["bucket"],
    }
    for k in ("mm_token_type_ids",):
        if k in item:
            out[k] = item[k].unsqueeze(0)
    for k in ("pixel_values", "image_grid_thw"):
        if k in item:
            out[k] = item[k]
    return out


def _parse_kv_floats(spec: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if not spec.strip():
        return out
    for part in spec.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip()] = float(v.strip())
    return out


def _copy_base_hf_aux_files(base_model_dir: Path, dst_dir: Path) -> None:
    for fname in ("chat_template.jinja", "generation_config.json"):
        src_f = base_model_dir / fname
        if src_f.exists() and not (dst_dir / fname).exists():
            shutil.copy2(src_f, dst_dir / fname)


def _save_checkpoint(
    *,
    raw_model: Any,
    processor: Any,
    base_model_dir: Path,
    out_dir: Path,
    ckpt_tag: str,
    train_mode: str,
    meta: dict[str, Any],
    is_final: bool,
) -> Path:
    ckpt_dir = out_dir / ckpt_tag
    tmp_dir = out_dir / f".tmp_{ckpt_tag}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    prev_use_cache = getattr(raw_model.config, "use_cache", None)
    if train_mode == "full" and hasattr(raw_model, "config"):
        raw_model.config.use_cache = True
    try:
        raw_model.save_pretrained(str(tmp_dir), safe_serialization=True)
        processor.save_pretrained(str(tmp_dir))
        if train_mode == "full":
            _copy_base_hf_aux_files(base_model_dir, tmp_dir)
        (tmp_dir / "SFT_CKPT_META.json").write_text(
            json.dumps(meta, indent=2),
            encoding="utf-8",
        )
        if is_final:
            (tmp_dir / "SFT_DONE.txt").write_text(
                f"step={meta['step']} epoch={meta['epoch_float']} tag={ckpt_tag}\n",
                encoding="utf-8",
            )
    finally:
        if train_mode == "full" and hasattr(raw_model, "config") and prev_use_cache is not None:
            raw_model.config.use_cache = prev_use_cache

    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    tmp_dir.rename(ckpt_dir)

    latest_link = out_dir / "latest"
    if latest_link.is_symlink() or latest_link.exists():
        latest_link.unlink()
    latest_link.symlink_to(ckpt_dir.name)
    if is_final:
        (out_dir / "SFT_DONE.txt").write_text(f"{ckpt_dir}\n", encoding="utf-8")

    print(
        f"[MultiSource-SFT] Saved {train_mode} checkpoint -> {ckpt_dir} "
        f"(step={meta['step']}/{meta['total_steps']}, {time.time() - t0:.1f}s)",
        flush=True,
    )
    return ckpt_dir


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-mode", choices=("full", "lora"), default="full")
    ap.add_argument("--ablation", choices=("A0", "A1", "A2", "A3"), default="A3")
    ap.add_argument("--use-all-pool", action="store_true", help="Use 100% of every active bucket pool each epoch")
    ap.add_argument("--robot-dataset-dir", required=True)
    ap.add_argument("--general-dataset-dir", default="/DATA/wxn/pear_work/datasets/wiggle_general_cotrain_v1")
    ap.add_argument("--base-model", default="/DATA/wxn/checkpoints/Qwen3.5-9B")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--merged-out-dir", default="", help="LoRA-only: optional final merged standalone HF output dir")
    ap.add_argument("--ratios-override", default="", help="Optional comma-separated k=v overrides for bucket ratios")
    ap.add_argument("--weights-override", default="", help="Optional comma-separated k=v overrides for bucket loss weights")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument(
        "--save-every-epochs",
        type=float,
        default=0.5,
        help="Save checkpoint every N epochs (supports fractional values like 0.5 -> epoch_0.5, epoch_1.0, epoch_1.5, epoch_2.0). Set 0 to save only final epoch.",
    )
    ap.add_argument("--lr", type=float, default=None, help="Learning rate (defaults: 1e-5 for full, 1.2e-4 for lora)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--attn-impl", choices=("sdpa", "flash_attention_2"), default="sdpa")
    ap.add_argument("--no-fp32-master-weights", action="store_true", help="Full-mode only: disable fp32 master shadow weights")
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--balance-target", type=int, default=0)
    ap.add_argument("--max-rep", type=int, default=5)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-freeze-vision", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true", help="Print schedule & checkpoint step plan without loading model/GPU")
    ap.add_argument("--dry-run-world-size", type=int, default=8, help="Simulated world_size when --dry-run is used without torchrun")
    args = ap.parse_args()

    if args.lr is None:
        args.lr = 1e-5 if args.train_mode == "full" else 1.2e-4

    if args.dry_run:
        rank, local_rank, world_size = 0, 0, int(os.environ.get("WORLD_SIZE", str(args.dry_run_world_size)))
    else:
        if torch is None:
            raise RuntimeError("PyTorch is required for SFT training (not found in current Python environment).")
        rank, local_rank, world_size = _init_dist()
    is_main = rank == 0

    random.seed(args.seed + rank)
    if torch is not None:
        torch.manual_seed(args.seed + rank)
        if torch.cuda.is_available() and not args.dry_run:
            torch.cuda.manual_seed_all(args.seed + rank)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out_dir)
    if is_main and not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    preset = ABLATION_PRESETS[args.ablation]
    ratios = dict(preset["ratios"])
    ratios.update(_parse_kv_floats(args.ratios_override))
    weights = dict(preset["weights"])
    weights.update(_parse_kv_floats(args.weights_override))

    # Load all pools
    robot_p, robot_g = load_robot_buckets(
        Path(args.robot_dataset_dir),
        balance_target=args.balance_target,
        max_rep=args.max_rep,
    )
    pools: dict[str, list[dict[str, Any]]] = {
        "robot_planner": robot_p,
        "robot_grounder": robot_g,
    }
    if args.ablation != "A0" and args.general_dataset_dir and Path(args.general_dataset_dir).exists():
        pools.update(load_general_buckets(Path(args.general_dataset_dir)))

    # Pre-build per-epoch schedules so exact total_opt_steps & fractional save steps are known upfront
    epoch_schedules = [
        build_epoch_schedule(
            pools,
            ratios,
            world_size=world_size,
            grad_accum=args.grad_accum,
            epoch=ep,
            seed=args.seed,
            use_all_pool=bool(args.use_all_pool),
        )
        for ep in range(args.epochs)
    ]
    epoch_step_counts = [len(sc[1]) for sc in epoch_schedules]
    total_opt_steps = sum(epoch_step_counts)
    warmup_steps = max(1, int(round(total_opt_steps * args.warmup_ratio)))
    ckpt_step_map = compute_checkpoint_steps(epoch_step_counts, args.save_every_epochs)

    if is_main:
        ep0_counts = Counter(s["bucket"] for s in epoch_schedules[0][0])
        ckpt_plan_str = ", ".join(f"step {st} -> {tag}" for st, (_, tag) in ckpt_step_map.items())
        print(
            f"[MultiSource-SFT] mode={args.train_mode} ablation={args.ablation} use_all_pool={args.use_all_pool} | "
            f"world_size={world_size} grad_accum={args.grad_accum} (eff_bs={world_size * args.grad_accum}) | "
            f"epochs={args.epochs} total_opt_steps={total_opt_steps} warmup={warmup_steps} lr={args.lr:.2e}",
            flush=True,
        )
        print(f"  Pool sizes      : { {k: len(v) for k, v in pools.items()} } (sum={sum(len(v) for v in pools.values())})", flush=True)
        print(f"  Epoch-1 counts  : {dict(ep0_counts)} (total={sum(ep0_counts.values())})", flush=True)
        print(f"  Loss weights    : {weights}", flush=True)
        print(f"  Checkpoints     : {ckpt_plan_str}", flush=True)
        if not args.dry_run:
            (out_dir / "train_config.json").write_text(
                json.dumps(
                    {
                        "train_mode": args.train_mode,
                        "ablation": args.ablation,
                        "use_all_pool": bool(args.use_all_pool),
                        "ratios": ratios,
                        "weights": weights,
                        "pool_sizes": {k: len(v) for k, v in pools.items()},
                        "epoch1_counts": dict(ep0_counts),
                        "epoch_step_counts": epoch_step_counts,
                        "total_opt_steps": total_opt_steps,
                        "checkpoint_plan": {str(st): {"epoch": ef, "tag": tag} for st, (ef, tag) in ckpt_step_map.items()},
                        "args": vars(args),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    if args.dry_run:
        return 0

    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, get_cosine_schedule_with_warmup

    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)

    # Sanity-check label masking on first example of every active bucket
    if is_main:
        ep0_ds = RankShardedMultiSourceDataset(epoch_schedules[0][0], 0, world_size, processor, args.max_length)
        seen_b: set[str] = set()
        for i, s in enumerate(ep0_ds.samples):
            b = s["bucket"]
            if b in seen_b:
                continue
            seen_b.add(b)
            ex = ep0_ds[i]
            n_tot = int(ex["labels"].numel())
            n_sup = int((ex["labels"] != -100).sum().item())
            sup_ids = ex["labels"][ex["labels"] != -100].tolist()
            head = processor.tokenizer.decode(sup_ids[:36], skip_special_tokens=False)
            print(f"  [Sanity:{b:15s}] total_tok={n_tot:4d} sup_tok={n_sup:4d} head={head!r}", flush=True)

    t_load = time.time()
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base_model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if not args.no_freeze_vision and hasattr(model, "model") and hasattr(model.model, "visual"):
        for p in model.model.visual.parameters():
            p.requires_grad = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    if args.train_mode == "lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=TARGET_MODULE_REGEX,
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device=f"cuda:{local_rank}")

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        mode_desc = f"Full-Param (fp32_master={not args.no_fp32_master_weights})" if args.train_mode == "full" else f"LoRA (r={args.lora_r})"
        print(
            f"[MultiSource-SFT] Loaded Qwen3.5 [{mode_desc}] in {time.time()-t_load:.1f}s | "
            f"trainable={trainable/1e6:.2f}M / {total/1e6:.1f}M ({100.0*trainable/total:.2f}%)",
            flush=True,
        )

    ddp_model = (
        DDP(model, device_ids=[local_rank], find_unused_parameters=False, gradient_as_bucket_view=True)
        if world_size > 1
        else model
    )

    use_fp32_master = (args.train_mode == "full") and (not args.no_fp32_master_weights)
    if use_fp32_master:
        named_trainable = [(n, p) for n, p in ddp_model.named_parameters() if p.requires_grad]
        master_opt: FP32MasterAdamW | None = FP32MasterAdamW(
            named_trainable,
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        sched = get_cosine_schedule_with_warmup(
            master_opt.inner_opt,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_opt_steps,
        )
        plain_opt: torch.optim.Optimizer | None = None
    else:
        master_opt = None
        plain_opt = torch.optim.AdamW(
            [p for p in ddp_model.parameters() if p.requires_grad],
            lr=args.lr,
            weight_decay=args.weight_decay,
            betas=(0.9, 0.95),
        )
        sched = get_cosine_schedule_with_warmup(
            plain_opt,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_opt_steps,
        )

    ddp_model.train()
    global_opt_step = 0
    t_train0 = time.time()
    step_log_path = out_dir / "train_steps.jsonl"
    if is_main:
        step_log_path.write_text("", encoding="utf-8")
    win_loss_sum: Counter[str] = Counter()
    win_loss_cnt: Counter[str] = Counter()
    win_weighted_sum = 0.0
    win_weighted_cnt = 0
    skipped_steps = 0

    for epoch in range(args.epochs):
        flat_samples, opt_step_bucket_counts = epoch_schedules[epoch]
        ds = RankShardedMultiSourceDataset(flat_samples, rank, world_size, processor, max_length=args.max_length)
        loader = DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
            collate_fn=_collate_single,
            drop_last=False,
        )
        if master_opt is not None:
            master_opt.zero_grad(set_to_none=True)
        else:
            assert plain_opt is not None
            plain_opt.zero_grad(set_to_none=True)

        step_b_sum: Counter[str] = Counter()
        step_b_cnt: Counter[str] = Counter()
        step_weighted = 0.0

        for step, batch in enumerate(loader):
            bucket = batch.pop("bucket")
            opt_idx = step // args.grad_accum
            step_counts = opt_step_bucket_counts[min(opt_idx, len(opt_step_bucket_counts) - 1)]
            scale = compute_microstep_loss_scale(bucket, step_counts, weights)

            dev = f"cuda:{local_rank}"
            inputs = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

            is_sync_step = ((step + 1) % args.grad_accum == 0) or (step + 1 == len(loader))
            ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = ddp_model(**inputs)
                    raw_loss = out.loss
                    loss = raw_loss * scale
                loss.backward()

            lv = float(raw_loss.detach().item())
            step_b_sum[bucket] += lv
            step_b_cnt[bucket] += 1
            step_weighted += lv * scale
            win_loss_sum[bucket] += lv
            win_loss_cnt[bucket] += 1

            if is_sync_step:
                if master_opt is not None:
                    grad_norm, did_step = master_opt.step_with_clip(
                        args.max_grad_norm,
                        world_size=world_size,
                    )
                    if not did_step:
                        skipped_steps += 1
                        if is_main:
                            print(
                                f"[MultiSource-SFT][WARN] Non-finite grad_norm={grad_norm} at opt_step={global_opt_step + 1}; skipped step.",
                                flush=True,
                            )
                else:
                    assert plain_opt is not None
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), args.max_grad_norm))
                    plain_opt.step()
                    plain_opt.zero_grad(set_to_none=True)

                sched.step()
                global_opt_step += 1
                win_weighted_sum += step_weighted
                win_weighted_cnt += 1

                if is_main:
                    rec = {
                        "step": global_opt_step,
                        "total_steps": total_opt_steps,
                        "epoch": round(epoch + (opt_idx + 1) / float(max(1, len(opt_step_bucket_counts))), 4),
                        "weighted_loss": round(step_weighted, 5),
                        "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else -1.0,
                        "bucket_loss": {
                            b: round(step_b_sum[b] / step_b_cnt[b], 5)
                            for b in ALL_BUCKETS
                            if step_b_cnt[b] > 0
                        },
                        "lr": float(sched.get_last_lr()[0]),
                        "elapsed_s": round(time.time() - t_train0, 2),
                    }
                    with open(step_log_path, "a", encoding="utf-8") as sf:
                        sf.write(json.dumps(rec) + "\n")

                if is_main and (
                    global_opt_step % args.log_every == 0
                    or global_opt_step == total_opt_steps
                    or global_opt_step in ckpt_step_map
                ):
                    elapsed = time.time() - t_train0
                    lr_now = sched.get_last_lr()[0]
                    avg_w = win_weighted_sum / max(1, win_weighted_cnt)
                    b_str = ", ".join(
                        f"{b[:6]}={win_loss_sum[b]/win_loss_cnt[b]:.4f}"
                        for b in ALL_BUCKETS
                        if win_loss_cnt[b] > 0
                    )
                    eta = (elapsed / max(1, global_opt_step)) * (total_opt_steps - global_opt_step)
                    print(
                        f"[SFT:{args.train_mode}:{args.ablation}] ep={epoch+1}/{args.epochs} "
                        f"step={global_opt_step:4d}/{total_opt_steps} "
                        f"wloss={avg_w:.4f} gnorm={grad_norm:.2f} ({b_str}) "
                        f"lr={lr_now:.2e} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )
                    win_loss_sum.clear()
                    win_loss_cnt.clear()
                    win_weighted_sum = 0.0
                    win_weighted_cnt = 0

                if global_opt_step in ckpt_step_map:
                    ep_float, ckpt_tag = ckpt_step_map[global_opt_step]
                    if world_size > 1:
                        dist.barrier()
                    if is_main:
                        raw_model = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
                        ckpt_meta = {
                            "train_mode": args.train_mode,
                            "ablation": args.ablation,
                            "use_all_pool": bool(args.use_all_pool),
                            "epoch_tag": ckpt_tag,
                            "epoch_float": ep_float,
                            "step": global_opt_step,
                            "total_steps": total_opt_steps,
                            "last_weighted_loss": round(step_weighted, 5),
                            "lr": float(sched.get_last_lr()[0]),
                            "skipped_steps": skipped_steps,
                            "elapsed_s": round(time.time() - t_train0, 2),
                            "base_model": args.base_model,
                        }
                        _save_checkpoint(
                            raw_model=raw_model,
                            processor=processor,
                            base_model_dir=Path(args.base_model),
                            out_dir=out_dir,
                            ckpt_tag=ckpt_tag,
                            train_mode=args.train_mode,
                            meta=ckpt_meta,
                            is_final=(global_opt_step == total_opt_steps),
                        )
                    if world_size > 1:
                        dist.barrier()

                step_b_sum.clear()
                step_b_cnt.clear()
                step_weighted = 0.0

    # Optional final LoRA merge_and_unload export
    if args.train_mode == "lora" and args.merged_out_dir:
        if world_size > 1:
            dist.barrier()
        if is_main:
            m_dir = Path(args.merged_out_dir)
            if m_dir.exists():
                shutil.rmtree(m_dir)
            m_dir.mkdir(parents=True, exist_ok=True)
            t_m = time.time()
            peft_model = ddp_model.module if hasattr(ddp_model, "module") else ddp_model
            merged = peft_model.merge_and_unload()
            if hasattr(merged, "config"):
                merged.config.use_cache = True
            merged.save_pretrained(str(m_dir), safe_serialization=True)
            processor.save_pretrained(str(m_dir))
            _copy_base_hf_aux_files(Path(args.base_model), m_dir)
            print(f"[MultiSource-SFT] Merged standalone HF checkpoint -> {m_dir} ({time.time()-t_m:.1f}s)", flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
