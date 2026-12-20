"""Pure-Python multi-source bucket loading, dynamic/full-pool scheduling, Fast-RUA Eq. 2 weighting, and fractional-epoch checkpoint mapping."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

ALL_BUCKETS = (
    "robot_planner",
    "robot_grounder",
    "nat_grounding",
    "cua_grounding",
    "cua_traj",
    "vqa_distill",
)

# Ablation presets anchored on core Robot Planner turns:
#   - `ratios`: target per-epoch sample count per bucket relative to N_robot_planner (0 = disabled).
#               When `use_all_pool=True`, any bucket with ratio > 0 uses 100% of its pool per epoch.
#   - `weights`: per-bucket normalized loss weights (Fast-RUA Eq. 2)
ABLATION_PRESETS: dict[str, dict[str, dict[str, float]]] = {
    "A0": {
        "ratios": {
            "robot_planner": 1.00,
            "robot_grounder": 1.25,
            "nat_grounding": 0.0,
            "cua_grounding": 0.0,
            "cua_traj": 0.0,
            "vqa_distill": 0.0,
        },
        "weights": {
            "robot_planner": 0.60,
            "robot_grounder": 0.40,
        },
    },
    "A1": {
        "ratios": {
            "robot_planner": 1.00,
            "robot_grounder": 1.25,
            "nat_grounding": 0.0,
            "cua_grounding": 0.0,
            "cua_traj": 0.0,
            "vqa_distill": 1.00,
        },
        "weights": {
            "robot_planner": 0.45,
            "robot_grounder": 0.25,
            "vqa_distill": 0.30,
        },
    },
    "A2": {
        "ratios": {
            "robot_planner": 1.00,
            "robot_grounder": 1.25,
            "nat_grounding": 0.72,
            "cua_grounding": 0.0,
            "cua_traj": 0.0,
            "vqa_distill": 0.72,
        },
        "weights": {
            "robot_planner": 0.40,
            "robot_grounder": 0.20,
            "nat_grounding": 0.20,
            "vqa_distill": 0.20,
        },
    },
    "A3": {
        "ratios": {
            "robot_planner": 1.00,
            "robot_grounder": 1.25,
            "nat_grounding": 0.72,
            "cua_grounding": 0.30,
            "cua_traj": 0.18,
            "vqa_distill": 0.54,
        },
        "weights": {
            "robot_planner": 0.35,
            "robot_grounder": 0.20,
            "nat_grounding": 0.15,
            "cua_grounding": 0.05,
            "cua_traj": 0.10,
            "vqa_distill": 0.15,
        },
    },
}


def load_robot_buckets(
    robot_dir: Path,
    *,
    balance_target: int = 0,
    max_rep: int = 5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load robot planner turns and epipolar-consistent grounder rows from robot_dir."""
    planner_path = robot_dir / "planner_sft.jsonl"
    grounder_path = robot_dir / "grounder_sft.jsonl"

    episodes: list[dict[str, Any]] = []
    task_ep_counts: Counter[tuple[str, int]] = Counter()
    with open(planner_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ep = json.loads(line)
            if not ep.get("success", True):
                continue
            episodes.append(ep)
            task_ep_counts[(str(ep.get("suite", "")), int(ep.get("task_id", -1)))] += 1

    def _task_rep(suite: str, tid: int) -> int:
        if balance_target <= 0:
            return 1
        cnt = max(1, int(task_ep_counts.get((suite, tid), 1)))
        if cnt >= balance_target:
            return 1
        return min(max_rep, max(1, int(round(balance_target / float(cnt)))))

    planner_samples: list[dict[str, Any]] = []
    for ep in episodes:
        suite = str(ep.get("suite", ""))
        tid = int(ep.get("task_id", -1))
        rep = _task_rep(suite, tid)
        thinking = ep.get("enable_thinking", True)
        if not isinstance(thinking, bool):
            raise ValueError("Planner enable_thinking must be a boolean")
        msgs = ep["messages"]
        sys_msg = msgs[0]
        idx = 1
        while idx + 1 < len(msgs):
            u_msg, a_msg = msgs[idx], msgs[idx + 1]
            idx += 2
            if u_msg.get("role") != "user" or a_msg.get("role") != "assistant":
                continue
            item = {
                "bucket": "robot_planner",
                "root": str(robot_dir),
                "enable_thinking": thinking,
                "prompt_messages": [sys_msg, u_msg],
                "assistant_content": str(a_msg["content"]),
            }
            for _ in range(rep):
                planner_samples.append(item)

    grounder_samples: list[dict[str, Any]] = []
    if grounder_path.exists():
        with open(grounder_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                if not g.get("epipolar_consistent", True):
                    continue
                gmsgs = g["messages"]
                if len(gmsgs) < 2:
                    continue
                suite = str(g.get("suite", ""))
                tid = int(g.get("task_id", -1))
                rep = _task_rep(suite, tid) if suite and tid >= 0 else 1
                item = {
                    "bucket": "robot_grounder",
                    "root": str(robot_dir),
                    "enable_thinking": False,
                    "prompt_messages": gmsgs[:-1],
                    "assistant_content": str(gmsgs[-1]["content"]),
                }
                for _ in range(rep):
                    grounder_samples.append(item)

    return planner_samples, grounder_samples


def load_general_buckets(general_dir: Path) -> dict[str, list[dict[str, Any]]]:
    """Load all available general co-training bucket JSONLs from general_dir."""
    file_map = {
        "nat_grounding": "bucket_nat_grounding.jsonl",
        "cua_grounding": "bucket_cua_grounding.jsonl",
        "cua_traj": "bucket_cua_traj.jsonl",
        "vqa_distill": "bucket_vqa_distill.jsonl",
    }
    pools: dict[str, list[dict[str, Any]]] = {k: [] for k in file_map}
    for bname, fname in file_map.items():
        fp = general_dir / fname
        if not fp.exists():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = r.get("messages") or []
                if len(msgs) < 2 or msgs[-1].get("role") != "assistant":
                    continue
                pools[bname].append(
                    {
                        "bucket": bname,
                        "root": str(general_dir),
                        "enable_thinking": bool(r.get("enable_thinking", False)),
                        "prompt_messages": msgs[:-1],
                        "assistant_content": str(msgs[-1]["content"]),
                    }
                )
    return pools


def build_epoch_schedule(
    pools: dict[str, list[dict[str, Any]]],
    ratios: dict[str, float],
    *,
    world_size: int,
    grad_accum: int,
    epoch: int,
    seed: int = 42,
    use_all_pool: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, int]]]:
    """Construct a proportional, rank-aligned, opt-step-aware sample schedule for one epoch.

    When `use_all_pool=True`, every active bucket (`ratios[b] > 0` and non-empty pool) uses 100%
    of its pool every epoch (with minimal wrap padding to align `world_size` and `grad_accum`
    so zero unique samples are dropped), while preserving proportional interleaving and
    Fast-RUA Eq. 2 per-bucket loss weighting.
    """
    n_planner = len(pools.get("robot_planner", []))
    if n_planner <= 0:
        raise ValueError("robot_planner pool is empty!")

    rng = random.Random(seed + epoch * 1009)
    active_samples: dict[str, list[dict[str, Any]]] = {}

    for bname in ALL_BUCKETS:
        ratio = float(ratios.get(bname, 0.0))
        pool = pools.get(bname, [])
        if ratio <= 0.0 or not pool:
            continue
        if use_all_pool or bname == "robot_planner":
            target_n = len(pool)
        else:
            target_n = int(round(n_planner * ratio))
        if target_n <= 0:
            continue

        # Stable per-bucket permutation (deterministic across processes/runs)
        b_idx = ALL_BUCKETS.index(bname)
        perm_rng = random.Random(seed + 7919 * (b_idx + 1))
        order = list(range(len(pool)))
        perm_rng.shuffle(order)

        if target_n < len(pool):
            start = (epoch * target_n) % len(pool)
            picked_idx = [order[(start + i) % len(pool)] for i in range(target_n)]
        else:
            picked_idx = order[:]
        rng.shuffle(picked_idx)
        active_samples[bname] = [pool[i] for i in picked_idx]

    micro_chunks: dict[str, list[list[dict[str, Any]]]] = {}
    for bname, items in active_samples.items():
        if use_all_pool:
            n_chunks = max(1, int(math.ceil(len(items) / float(world_size))))
        else:
            n_chunks = max(1, len(items) // world_size)
        if len(items) < n_chunks * world_size:
            pad = [items[i % len(items)] for i in range(n_chunks * world_size - len(items))]
            items = items + pad
        chunks = [items[i * world_size : (i + 1) * world_size] for i in range(n_chunks)]
        rng.shuffle(chunks)
        micro_chunks[bname] = chunks

    total_micro = sum(len(v) for v in micro_chunks.values())
    if use_all_pool:
        n_opt_steps = max(1, int(math.ceil(total_micro / float(grad_accum))))
    else:
        n_opt_steps = max(1, total_micro // grad_accum)
    usable_micro = n_opt_steps * grad_accum

    raw_counts = {b: len(v) * (usable_micro / float(total_micro)) for b, v in micro_chunks.items()}
    int_counts = {b: min(len(micro_chunks[b]), int(math.floor(c))) for b, c in raw_counts.items()}
    for b in micro_chunks:
        if int_counts[b] == 0:
            int_counts[b] = 1
    rem = usable_micro - sum(int_counts.values())
    if rem > 0:
        fracs = sorted(micro_chunks.keys(), key=lambda b: raw_counts[b] - int_counts[b], reverse=True)
        for b in fracs:
            if rem <= 0:
                break
            if int_counts[b] < len(micro_chunks[b]):
                int_counts[b] += 1
                rem -= 1
        by_size = sorted(micro_chunks.keys(), key=lambda b: len(micro_chunks[b]), reverse=True)
        rr_i = 0
        while rem > 0:
            int_counts[by_size[rr_i % len(by_size)]] += 1
            rr_i += 1
            rem -= 1
    elif rem < 0:
        for b in sorted(micro_chunks.keys(), key=lambda b: int_counts[b], reverse=True):
            while rem < 0 and int_counts[b] > 1:
                int_counts[b] -= 1
                rem += 1

    cursors = {b: 0 for b in micro_chunks}
    remain = dict(int_counts)
    credit = {b: 0.0 for b in micro_chunks}
    rates = {b: int_counts[b] / float(usable_micro) for b in micro_chunks}

    ordered_chunks: list[tuple[str, list[dict[str, Any]]]] = []
    for _ in range(usable_micro):
        for b in micro_chunks:
            if remain[b] > 0:
                credit[b] += rates[b]
        avail = [b for b in micro_chunks if remain[b] > 0]
        chosen = max(avail, key=lambda b: (credit[b], remain[b]))
        credit[chosen] -= 1.0
        remain[chosen] -= 1
        pool_chunks = micro_chunks[chosen]
        ch = pool_chunks[cursors[chosen] % len(pool_chunks)]
        cursors[chosen] += 1
        ordered_chunks.append((chosen, ch))

    flat_samples: list[dict[str, Any]] = []
    opt_step_bucket_counts: list[dict[str, int]] = []
    for opt_i in range(n_opt_steps):
        step_slice = ordered_chunks[opt_i * grad_accum : (opt_i + 1) * grad_accum]
        cnts: Counter[str] = Counter()
        for bname, ch in step_slice:
            cnts[bname] += 1
            flat_samples.extend(ch)
        opt_step_bucket_counts.append(dict(cnts))

    return flat_samples, opt_step_bucket_counts


def compute_microstep_loss_scale(
    bucket: str,
    opt_step_counts: dict[str, int],
    bucket_weights: dict[str, float],
) -> float:
    """Exact Fast-RUA Eq. 2 scaling factor for one micro-step inside an optimizer step."""
    active_w_sum = sum(float(bucket_weights.get(b, 0.0)) for b in opt_step_counts)
    if active_w_sum <= 0.0:
        total_m = sum(opt_step_counts.values())
        return 1.0 / max(1, total_m)
    w_tilde = float(bucket_weights.get(bucket, 0.0)) / active_w_sum
    k_s = max(1, int(opt_step_counts.get(bucket, 1)))
    return w_tilde / float(k_s)


def format_epoch_tag(epoch_float: float) -> str:
    """Format a fractional epoch value cleanly (e.g. 0.5 -> 'epoch_0.5', 2.0 -> 'epoch_2.0')."""
    r = round(float(epoch_float), 4)
    if abs(r * 10.0 - round(r * 10.0)) < 1e-6:
        return f"epoch_{r:.1f}"
    s = f"{r:.4f}".rstrip("0").rstrip(".")
    return f"epoch_{s}"


def compute_checkpoint_steps(
    epoch_step_counts: list[int],
    save_every_epochs: float,
) -> dict[int, tuple[float, str]]:
    """Map global 1-based optimizer step -> (epoch_float, dir_tag) for fractional-epoch saves.

    Always includes the final step as `epoch_{len(epoch_step_counts):.1f}`.
    Example: `epoch_step_counts=[661, 661]`, `save_every_epochs=0.5` ->
      `{330: (0.5, 'epoch_0.5'), 661: (1.0, 'epoch_1.0'), 991: (1.5, 'epoch_1.5'), 1322: (2.0, 'epoch_2.0')}`.
    """
    n_epochs = len(epoch_step_counts)
    if n_epochs <= 0:
        return {}
    cum_steps: list[int] = [0]
    for cnt in epoch_step_counts:
        cum_steps.append(cum_steps[-1] + int(cnt))
    total_steps = cum_steps[-1]
    if total_steps <= 0:
        return {}

    save_map: dict[int, tuple[float, str]] = {}
    if save_every_epochs > 0.0:
        k = 1
        while True:
            ep_val = round(k * float(save_every_epochs), 6)
            if ep_val > n_epochs + 1e-6:
                break
            ep_clamped = min(float(n_epochs), ep_val)
            ep_idx = int(math.floor(ep_clamped + 1e-9))
            frac = ep_clamped - ep_idx
            if ep_idx >= n_epochs or frac < 1e-6:
                gstep = cum_steps[min(ep_idx, n_epochs)]
            else:
                local_step = max(1, int(round(frac * epoch_step_counts[ep_idx])))
                local_step = min(epoch_step_counts[ep_idx], local_step)
                gstep = cum_steps[ep_idx] + local_step
            gstep = max(1, min(total_steps, gstep))
            save_map[gstep] = (ep_clamped, format_epoch_tag(ep_clamped))
            k += 1

    # Always guarantee the exact final step has the final epoch checkpoint tag
    save_map[total_steps] = (float(n_epochs), format_epoch_tag(float(n_epochs)))
    return dict(sorted(save_map.items()))
