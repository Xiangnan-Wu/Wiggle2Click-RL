"""One global, deterministic Planner sample plan per trainer update. No rollout rows."""
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from wiggle2click.planner_format import parse_planner_output

# veRL also installs a top-level "scripts" package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

KINDS = ("angle", "wrist", "context", "normal")


@dataclass(frozen=True)
class Config:
    root: Path
    interval: int
    batch: int
    mix: tuple
    coef: float
    seed: int

    @classmethod
    def read(cls):
        env = os.environ
        if env.get("WIGGLE_REPLAY_ENABLE", "0") != "1":
            return None
        coef = float(env.get("WIGGLE_REPLAY_COEF", "0.01"))
        if coef == 0:
            return None
        batch = int(env.get("WIGGLE_REPLAY_GLOBAL_BATCH", "16"))
        mix = tuple(map(int, env.get("WIGGLE_REPLAY_MIX", "4,4,4,4").split(",")))
        interval = int(env.get("WIGGLE_REPLAY_INTERVAL", "1"))
        if (not math.isfinite(coef) or coef < 0 or interval <= 0 or batch <= 0
                or len(mix) != 4 or min(mix) < 0 or sum(mix) != batch):
            raise ValueError("Invalid Planner replay coefficient, interval or batch/mix")
        return cls(Path(env["WIGGLE_REPLAY_DATA_ROOT"]), interval, batch, mix, coef,
                   int(env.get("WIGGLE_REPLAY_SEED", "42")))


def kind(action):
    if action["action"] != "rotate":
        return None
    if action.get("angle_deg") is not None:
        return "angle"
    if action.get("wrist_direction_v1") is not None:
        return "wrist"
    return "other"


class PlannerIndex:
    """Trainer-local cache. Rows are byte offsets and turns; no decoded frames or prompts."""
    def __init__(self, cfg):
        from prepare_planner_replay import PLANNER_SHA

        self.cfg = cfg
        self.pools = {k: [] for k in KINDS}
        self.before, self.after = [], []
        seen, digest = set(), hashlib.sha256()
        counts = Counter()
        with (cfg.root / "planner_sft.jsonl").open("rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                digest.update(line)
                ep = json.loads(line)
                if (not ep["success"] or ep["id"] in seen or
                        (ep["suite"] == "libero_goal" and ep["trial_id"] >= 40)):
                    raise ValueError(f"Invalid replay episode: {ep['id']}")
                seen.add(ep["id"])
                msgs = ep["messages"]
                if [m["role"] for m in msgs] != ["system"] + ["user", "assistant"] * ep["turns"]:
                    raise ValueError(f"Invalid Planner decision order: {ep['id']}")
                acts = [kind(parse_planner_output(m["content"], thinking=ep["enable_thinking"])[0])
                        for m in msgs[2::2]]
                counts.update(acts)
                for i, action in enumerate(acts):
                    key = (offset, i)
                    if action == "other":
                        continue
                    if action is None:
                        before = i + 1 < len(acts) and acts[i + 1] is not None
                        after = i > 0 and acts[i - 1] is not None
                        if before:
                            self.before.append(key)
                        if after:
                            self.after.append(key)
                        action = "context" if before or after else "normal"
                    self.pools[action].append(key)
        if (digest.hexdigest() != PLANNER_SHA or len(seen) != 4500 or sum(counts.values()) != 48820
                or (counts["angle"], counts["wrist"], counts["other"]) != (1468, 804, 1)):
            raise ValueError(f"Unexpected SFT4500 Planner data: {len(seen)=} {counts=}")
        if any(n > len(self.pools[k]) for k, n in zip(KINDS, cfg.mix)):
            raise ValueError("Replay mix exceeds pool size")
        self.last_step = None
        print("PLANNER_REPLAY_INDEX", {k: len(v) for k, v in self.pools.items()}, flush=True)

    def plan(self, step):
        if step <= 0 or step % self.cfg.interval or step == self.last_step:
            return None
        rng = random.Random(f"{self.cfg.seed}:{step}")
        rows = []
        for k, n in zip(KINDS, self.cfg.mix):
            if k == "context":
                # A non-rotate between two rotations belongs to both sides, but is drawn only once.
                chosen = rng.sample(self.before, min(n // 2, len(self.before)))
                rest = [r for r in self.after if r not in chosen]
                chosen += rng.sample(rest, min(n - len(chosen), len(rest)))
                if len(chosen) < n:
                    chosen += rng.sample([r for r in self.pools[k] if r not in chosen], n - len(chosen))
            else:
                chosen = rng.sample(self.pools[k], n)
            rows.extend((k, *r) for r in chosen)
        rng.shuffle(rows)
        self.last_step = step
        return json.dumps((step, rows), separators=(",", ":"))


def shard(plan, dp, rank):
    step, rows = json.loads(plan)
    if not rows or len(rows) % dp or not 0 <= rank < dp:
        raise ValueError(f"Replay global batch {len(rows)} must divide evenly across DP={dp}")
    return step, rows[rank::dp]


def read_sample(f, root, row):
    _, offset, turn = row
    f.seek(offset)
    ep = json.loads(f.readline())
    msgs = ep["messages"]
    return dict(bucket="robot_planner", root=str(root), enable_thinking=ep["enable_thinking"],
                prompt_messages=[msgs[0], msgs[2 * turn + 1]],
                assistant_content=msgs[2 * turn + 2]["content"])

def encode(sample, processor):
    """Use the SFT Chat Template and processor, with no supervised-token truncation."""
    import torch
    from train_multisource_sft import RankShardedMultiSourceDataset
    from verl.utils import tensordict_utils as tu

    ex = RankShardedMultiSourceDataset([sample], 0, 1, processor, max_length=2**31 - 1)[0]
    ids = ex["input_ids"]
    valid = ex["labels"].ne(-100) & ex["attention_mask"].bool()
    eos = processor.tokenizer.convert_tokens_to_ids("<|im_end|>")
    if (not valid.any() or valid[0] or not ids[valid].eq(eos).any()
            or ids[valid].eq(processor.image_token_id).any()):
        raise ValueError("Invalid Planner answer/image/EOS mask")
    grid = ex["image_grid_thw"]
    vision, _ = processor.get_rope_index(
        input_ids=ids[None], image_grid_thw=grid, attention_mask=ex["attention_mask"][None],
        mm_token_type_ids=ex["mm_token_type_ids"][None],
    )
    pos = torch.cat((torch.arange(len(ids))[None], vision[:, 0]), dim=0)
    # Match veRL's packed [1, jagged] ids and [1, 4, jagged] M-RoPE positions.
    td = tu.get_tensordict({
        "input_ids": tu.nested_tensor_from_tensor_list([ids]),
        "position_ids": tu.nested_tensor_from_tensor_list([pos]),
        "answer_mask": valid[None],
    })
    tu.assign_non_tensor_stack(td, "multi_modal_inputs", [
        {"pixel_values": ex["pixel_values"], "image_grid_thw": grid}
    ])
    tu.assign_non_tensor(td, temperature=1.0, use_remove_padding=True, use_fused_kernels=True,
                         calculate_entropy=False, score_centering=False)
    return td


def teacher_ce(model_output, data, dp_group=None):
    # Fused actor head already shifted labels, gathered SP slices and unpadded.
    # NLL of each next token at temperature 1 is teacher-forcing cross entropy.
    logp = model_output["log_probs"].values()
    return -logp[:-1][data["answer_mask"][0, 1:]].float().mean(), {}


def backward(engine, plan):
    import torch
    import torch.distributed as dist

    device = torch.cuda.current_device()
    torch.cuda.synchronize()
    start = time.perf_counter()
    dp = engine.get_data_parallel_size()
    error = None
    try:
        cfg = Config.read()
        step, rows = shard(plan, dp, engine.get_data_parallel_rank())
        if (cfg is None or len(rows) * dp != cfg.batch or step % cfg.interval
                or not engine.use_remove_padding or not engine.model_config.use_fused_kernels):
            raise ValueError("Replay requires consistent settings and the packed fused Qwen actor")
        with (cfg.root / "planner_sft.jsonl").open("rb") as f:
            batches = [encode(read_sample(f, cfg.root, row), engine.model_config.processor) for row in rows]
    except Exception as exc:
        error = exc
    # All ranks finish host-side I/O before any enters the first FSDP/SP collective.
    bad = torch.tensor(int(error is not None), device=device)
    dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    if bad.item():
        raise RuntimeError("Planner replay input failed on one or more actor ranks") from error

    counts = Counter(r[0] for r in rows)
    token_count = sum(int(b["answer_mask"].sum()) for b in batches)
    total = torch.zeros((), device=device)
    for batch in batches:
        # FSDP averages DP gradients. veRL's gather backward already accounts for SP.
        loss, _ = engine.forward_step(batch, loss_function=teacher_ce, forward_only=False)
        total += loss.detach()
        weighted = loss * (cfg.coef * dp / cfg.batch)
        scaler = getattr(engine, "scaler", None)
        (scaler.scale(weighted) if scaler is not None else weighted).backward()

    stats = torch.tensor([total.item(), len(rows), token_count, *(counts[k] for k in KINDS)],
                         device=device, dtype=torch.float64)
    dist.all_reduce(stats, group=engine.get_data_parallel_group())
    loss_sum, n, tokens, *sizes = stats.tolist()
    if n != cfg.batch or tuple(sizes) != cfg.mix or not math.isfinite(loss_sum):
        raise RuntimeError(f"Invalid global replay metrics: {stats.tolist()}")
    # Do not reset CUDA's high-water mark: veRL reports it after optimizer.step.
    perf = torch.tensor([time.perf_counter() - start, torch.cuda.max_memory_allocated() / 2**30],
                        device=device, dtype=torch.float64)
    dist.all_reduce(perf, op=dist.ReduceOp.MAX)
    elapsed, peak = perf.tolist()
    metrics = dict(loss=loss_sum / n, weighted_loss=cfg.coef * loss_sum / n, sample_count=n,
                   valid_tokens=tokens, time_seconds=elapsed, peak_memory=peak)
    metrics.update({k + "_count": v for k, v in zip(KINDS, sizes)})
    # TrainingWorker gathers lists from DP ranks, flattens, then averages identical global values.
    return {"replay/" + k: [v] for k, v in metrics.items()}
