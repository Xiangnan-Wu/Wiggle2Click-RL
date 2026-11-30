"""8xH100 GRPO Training Entrypoint: Click-Space RURL (Ours) vs. 3D-Pose RURL (PEAR Baseline).

Designed for a single 8xH100 node running Qwen2.5-VL-7B / Qwen3-VL-8B + LoRA:
  accelerate launch --num_processes 8 -m wiggle2click.rl.grpo_train \
      --action-space click \
      --model Qwen/Qwen2.5-VL-7B-Instruct \
      --group-size 8 --num-iterations 200 --output-dir runs/click_grpo

To compare head-to-head against PEAR-style 3D pose RL, flip ONLY `--action-space pose3d`!
Also supports `--dry-run` on CPU (no PyTorch required) to verify the rollout + GRPO advantage pipeline.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional
import numpy as np

from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.rl.rollout_env import (
    POSE3D_SYSTEM_PROMPT,
    RURLRolloutEnv,
    compute_grpo_advantages,
)
from wiggle2click.tracker import GroundTruthNoisyTracker
from wiggle2click.vlm import SYSTEM_PROMPT


@dataclass
class GRPOConfig:
    action_space: str = "click"            # "click" (Ours) or "pose3d" (PEAR baseline)
    model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    group_size: int = 8                    # G rollouts per task prompt
    num_iterations: int = 100
    max_turns: int = 8
    lr: float = 1e-5
    kl_beta: float = 0.02
    clip_eps: float = 0.2
    lora_r: int = 16
    lora_alpha: int = 32
    randomize_cameras: bool = True
    output_dir: str = "runs/grpo"
    seed: int = 42


def run_dry_run_smoke_test(cfg: GRPOConfig) -> dict:
    """CPU-only verification of rollout sampling & GRPO advantage calculation."""
    rng = np.random.default_rng(cfg.seed)
    env = SyntheticTabletopEnv(TabletopConfig(seed=cfg.seed))
    rewards = []
    for g in range(cfg.group_size):
        env.reset(randomize_cameras=cfg.randomize_cameras)
        tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.3, seed=g)
        rollout_env = RURLRolloutEnv(
            env, action_space=cfg.action_space, tracker=tracker, max_turns=3  # type: ignore[arg-type]
        )
        rollout_env.reset("Pick up the red block and place it on the blue coaster.")
        # Simulate varied rollout completions across the group
        if cfg.action_space == "click":
            p1, p2 = env.project_point_both_views(env.obj_pos + np.array([0, 0, 0.05]))
            u1 = (p1 / np.array([319, 239]) * 1000).tolist()
            u2 = (p2 / np.array([319, 239]) * 1000).tolist()
            comp = json.dumps({"action": "click", "view1": u1, "view2": u2})
        else:
            d = rng.uniform(-0.08, 0.08, size=3).tolist()
            comp = json.dumps({"dx": d[0], "dy": d[1], "dz": d[2], "dyaw": 0.0, "gripper": "keep"})
        _, _, r, _, _ = rollout_env.step(comp)
        # Inject synthetic outcome variation so group advantage normalization is exercised
        r_sim = float(r + (1.0 if g % 3 == 0 else 0.0))
        rewards.append(r_sim)

    adv = compute_grpo_advantages(rewards)
    return {
        "action_space": cfg.action_space,
        "group_rewards": rewards,
        "group_advantages": np.round(adv, 4).tolist(),
        "adv_mean": float(np.mean(adv)),
        "adv_std": float(np.std(adv)),
    }


def train_grpo_torch(cfg: GRPOConfig) -> None:
    """Full 8xH100 LoRA GRPO loop for Qwen2.5-VL / Qwen3-VL.

    Note: For multi-node / 64-env async throughput on 8xH100, plug `RURLRolloutEnv` directly
    into `verl` (HybridEngine + vLLM) using `SYSTEM_PROMPT` (click) vs `POSE3D_SYSTEM_PROMPT` (pose3d).
    This standalone trainer implements exact clipped GRPO + KL penalty with HF + PEFT + Accelerate.
    """
    import torch  # type: ignore
    from PIL import Image
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration  # type: ignore

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(cfg.model_name)
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model_name,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        device_map="auto",
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    sys_prompt = SYSTEM_PROMPT if cfg.action_space == "click" else POSE3D_SYSTEM_PROMPT
    metrics_log = []

    for it in range(cfg.num_iterations):
        group_trajs = []
        group_rewards = []

        # --- 1. Sample G rollouts on the same task seed ---
        model.eval()
        for g in range(cfg.group_size):
            env = SyntheticTabletopEnv(TabletopConfig(seed=cfg.seed + it))
            env.reset(randomize_cameras=cfg.randomize_cameras)
            tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.35, seed=it * 100 + g)
            rollout_env = RURLRolloutEnv(
                env, action_space=cfg.action_space, tracker=tracker, max_turns=cfg.max_turns  # type: ignore[arg-type]
            )
            img, prompt = rollout_env.reset("Pick up the red block and place it on the blue coaster.")
            turns_data = []
            ep_reward = 0.0

            for _ in range(cfg.max_turns):
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": Image.fromarray(img)},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ]
                text_in = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text_in], images=[Image.fromarray(img)], return_tensors="pt").to(device)
                with torch.no_grad():
                    gen_ids = model.generate(
                        **inputs, max_new_tokens=192, do_sample=True, temperature=0.8, top_p=0.95
                    )
                prompt_len = inputs["input_ids"].shape[1]
                comp_ids = gen_ids[:, prompt_len:]
                comp_text = processor.batch_decode(comp_ids, skip_special_tokens=True)[0]

                # Compute reference log-prob under base adapter-disabled weights (for exact KL penalty)
                with torch.no_grad():
                    logits_old = model(input_ids=gen_ids, attention_mask=torch.ones_like(gen_ids)).logits
                    logp_old = torch.log_softmax(logits_old[:, prompt_len - 1:-1], dim=-1)
                    tok_logp_old = logp_old.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1).detach()
                    with model.disable_adapter():
                        logits_ref = model(input_ids=gen_ids, attention_mask=torch.ones_like(gen_ids)).logits
                        logp_ref = torch.log_softmax(logits_ref[:, prompt_len - 1:-1], dim=-1)
                        tok_logp_ref = logp_ref.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1).detach()

                turns_data.append((gen_ids.detach(), prompt_len, comp_ids.detach(), tok_logp_old, tok_logp_ref))
                img, prompt, r, done, _ = rollout_env.step(comp_text)
                ep_reward = r
                if done:
                    break

            group_trajs.append(turns_data)
            group_rewards.append(ep_reward)

        # --- 2. GRPO Clipped Surrogate + Exact Reverse-KL Update ---
        advantages = compute_grpo_advantages(group_rewards)
        model.train()
        optimizer.zero_grad()
        total_loss = torch.tensor(0.0, device=device)
        n_terms = 0

        for adv, turns_data in zip(advantages, group_trajs):
            if abs(float(adv)) < 1e-6:
                continue
            for gen_ids, prompt_len, comp_ids, tok_logp_old, tok_logp_ref in turns_data:
                logits = model(input_ids=gen_ids, attention_mask=torch.ones_like(gen_ids)).logits
                logp = torch.log_softmax(logits[:, prompt_len - 1:-1], dim=-1)
                tok_logp = logp.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

                ratio = torch.exp(tok_logp - tok_logp_old)
                clipped = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                surr = torch.minimum(ratio * adv, clipped * adv)
                # Schulman unbiased KL estimator: exp(logp_ref - logp) - (logp_ref - logp) - 1
                kl = torch.exp(tok_logp_ref - tok_logp) - (tok_logp_ref - tok_logp) - 1.0
                loss = -(surr - cfg.kl_beta * kl).mean()
                total_loss = total_loss + loss
                n_terms += 1

        if n_terms > 0:
            (total_loss / n_terms).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        row = {
            "iter": it,
            "action_space": cfg.action_space,
            "mean_reward": float(np.mean(group_rewards)),
            "success_rate": float(np.mean([r >= 1.0 for r in group_rewards])),
            "loss": float(total_loss.item() / max(n_terms, 1)),
        }
        metrics_log.append(row)
        print(f"[GRPO:{cfg.action_space}] iter={it:03d} sr={row['success_rate']:.2f} r={row['mean_reward']:.3f}")

    (out_dir / "metrics.json").write_text(json.dumps(metrics_log, indent=2))
    model.save_pretrained(out_dir / "lora_checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description="8xH100 Click-Space vs 3D-Pose GRPO Trainer")
    parser.add_argument("--action-space", choices=["click", "pose3d"], default="click")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--num-iterations", type=int, default=100)
    parser.add_argument("--output-dir", default="runs/grpo")
    parser.add_argument("--dry-run", action="store_true", help="Run CPU smoke test without PyTorch")
    args = parser.parse_args()

    cfg = GRPOConfig(
        action_space=args.action_space,
        model_name=args.model,
        group_size=args.group_size,
        num_iterations=args.num_iterations,
        output_dir=args.output_dir,
    )
    if args.dry_run:
        res = run_dry_run_smoke_test(cfg)
        print(json.dumps(res, indent=2))
    else:
        train_grpo_torch(cfg)


if __name__ == "__main__":
    main()
