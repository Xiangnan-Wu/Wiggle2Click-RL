# Wiggle-to-Click (`v9.8.5b`) × PEAR (`mit-han-lab/pear`) RL Bridge

Minimal, self-contained overlay connecting `wiggle2click v9.8.5b` (strictly orthogonal 5-primitive 2D GUI CUA, `512×512 + 256×256`, `16 turns`, **100% real zero-calibration Action-Guided SAM 2.1 Hiera-Large**) to PEAR's asynchronous distributed GRPO engine (`veRL` + `Ray` + `vLLM` + `FSDP2` + `Qwen3.5` Hopper/Blackwell kernels).

## Train-Eval Exact Parity (Zero Privileged Simulator Info)
- Both RL rollouts and evaluation execute the **exact same** pure-RGB self-discovery, active Jacobian micro-probing, and `SAM2HandMaskTracker(rigid_3pt_guard=True)` pipeline — no simulator ground-truth keypoint projection is ever used.
- `WiggleLiberoEnv` sets `REUSE_PROCESS = True`, loading SAM 2.1 Hiera-Large **once** per worker (~2.2 GB VRAM) and keeping it hot across episodes while only resetting the MuJoCo scene via hardware GPU EGL.
- On a single **4×H100 (80 GB)** node, **GPU 3** cleanly colocates the Frozen Grounder vLLM (`--gpu-memory-utilization 0.40` ≈ 32 GB) + **12 warm SAM 2.1 + EGL LIBERO workers** (~26 GB) ≈ **58 / 80 GB**, keeping GPUs 0–1 (FSDP2 Trainer) and GPU 2 (Rollout vLLM) 100% dedicated.

## Contents
- `patches/pear_stateful_hooks.patch`: 5-file backward-compatible upstream PEAR patch (`pear/sim/env.py`, `pear/sim/server.py`, `pear/envs/tool.py`, `pear/agent_loop/agent_loop.py`, `pear/agent_loop/tool_parser.py`) adding exact `v9.8.5b` prompt/observation formatting hooks, per-turn `max_turn_tokens=8192` cap, tolerant JSON object extraction, and `StatefulEnv.REUSE_PROCESS=True` warm SAM 2.1 reuse while keeping PEAR's RL training engine 100% intact.
- `wiggle_libero/`: `WiggleLiberoEnv(StatefulEnv)` + `WiggleLiberoDirectEnv` (Phase B2 ready) + LIBERO configs (`libero_gso_smoke.json`, `libero_gso_all.json`, `libero_4suite_all.json`, `libero_goal_val.json`).
- `recipes/`:
  - `qwen3_5_9b.sh`: Hardware profiles for `h100_4gpu` (single-node 4×H100), `h200_32gpu` (32×H200), and `gb300_8gpu` (8×B300), keeping `Qwen3_5TrainingKernels` ON and setting `rollout.kernels=null` for 9B TP=1.
  - `start_ray_4xh100.sh`: Single-node 4×H100 bootstrapper (GPU 3 frozen Grounder vLLM @ 0.40 util + GPUs 0–2 Ray head with `trainer:2, rollout:1, wiggle_libero:12, libero:16`).
  - `run_phase_a_4xh100.sh`: Phase A Click-Space GRPO launcher (16 turns, 512+256, `max_turn_tokens=8192`, `MAX_RESPONSE=40960`, real SAM 2.1 + GPU EGL on GPU 3).
  - `run_pear_3d_baseline_4xh100.sh`: Identical-compute PEAR native 3D-Pose GRPO baseline.

## 4×H100 Quickstart (Reusing Existing Qwen3.5-9B, LIBERO & SAM 2.1)

```bash
# 1. Install PEAR verl once if not already built (mesa is ONLY needed for the stock 3D-Pose CPU baseline):
git clone https://github.com/mit-han-lab/pear.git /data/pear_repo
cd /data/pear_repo
WORK_DIR=/data/pear_work bash scripts/install.sh verl

# 2. Apply Wiggle-to-Click bridge overlay (idempotent):
bash scripts/install_pear_bridge.sh /data/pear_repo /data/pear_work /path/to/your/libero/bin/python

# 3. Start single-node 4xH100 Ray + GPU 3 Frozen Grounder (0.40 util, leaving 48 GB for 12 SAM 2.1 workers):
WORK_DIR=/data/pear_work MODEL=/path/to/Qwen3.5-9B \
  bash /data/pear_repo/examples/models/qwen3_5_9b_wiggle/start_ray_4xh100.sh

# 4. Run 10-step smoke test on LIBERO GSO subset (100% real SAM 2.1 Hiera-Large):
WORK_DIR=/data/pear_work \
MODEL=/path/to/Qwen3.5-9B \
LIBERO_PYTHON=/path/to/your/libero/bin/python \
WIGGLE2CLICK_ROOT=/path/to/RL \
SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt \
RUN=/data/pear_work/runs/wiggle_phase_a_smoke \
EPISODES=/data/pear_repo/pear/envs/wiggle_libero/configs/libero_gso_smoke.json \
STEPS=10 \
  bash /data/pear_repo/examples/models/qwen3_5_9b_wiggle/run_phase_a_4xh100.sh
```

## Scaling to 8×B300 / 32×H200
For single-node **8×B300 (8 × 288 GB HBM3e)** high-speed training (Phase B.1 Joint Planner+Grounder GRPO, Hybrid 8× vLLM Rollout, 64 warm SAM 2.1 + EGL workers, `BATCH=32`, no GPU model assertion) and the complete step-by-step installation & debug runbook, see **[`docs/RL_SETUP_DEBUG_AND_8xB300.md`](../docs/RL_SETUP_DEBUG_AND_8xB300.md)** and launch directly via `pear_bridge/recipes/run_8xb300.sh`.
