# Wiggle-to-Click (ICML 2027)

[RL V2 training and deployment](deploy/aidi/README.md) · [Planner credit and Grounder sampling](wiggle2click/credit_v2.py)

**Collapsing Robot-Use into Computer-Use via Active Jacobian Probing**

> Zero camera calibration $\cdot$ Zero depth sensor $\cdot$ Zero URDF $\cdot$ Zero markers $\cdot$ Zero training (plus 8$\times$H100 Click-Space GRPO extension).

- **Research Proposal**: [proposal.pdf](proposal.pdf) ([proposal.md](proposal.md) / [proposal.tex](proposal.tex))

---

## Repository Structure

```text
wiggle2click/
├── types.py           # CameraBatch, TrackingState, GUICommand, ServoOutcome
├── discovery.py       # 0.2s Gripper-Twitch & Wrist-Twist Optical-Flow Self-Discovery
├── geometry.py        # Central-Diff Active Probing, 4x3 SVD Zero-Calib Epipolar Verifier,
│                      # 180-deg Pinch Symmetry, Camera-Agnostic Hover via J[:, 2]
├── servo.py           # Weighted LM-IBVS + Safeguarded Broyden Rank-1 Update + Auto Re-Probe
├── tracker.py         # Lucas-Kanade (CPU), CoTracker3 Online (GPU), GroundTruthNoisyTracker
├── vlm.py             # Cursor Overlay + OpenAI/vLLM (Qwen-VL/UI-TARS/GPT) & Anthropic (Claude)
├── agent.py           # End-to-End WiggleToClickAgent
├── envs/
│   ├── synthetic.py   # 3D Pinhole Perspective Tabletop Sim (Camera Kick, Occlusion, Taped Tool)
│   ├── libero_env.py  # LIBERO / LIBERO-Pro (MuJoCo) Adapter + WildCamWrapper
│   └── franka_env.py  # Real Franka Panda (Deoxys / Polymetis / Dry-Run) + Dual Uncalibrated RGB
└── rl/
    ├── rollout_env.py # Unified Multi-Turn Env: Click-Space GRPO (Ours) vs 3D-Pose GRPO (PEAR)
    └── grpo_train.py  # 8xH100 LoRA GRPO trainer for Qwen2.5-VL / Qwen3-VL
scripts/
├── run_demo.py                 # Local end-to-end demo (Pick-Place, Camera Kick, Taped Spoon)
├── verify_theorem1_ucurve.py   # Reproduces Theorem 1 noise-curvature U-curve
├── eval_libero_wildcam.py      # LIBERO-Pro + WildCam + GUI-to-Robot Scaling Law runner
└── run_franka_real.py          # Real Franka Panda CLI
tests/
└── test_wiggle2click.py        # Full pytest verification suite
```

---

## 1. Quickstart (Local Laptop Verification)

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"

# Run full unit & integration test suite
.venv/bin/pytest

# Run all 3 end-to-end local demos (Pick-and-Place + SVD Rejection, 35-deg Camera Kick, Taped Spoon)
.venv/bin/python scripts/run_demo.py

# Verify Theorem 1 U-Curve (Forward vs Central Difference) -> outputs/theorem1_ucurve.png
.venv/bin/python scripts/verify_theorem1_ucurve.py
```

---

## 2. 8$\times$H100 Evaluation: LIBERO-Pro + WildCam + GUI-to-Robot Scaling Law

```bash
pip install -e ".[vlm,cotracker,sim]"

# Serve any pure Computer-Use / open VLM locally via vLLM (e.g. UI-TARS or Qwen2.5-VL / Qwen3-VL)
vllm serve ByteDance-Seed/UI-TARS-1.5-7B --port 8000 --tensor-parallel-size 2

# Zero-shot evaluation under WildCam uncalibrated random viewpoints & mid-episode camera kicks
python scripts/eval_libero_wildcam.py \
  --suite libero_spatial \
  --model ByteDance-Seed/UI-TARS-1.5-7B \
  --vlm-base-url http://localhost:8000/v1 \
  --wildcam-random-view \
  --wildcam-camera-kick \
  --tracker cotracker3
```

---

## 3. 8$\times$H100 RL Extension: Click-Space GRPO vs. 3D-Pose GRPO (PEAR)

```bash
pip install -e ".[rl,sim]"

# Smoke test on CPU (no PyTorch needed)
.venv/bin/python -m wiggle2click.rl.grpo_train --action-space click --dry-run

# Launch controlled GRPO comparison on 8xH100 (ONLY --action-space changes!)
accelerate launch --num_processes 8 -m wiggle2click.rl.grpo_train \
  --action-space click --model Qwen/Qwen2.5-VL-7B-Instruct --output-dir runs/click_grpo

accelerate launch --num_processes 8 -m wiggle2click.rl.grpo_train \
  --action-space pose3d --model Qwen/Qwen2.5-VL-7B-Instruct --output-dir runs/pose3d_grpo
```

---

## 4. Real Franka Panda Deployment (Dual Uncalibrated USB RGB Cameras)

```bash
# Safety dry-run check first
python scripts/run_franka_real.py --backend dry_run --instruction "Pick up the red mug"

# Live Franka Panda via Deoxys (soft Cartesian impedance, zero hand-eye calibration!)
python scripts/run_franka_real.py \
  --backend deoxys --cam1 0 --cam2 2 --tracker cotracker3 --mode fingertips \
  --model Qwen/Qwen2.5-VL-7B-Instruct --vlm-base-url http://<H100_IP>:8000/v1 \
  --instruction "Pick up the red block and place it on the blue coaster"

# Unknown Taped-Spoon Tool-Use Demo (zero URDF, 0.2s wrist-twist tool tip discovery)
python scripts/run_franka_real.py \
  --backend deoxys --cam1 0 --cam2 2 --tracker cotracker3 --mode tool_tip --dof 3 \
  --instruction "Push the block into the blue circle using the taped spoon"
```
