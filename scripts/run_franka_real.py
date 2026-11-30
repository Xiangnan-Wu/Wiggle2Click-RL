"""Real-World Franka Panda CLI for Wiggle-to-Click (Zero Calibration, Dual Uncalibrated USB RGB).

Usage examples:
  # 1. Dry-run safety check (no motor commands):
  python scripts/run_franka_real.py --backend dry_run --instruction "Pick up the red mug"

  # 2. Live Franka Panda via Deoxys + local vLLM Qwen2.5-VL / UI-TARS:
  python scripts/run_franka_real.py \
      --backend deoxys \
      --cam1 0 --cam2 2 \
      --tracker cotracker3 \
      --mode fingertips \
      --model Qwen/Qwen2.5-VL-7B-Instruct \
      --vlm-base-url http://<H100_SERVER_IP>:8000/v1 \
      --instruction "Pick up the red block and place it in the blue bowl"

  # 3. Taped-Spoon Unknown Tool Demo (zero URDF, 0.2s wrist-twist tool discovery!):
  python scripts/run_franka_real.py \
      --backend deoxys --cam1 0 --cam2 2 --mode tool_tip --dof 3 \
      --instruction "Push the green cube into the target circle using the taped spoon"
"""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.envs.franka_env import FrankaConfig, FrankaRealEnv
from wiggle2click.geometry import ProbeConfig
from wiggle2click.servo import BroydenServoConfig
from wiggle2click.tracker import CoTracker3OnlineTracker, LucasKanadeTracker
from wiggle2click.vlm import AnthropicGUIAgent, OpenAICompatibleGUIAgent, render_cursor_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Franka Panda Wiggle-to-Click Runner")
    parser.add_argument("--backend", choices=["deoxys", "polymetis", "dry_run"], default="dry_run")
    parser.add_argument("--deoxys-config", default="charmander.yml")
    parser.add_argument("--polymetis-ip", default="localhost")
    parser.add_argument("--cam1", type=int, default=0, help="OpenCV device index for uncalibrated View 1")
    parser.add_argument("--cam2", type=int, default=2, help="OpenCV device index for uncalibrated View 2")
    parser.add_argument("--mode", choices=["fingertips", "tool_tip"], default="fingertips")
    parser.add_argument("--dof", type=int, choices=[3, 4, 6], default=4)
    parser.add_argument("--probe-delta-cm", type=float, default=1.5, help="Optimal micro-probe step (Theorem 1)")
    parser.add_argument("--tracker", choices=["lk", "cotracker3"], default="lk")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--vlm-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--save-dir", default="outputs/franka_runs")
    args = parser.parse_args()

    franka_cfg = FrankaConfig(
        backend=args.backend,
        deoxys_config_path=args.deoxys_config,
        polymetis_ip=args.polymetis_ip,
        cam1_id=args.cam1,
        cam2_id=args.cam2,
    )
    env = FrankaRealEnv(franka_cfg)

    try:
        if args.backend == "dry_run":
            print("[Dry-Run] FrankaRealEnv initialized safely with no motor output.")
            batch = env.read_cameras()
            print(f"[Dry-Run] Camera shapes: view1={batch.view1.shape}, view2={batch.view2.shape}")
            return

        if args.provider == "anthropic":
            vlm = AnthropicGUIAgent(model=args.model, api_key=args.api_key)
        else:
            vlm = OpenAICompatibleGUIAgent(model=args.model, base_url=args.vlm_base_url, api_key=args.api_key)

        tracker = CoTracker3OnlineTracker() if args.tracker == "cotracker3" else LucasKanadeTracker()
        agent = WiggleToClickAgent(
            vlm=vlm,
            tracker=tracker,
            config=WiggleToClickConfig(
                dof=args.dof,
                mode=args.mode,
                max_vlm_turns=args.max_turns,
                probe=ProbeConfig(delta_trans=args.probe_delta_cm / 100.0, method="central"),
                servo=BroydenServoConfig(
                    max_step_trans=0.035,
                    reprobe_residual_thresh=0.45,
                    reprobe_streak_thresh=2,
                ),
            ),
        )

        print(f"Running Wiggle-to-Click on Franka ({args.backend}) | Task: {args.instruction}")
        log = agent.run_episode(env, args.instruction)

        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if agent.state is not None:
            snap = render_cursor_overlay(env.read_cameras(), agent.state)
            Image.fromarray(snap).save(out_dir / "final_frame.png")

        print(f"Completed in {log.turns} VLM turns | {log.total_servo_steps} servo steps | "
              f"{log.total_reprobes} auto re-probes | {log.epipolar_rejections} epipolar rejections.")
        for line in log.history:
            print("  ", line)
    finally:
        env.close()


if __name__ == "__main__":
    main()
