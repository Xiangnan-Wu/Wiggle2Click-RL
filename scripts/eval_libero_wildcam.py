"""Evaluate Wiggle-to-Click on LIBERO / LIBERO-Pro + WildCam (Random View & Camera Kick).

Designed for 8xH100 batch evaluation of pure Computer-Use / open VLM models served via vLLM:
  # 1. Serve a pure GUI / VLM model locally on 8xH100:
  vllm serve ByteDance-Seed/UI-TARS-1.5-7B --port 8000 --tensor-parallel-size 2

  # 2. Run zero-shot LIBERO + WildCam evaluation:
  python scripts/eval_libero_wildcam.py \
      --suite libero_spatial \
      --model ByteDance-Seed/UI-TARS-1.5-7B \
      --vlm-base-url http://localhost:8000/v1 \
      --wildcam-random-view \
      --tracker cotracker3 \
      --output results/libero_spatial_uitars7b.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import numpy as np

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.envs.libero_env import LiberoEnvAdapter, WildCamConfig, WildCamWrapper
from wiggle2click.tracker import CoTracker3OnlineTracker, LucasKanadeTracker
from wiggle2click.vlm import AnthropicGUIAgent, OpenAICompatibleGUIAgent


def build_libero_task_env(suite_name: str, task_id: int, layout: str):
    """Instantiate a LIBERO OffScreenRenderEnv (requires `libero` installed on sim workstation)."""
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    bench_dict = benchmark.get_benchmark_dict()
    suite = bench_dict[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file

    cam_names = ["agentview", "sideview"] if layout == "dual_fixed" else ["agentview", "robot0_eye_in_hand"]
    env_args = {
        "bddl_file_name": str(bddl_file),
        "camera_names": cam_names,
        "camera_heights": 256,
        "camera_widths": 256,
    }
    raw_env = OffScreenRenderEnv(**env_args)
    raw_env.seed(task_id)
    init_states = suite.get_task_init_states(task_id)
    return raw_env, task.language, init_states


def main() -> None:
    parser = argparse.ArgumentParser(description="LIBERO-Pro + WildCam Wiggle-to-Click Evaluator")
    parser.add_argument("--suite", default="libero_spatial", help="LIBERO suite name")
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--trials-per-task", type=int, default=5)
    parser.add_argument("--layout", choices=["dual_fixed", "fixed_wrist"], default="dual_fixed")
    parser.add_argument("--provider", choices=["openai", "anthropic"], default="openai")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--vlm-base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--tracker", choices=["lk", "cotracker3"], default="cotracker3")
    parser.add_argument("--wildcam-random-view", action="store_true")
    parser.add_argument("--wildcam-camera-kick", action="store_true")
    parser.add_argument("--kick-yaw-deg", type=float, default=30.0)
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--output", default="results/libero_eval.json")
    args = parser.parse_args()

    if args.provider == "anthropic":
        vlm = AnthropicGUIAgent(model=args.model, api_key=args.api_key)
    else:
        vlm = OpenAICompatibleGUIAgent(model=args.model, base_url=args.vlm_base_url, api_key=args.api_key)

    records = []
    for task_id in args.task_ids:
        raw_env, instruction, init_states = build_libero_task_env(args.suite, task_id, args.layout)
        adapter = LiberoEnvAdapter(raw_env, layout=args.layout)
        env = WildCamWrapper(
            adapter,
            WildCamConfig(
                randomize_view_on_reset=args.wildcam_random_view,
                enable_camera_kick=args.wildcam_camera_kick,
                kick_yaw_deg=args.kick_yaw_deg,
                seed=task_id,
            ),
        )

        for trial in range(args.trials_per_task):
            t0 = time.time()
            env.reset()
            if len(init_states) > 0:
                raw_env.set_init_state(init_states[trial % len(init_states)])

            tracker = CoTracker3OnlineTracker() if args.tracker == "cotracker3" else LucasKanadeTracker()
            agent = WiggleToClickAgent(
                vlm=vlm,
                tracker=tracker,
                config=WiggleToClickConfig(dof=4, mode="fingertips", max_vlm_turns=args.max_turns),
            )
            log = agent.run_episode(env, instruction)
            success = env.is_success()
            elapsed = time.time() - t0
            rec = {
                "task_id": task_id,
                "trial": trial,
                "instruction": instruction,
                "success": success,
                "turns": log.turns,
                "servo_steps": log.total_servo_steps,
                "reprobes": log.total_reprobes,
                "epipolar_rejections": log.epipolar_rejections,
                "elapsed_s": round(elapsed, 2),
            }
            records.append(rec)
            print(f"[Task {task_id:02d} Trial {trial}] success={success} turns={log.turns} "
                  f"reprobes={log.total_reprobes} epi_rej={log.epipolar_rejections} ({elapsed:.1f}s)")
        env.close()

    sr = float(np.mean([r["success"] for r in records])) if records else 0.0
    summary = {
        "suite": args.suite,
        "model": args.model,
        "layout": args.layout,
        "wildcam_random_view": args.wildcam_random_view,
        "wildcam_camera_kick": args.wildcam_camera_kick,
        "success_rate": sr,
        "num_episodes": len(records),
        "episodes": records,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\nOverall Success Rate: {sr * 100:.1f}% ({len(records)} episodes) -> {out_path}")


if __name__ == "__main__":
    main()
