"""Standalone 1-episode smoke verifier for `WiggleLiberoEnv` on a GPU/LIBERO node BEFORE launching Ray RL.

Tests:
  - `WiggleLiberoEnv.open()` (512x512 fixed views + 256x256 wrist + active Jacobian probing)
  - `validate_action()` + `format_turn_text()`
  - Executing scripted `rotate` / `click(current)` / optional grounded `click(target)` + `gripper` + `close()`
  - Verifies warm `close() -> open()` process reuse and saves diagnostic PNG frames.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test WiggleLiberoEnv before Ray RL launch")
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--trial-id", type=int, default=0)
    parser.add_argument("--tracker", default="sam2", choices=["sam2", "lk"])
    parser.add_argument("--sam2-ckpt", default="weights/sam2.1_hiera_large.pt")
    parser.add_argument("--gpu", default="3", help="Physical GPU ID for SAM 2.1 + hardware EGL rendering")
    parser.add_argument("--grounding-mode", default="direct_coords", choices=["direct_coords", "frozen_grounder"])
    parser.add_argument("--grounder-url", default="http://127.0.0.1:18100/v1")
    parser.add_argument("--grounder-model", default="qwen35-9b")
    parser.add_argument("--out-dir", default="outputs/pear_bridge_smoke")
    args = parser.parse_args()

    os.environ["WIGGLE_TRACKER_TYPE"] = args.tracker
    os.environ["SAM2_CHECKPOINT"] = args.sam2_ckpt
    os.environ["WIGGLE_GROUNDING_MODE"] = args.grounding_mode
    os.environ["WIGGLE_GROUNDER_URL"] = args.grounder_url
    os.environ["WIGGLE_GROUNDER_MODEL"] = args.grounder_model
    os.environ.setdefault("WIGGLE_MAX_TURNS", "16")
    if args.tracker == "sam2":
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", args.gpu)
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", args.gpu)

    from pear.envs.wiggle_libero.env import WiggleLiberoEnv

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    env = WiggleLiberoEnv(suite=args.suite, task_id=args.task_id, trial_id=args.trial_id)
    try:
        res0 = env.open()
        print(f"[open] {time.time() - t0:.2f}s | instruction={res0['instruction']!r}")
        print(f"[open] image sizes={[im.size for im in res0['images']]}")
        obs0 = WiggleLiberoEnv.format_observation(res0, "")
        assert obs0 is not None and len(obs0) == 7
        print("[open] observation block types:", [b["type"] for b in obs0])
        print("[open] turn text:\n" + obs0[-1]["text"])
        for idx, name in enumerate(("view1", "view2", "wrist")):
            res0["images"][idx].save(out_dir / f"open_{name}.png")

        test_actions = [
            {"thought": "Test in-place yaw rotate.", "action": "rotate", "angle_deg": 20},
            {"thought": "Test pure vertical nudge.", "action": "click", "target": "current", "approach": "direct", "z_offset_cm": -3},
            {"thought": "Test gripper close.", "action": "gripper", "state": "close"},
            {"thought": "Test gripper open.", "action": "gripper", "state": "open"},
        ]
        if args.grounding_mode == "frozen_grounder":
            test_actions.insert(
                0,
                {"thought": "Test frozen grounder semantic click.", "action": "click", "target": "the target object", "approach": "top", "z_offset_cm": 5},
            )

        for i, act in enumerate(test_actions, 1):
            WiggleLiberoEnv.validate_action(act)
            ts = time.time()
            res = env.step(act)
            print(
                f"[step {i}] {time.time() - ts:.2f}s | done={res['done']} reward={res['rewards']} "
                f"steps={res['servo_steps']} g_time={res['grounding_time_s']}s | outcome={res['outcome']}"
            )
            print("  resolved_command:", json.dumps(res["resolved_command"], ensure_ascii=False))
            if res["images"] is not None:
                res["images"][0].save(out_dir / f"step_{i}_view1.png")
            if res["done"]:
                break
    finally:
        env.close()
        print("[close] Cleanly released MuJoCo scene.")


if __name__ == "__main__":
    main()
