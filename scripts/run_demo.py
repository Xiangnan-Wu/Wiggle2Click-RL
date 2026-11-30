"""End-to-end local verification demo (zero GPU / zero calibration / zero training!).

Demonstrates all 4 core claims of Wiggle-to-Click right on a laptop:
  1. Zero-Calib 4-DoF Pick-and-Place using 0.2s Optical-Flow Self-Discovery + Broyden Servo
  2. Zero-Calib SVD Epipolar Hallucination Rejection BEFORE moving a single millimeter
  3. Live Mid-Episode 35-deg Camera Kick -> Residual Detection -> Automatic 0.4s Re-Probe Recovery
  4. Unknown Taped-Spoon (14 cm off-axis tool, zero URDF) Wrist-Twist Self-Discovery & Control

Saves visual snapshots to `outputs/`.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.discovery import self_discover_fingertips, self_discover_tool_tip
from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.servo import BroydenServoConfig
from wiggle2click.tracker import GroundTruthNoisyTracker, LucasKanadeTracker
from wiggle2click.vlm import ScriptedNoisyGUIAgent, render_cursor_overlay


def demo_1_zero_calib_pick_and_place(out_dir: Path) -> None:
    print("\n=== Demo 1: Zero-Calib 4-DoF Pick-and-Place (Optical-Flow Self-Discovery + Broyden) ===")
    env = SyntheticTabletopEnv(TabletopConfig(seed=7))
    env.reset(
        ee_pos=np.array([-0.14, -0.12, 0.25]),
        ee_yaw=np.deg2rad(-15.0),
        obj_pos=np.array([0.11, 0.09, 0.025]),
        obj_yaw=np.deg2rad(40.0),
        goal_pos=np.array([-0.13, 0.13, 0.025]),
        randomize_cameras=True,  # Completely unknown random cameras!
    )

    # Verify 0.2s optical-flow self-discovery accuracy vs true fingertip pixels
    k1, k2, _ = self_discover_fingertips(env)
    true_px, _ = env.get_true_tracked_pixels("fingertips")
    true_k1 = true_px[:4].reshape(2, 2)
    true_k2 = true_px[4:8].reshape(2, 2)
    # Match left/right order
    err1 = min(np.linalg.norm(k1 - true_k1), np.linalg.norm(k1[::-1] - true_k1)) / np.sqrt(2)
    err2 = min(np.linalg.norm(k2 - true_k2), np.linalg.norm(k2[::-1] - true_k2)) / np.sqrt(2)
    print(f"  [Self-Discovery] 0.2s gripper-twitch optical flow error: View1={err1:.2f}px, View2={err2:.2f}px")

    grasp_pts = list(env.object_grasp_points_3d(half_width=0.042))
    script = [
        # First deliberately inject a cross-view hallucination (View 2 off by +75px) -> SVD MUST reject it!
        {
            "action": "click",
            "target_3d": env.obj_pos + np.array([0, 0, 0.06]),
            "hallucinate_v2_offset_px": [75.0, -55.0],
            "thought": "Deliberate hallucinated cross-view click (should be rejected before moving!).",
        },
        # Now valid 4-DoF pinch with camera-agnostic overhead hover (via J[:, 2])
        {"action": "pinch", "grasp_points_3d": grasp_pts, "approach": "top", "thought": "4-DoF pinch red block."},
        {"action": "gripper", "state": "close"},
        {"action": "click", "target_3d": env.goal_pos + np.array([0.0, 0.0, 0.12]), "thought": "Lift over blue goal."},
        {"action": "click", "target_3d": env.goal_pos + np.array([0.0, 0.0, 0.01]), "thought": "Lower onto blue goal."},
        {"action": "gripper", "state": "open"},
        {"action": "done"},
    ]

    vlm = ScriptedNoisyGUIAgent(env, script, click_noise_px=0.5, seed=7)
    tracker = LucasKanadeTracker()
    agent = WiggleToClickAgent(
        vlm=vlm,
        tracker=tracker,
        config=WiggleToClickConfig(dof=4, mode="fingertips", tau_epi=0.25),
    )

    log = agent.run_episode(env, "Pick up the red block and place it on the blue coaster.")
    final_dist_mm = float(np.linalg.norm(env.obj_pos[:2] - env.goal_pos[:2]) * 1000.0)
    print(f"  [SVD Epipolar]   Rejected hallucinated cross-view clicks: {log.epipolar_rejections}")
    print(f"  [Result]         Success={env.is_success()} | Final placement error={final_dist_mm:.1f} mm | Servo steps={log.total_servo_steps}")

    # Save cursor-annotated dual-view snapshot
    snap = render_cursor_overlay(env.read_cameras(), agent.state)  # type: ignore[arg-type]
    Image.fromarray(snap).save(out_dir / "demo1_pick_and_place_final.png")


def demo_2_mid_episode_camera_kick(out_dir: Path) -> None:
    print("\n=== Demo 2: Live Mid-Episode 35-deg Camera Kick -> Auto Re-Probe Recovery ===")
    # Kick Camera 1 by +35 deg yaw & +8 deg pitch right at step 12 (mid-reach!)
    env = SyntheticTabletopEnv(
        TabletopConfig(seed=11, scheduled_camera_kick=(12, 1, 35.0, 8.0))
    )
    env.reset(ee_pos=np.array([-0.18, -0.14, 0.28]), obj_pos=np.array([0.14, 0.12, 0.06]))
    target_3d = env.obj_pos.copy()

    # After camera kick, re-click using the new camera image (just like a live VLM turn)
    script = [
        {"action": "click", "target_3d": target_3d, "thought": "Reach target (camera will be kicked mid-motion!)."},
        {"action": "click", "target_3d": target_3d, "thought": "Refine click in kicked view."},
        {"action": "done"},
    ]
    vlm = ScriptedNoisyGUIAgent(env, script, click_noise_px=0.4, seed=11)
    tracker = GroundTruthNoisyTracker(env, mode="tcp", sigma_pix=0.35, seed=11)
    agent = WiggleToClickAgent(
        vlm=vlm,
        tracker=tracker,
        config=WiggleToClickConfig(
            dof=3,
            mode="tcp",
            enable_self_discovery=False,
            servo=BroydenServoConfig(reprobe_residual_thresh=0.42, reprobe_streak_thresh=2),
        ),
    )

    log = agent.run_episode(env, "Touch the red block despite a 35-deg mid-episode camera kick.")
    err_mm = float(np.linalg.norm(env.ee_pos - target_3d) * 1000.0)
    print(f"  [Camera Kick]    Kicked={env.kicked} | Auto re-probes triggered={log.total_reprobes}")
    print(f"  [Recovery]       Final 3D reaching error={err_mm:.2f} mm | Total servo steps={log.total_servo_steps}")

    snap = render_cursor_overlay(env.read_cameras(), agent.state)  # type: ignore[arg-type]
    Image.fromarray(snap).save(out_dir / "demo2_camera_kick_recovered.png")


def demo_3_taped_spoon_unknown_tool(out_dir: Path) -> None:
    print("\n=== Demo 3: Unknown Taped-Spoon (14cm Off-Axis Tool, Zero URDF) ===")
    # Tape an unknown 14 cm crooked spoon onto the Franka gripper!
    env = SyntheticTabletopEnv(
        TabletopConfig(seed=21, tool_offset_local=(0.11, 0.08, -0.04))
    )
    env.reset(ee_pos=np.array([-0.10, -0.10, 0.24]), obj_pos=np.array([0.12, 0.10, 0.05]))

    tip1, tip2, _ = self_discover_tool_tip(env, dof=4)
    true_tip_px, _ = env.get_true_tracked_pixels("tool_tip")
    d1 = float(np.linalg.norm(tip1[0] - true_tip_px[0:2]))
    d2 = float(np.linalg.norm(tip2[0] - true_tip_px[2:4]))
    print(f"  [Tool Discovery] 0.2s wrist-twist spoon-tip error: View1={d1:.2f}px, View2={d2:.2f}px")

    target_3d = env.obj_pos.copy()
    script = [
        {"action": "click", "target_3d": target_3d, "thought": "Move unknown spoon tip onto red block."},
        {"action": "done"},
    ]
    vlm = ScriptedNoisyGUIAgent(env, script, click_noise_px=0.3, seed=21)
    tracker = LucasKanadeTracker()
    agent = WiggleToClickAgent(
        vlm=vlm,
        tracker=tracker,
        config=WiggleToClickConfig(dof=3, mode="tool_tip"),
    )

    log = agent.run_episode(env, "Touch the red block using the tip of the taped-on spoon.")
    spoon_tip_err_mm = float(np.linalg.norm(env.tool_tip_position_3d() - target_3d) * 1000.0)
    print(f"  [Tool Control]   Final spoon-tip 3D error={spoon_tip_err_mm:.2f} mm | Steps={log.total_servo_steps}")

    snap = render_cursor_overlay(env.read_cameras(), agent.state)  # type: ignore[arg-type]
    Image.fromarray(snap).save(out_dir / "demo3_taped_spoon_final.png")


def main() -> None:
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)
    demo_1_zero_calib_pick_and_place(out_dir)
    demo_2_mid_episode_camera_kick(out_dir)
    demo_3_taped_spoon_unknown_tool(out_dir)
    print(f"\nSaved visual snapshots to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
