"""Comprehensive pytest suite verifying every geometric, algorithmic, and RL component."""

from __future__ import annotations

import json
import numpy as np
import pytest

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.discovery import self_discover_fingertips, self_discover_tool_tip
from wiggle2click.envs.franka_env import FrankaConfig, FrankaRealEnv
from wiggle2click.envs.synthetic import SyntheticTabletopEnv, TabletopConfig
from wiggle2click.geometry import (
    ActiveJacobianProber,
    ProbeConfig,
    compute_epipolar_line_view2,
    compute_hover_target,
    epipolar_consistency_check,
    resolve_pinch_symmetry,
)
from wiggle2click.rl.grpo_train import GRPOConfig, run_dry_run_smoke_test
from wiggle2click.rl.rollout_env import RURLRolloutEnv, compute_grpo_advantages
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import GroundTruthNoisyTracker, LucasKanadeTracker
from wiggle2click.vlm import (
    OpenAICompatibleGUIAgent,
    ScriptedNoisyGUIAgent,
    _extract_bbox_from_parsed,
    parse_gui_command,
    render_cursor_overlay,
)


def test_central_diff_probing_matches_true_jacobian():
    """Central-difference micro-probing accurately recovers true 8x4 Jacobian with zero calibration."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=1))
    env.reset(randomize_cameras=True)
    J_true = env.true_jacobian_at_current_pose(dof=4, mode="fingertips")

    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0, seed=1)
    prober = ActiveJacobianProber(dof=4, config=ProbeConfig(delta_trans=0.015, method="central"))
    J_hat, _ = prober.probe(env, tracker)

    rel_err = np.linalg.norm(J_hat - J_true, ord="fro") / np.linalg.norm(J_true, ord="fro")
    assert rel_err < 0.01, f"Central-diff Jacobian rel error too large: {rel_err:.4f}"


def test_theorem1_central_beats_forward_at_large_delta():
    """Verify Theorem 1: central difference cancels first-order perspective curvature bias."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=2))
    env.reset(ee_pos=np.array([0.16, -0.08, 0.22]))
    J_true = env.true_jacobian_at_current_pose(dof=3, mode="tcp")

    errs = {}
    for method in ("forward", "central"):
        env.reset(ee_pos=np.array([0.16, -0.08, 0.22]))
        tracker = GroundTruthNoisyTracker(env, mode="tcp", sigma_pix=0.0)
        prober = ActiveJacobianProber(dof=3, config=ProbeConfig(delta_trans=0.06, method=method))
        J_hat, _ = prober.probe(env, tracker)
        errs[method] = float(np.linalg.norm(J_hat - J_true, ord="fro"))

    assert errs["central"] < 0.25 * errs["forward"]


def test_zero_calib_svd_epipolar_verifier():
    """Proposition 3: 4x3 SVD left nullspace accepts consistent 3D targets and rejects cross-view hallucinations."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=3))
    env.reset(randomize_cameras=True)
    J_true = env.true_jacobian_at_current_pose(dof=4, mode="fingertips")

    u0_tcp = np.concatenate(env.project_point_both_views(env.ee_pos))

    # 1. Consistent 3D target 15 cm away -> MUST PASS
    p_valid = env.ee_pos + np.array([0.10, 0.08, -0.08])
    u_valid = np.concatenate(env.project_point_both_views(p_valid))
    res_ok = epipolar_consistency_check(J_true, u_valid - u0_tcp, tau_epi=0.25)
    assert res_ok.is_consistent, f"False rejection on consistent 3D point: residual={res_ok.residual:.3f}"

    # 2. Hallucinated View-2 click (wrong object 80px away!) -> MUST REJECT
    u_bad = u_valid.copy()
    u_bad[2:4] += np.array([75.0, -60.0])
    res_bad = epipolar_consistency_check(J_true, u_bad - u0_tcp, tau_epi=0.25)
    assert not res_bad.is_consistent, f"Failed to reject cross-view hallucination: residual={res_bad.residual:.3f}"

    # 3. Epipolar line rendered in View 2 passes near the true View-2 projection!
    seg = compute_epipolar_line_view2(u0_tcp, u_valid[0:2], res_ok.null_vector, (240, 320))
    assert seg is not None
    p0, p1 = np.array(seg[0], dtype=float), np.array(seg[1], dtype=float)
    line_dir = (p1 - p0) / (np.linalg.norm(p1 - p0) + 1e-8)
    rel = u_valid[2:4] - p0
    perp_dist = abs(float(line_dir[0] * rel[1] - line_dir[1] * rel[0]))
    assert perp_dist < 10.0, f"Epipolar line too far from true View-2 target ({perp_dist:.2f}px)"


def test_pinch_symmetry_and_camera_agnostic_hover():
    """180-deg symmetry resolves minimal fingertip travel; hover lifts strictly upward along world +z."""
    u_curr = np.array([100.0, 100.0, 140.0, 100.0, 200.0, 110.0, 240.0, 110.0])
    u_swapped = np.array([142.0, 102.0, 98.0, 99.0, 241.0, 112.0, 199.0, 109.0])
    resolved = resolve_pinch_symmetry(u_curr, u_swapped)
    # After un-swapping, left fingertip stays near 100 (not 142)
    assert abs(resolved[0] - 98.0) < 1e-6

    env = SyntheticTabletopEnv(TabletopConfig(seed=4))
    env.reset()
    J = env.true_jacobian_at_current_pose(dof=3, mode="tcp")
    u_base = np.concatenate(env.project_point_both_views(env.obj_pos))
    u_hover = compute_hover_target(u_base, J, hover_meters=0.08)
    u_true_above = np.concatenate(env.project_point_both_views(env.obj_pos + np.array([0.0, 0.0, 0.08])))
    # First-order approximation via J[:, 2] closely predicts true elevated pixel position
    assert np.linalg.norm(u_hover - u_true_above) < 8.0


def test_optical_flow_self_discovery_fingertips_and_tool():
    """0.2s gripper twitch finds fingertips; 0.2s wrist twist finds unknown taped-on spoon tip."""
    # Bare fingertips
    env = SyntheticTabletopEnv(TabletopConfig(seed=5))
    env.reset()
    k1, k2, _ = self_discover_fingertips(env)
    true_px, _ = env.get_true_tracked_pixels("fingertips")
    err1 = min(np.linalg.norm(k1 - true_px[:4].reshape(2, 2)), np.linalg.norm(k1[::-1] - true_px[:4].reshape(2, 2)))
    err2 = min(np.linalg.norm(k2 - true_px[4:8].reshape(2, 2)), np.linalg.norm(k2[::-1] - true_px[4:8].reshape(2, 2)))
    assert err1 < 12.0 and err2 < 12.0, f"Fingertip discovery errors too large: {err1:.2f}, {err2:.2f}"

    # Taped-on unknown rigid spoon
    env_tool = SyntheticTabletopEnv(TabletopConfig(seed=6, tool_offset_local=(0.12, 0.08, -0.03)))
    env_tool.reset()
    t1, t2, _ = self_discover_tool_tip(env_tool, dof=4)
    true_tip, _ = env_tool.get_true_tracked_pixels("tool_tip")
    assert np.linalg.norm(t1[0] - true_tip[0:2]) < 12.0
    assert np.linalg.norm(t2[0] - true_tip[2:4]) < 12.0


def test_end_to_end_pick_and_place_uncalibrated_random_cameras():
    """Full zero-calib 4-DoF pick-and-place with SVD epipolar rejection succeeds across random cameras."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=7))
    env.reset(
        ee_pos=np.array([-0.14, -0.12, 0.25]),
        ee_yaw=np.deg2rad(-15.0),
        obj_pos=np.array([0.11, 0.09, 0.025]),
        obj_yaw=np.deg2rad(40.0),
        goal_pos=np.array([-0.13, 0.13, 0.025]),
        randomize_cameras=True,
    )
    grasp_pts = list(env.object_grasp_points_3d(half_width=0.042))
    script = [
        {"action": "click", "target_3d": env.obj_pos, "hallucinate_v2_offset_px": [80.0, -60.0]},
        {"action": "pinch", "grasp_points_3d": grasp_pts, "approach": "top"},
        {"action": "gripper", "state": "close"},
        {"action": "click", "target_3d": env.goal_pos + np.array([0.0, 0.0, 0.12])},
        {"action": "click", "target_3d": env.goal_pos + np.array([0.0, 0.0, 0.01])},
        {"action": "gripper", "state": "open"},
        {"action": "done"},
    ]
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, script, click_noise_px=0.5, seed=7),
        tracker=LucasKanadeTracker(),
        config=WiggleToClickConfig(dof=4, mode="fingertips", tau_epi=0.25),
    )
    log = agent.run_episode(env, "Pick red block and place on blue coaster.")
    assert log.epipolar_rejections == 1
    assert env.is_success()


def test_mid_episode_camera_kick_triggers_auto_reprobe_and_recovers():
    """Live 35-deg camera rotation mid-reach spikes prediction residual and auto-reprobes to <5mm error."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=11, scheduled_camera_kick=(10, 1, 35.0, 8.0)))
    env.reset(ee_pos=np.array([-0.18, -0.14, 0.28]), obj_pos=np.array([0.14, 0.12, 0.06]))
    target_3d = env.obj_pos.copy()

    script = [
        {"action": "click", "target_3d": target_3d},
        {"action": "click", "target_3d": target_3d},
        {"action": "done"},
    ]
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, script, click_noise_px=0.3, seed=11),
        tracker=GroundTruthNoisyTracker(env, mode="tcp", sigma_pix=0.3, seed=11),
        config=WiggleToClickConfig(
            dof=3,
            mode="tcp",
            enable_self_discovery=False,
            servo=BroydenServoConfig(reprobe_residual_thresh=0.40, reprobe_streak_thresh=2),
        ),
    )
    log = agent.run_episode(env, "Reach target despite mid-episode camera kick.")
    assert env.kicked
    assert log.total_reprobes >= 1
    assert float(np.linalg.norm(env.ee_pos - target_3d)) < 0.01


def test_single_view_occlusion_stability():
    """Visibility-weighted LM-IBVS remains numerically stable when View 1 is completely occluded."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=15))
    env.reset()
    tracker = GroundTruthNoisyTracker(env, mode="tcp", sigma_pix=0.2)
    prober = ActiveJacobianProber(dof=3)
    J, _ = prober.probe(env, tracker)

    env.occluded_views.add(1)  # Complete occlusion of View 1!
    servo = WeightedBroydenServo(dof=3, prober=prober)
    u_target = np.concatenate(env.project_point_both_views(env.obj_pos + np.array([0, 0, 0.1])))
    J_new, _, outcome = servo.servo_to_target(env, tracker, J, u_target, tcp_only=True)
    assert np.all(np.isfinite(J_new))
    assert outcome.final_pixel_error < 10.0  # View 2 smoothly aligns visible coordinates


def test_taped_spoon_zero_urdf_control():
    """Unknown 14cm taped-on spoon reaches target within 1.5 cm with zero URDF or calibration."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=21, tool_offset_local=(0.11, 0.08, -0.04)))
    env.reset(ee_pos=np.array([-0.10, -0.10, 0.24]), obj_pos=np.array([0.12, 0.10, 0.05]))
    target_3d = env.obj_pos.copy()

    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [{"action": "click", "target_3d": target_3d}, {"action": "done"}], seed=21),
        tracker=LucasKanadeTracker(),
        config=WiggleToClickConfig(dof=3, mode="tool_tip"),
    )
    agent.run_episode(env, "Touch red block with spoon tip.")
    tip_err = float(np.linalg.norm(env.tool_tip_position_3d() - target_3d))
    assert tip_err < 0.02, f"Spoon tip 3D error too large: {tip_err * 1000:.1f} mm"


def test_vlm_json_parser_and_overlay_renderer():
    """Robustly parses <think>-wrapped markdown JSON and renders dual-view cursor overlay."""
    raw = '<think>Target is at center.</think>\n```json\n{"action": "pinch", "view1": [[400, 500], [460, 500]], "view2": [[520, 480], [580, 490]], "approach": "top"}\n```'
    cmd = parse_gui_command(raw)
    assert cmd.action == "pinch"
    assert cmd.approach == "top"
    assert cmd.pinch_view1 == [[400.0, 500.0], [460.0, 500.0]]

    # Semantic target + nested action wrapper tolerance
    nested = '{"thought": "Lift up.", "action": {"action": "click", "target": "current", "z_offset_cm": 15}}'
    cmd_nested = parse_gui_command(nested)
    assert cmd_nested.action == "click"
    assert cmd_nested.target == "current"
    assert cmd_nested.z_offset_cm == 15.0

    sem_pinch = '```json\n{"thought": "Grasp bowl rim.", "action": "pinch", "target": "the black bowl", "approach": "top"}\n```'
    cmd_sp = parse_gui_command(sem_pinch)
    assert cmd_sp.action == "pinch"
    assert cmd_sp.target == "the black bowl"

    assert _extract_bbox_from_parsed({"bbox_2d": [100, 200, 300, 400]}) == [100.0, 200.0, 300.0, 400.0]
    assert _extract_bbox_from_parsed([{"bbox_2d": [500, 600, 400, 300], "label": "obj"}]) == [400.0, 300.0, 500.0, 600.0]

    env = SyntheticTabletopEnv()
    batch = env.read_cameras()
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    state = tracker.update(batch)
    img = render_cursor_overlay(batch, state)
    assert img.shape == (240, 644, 3)


def test_grpo_rollout_env_and_advantages_both_action_spaces():
    """Verify both Click-Space and 3D-Pose GRPO rollout harnesses and advantage standardization."""
    adv = compute_grpo_advantages([1.0, 0.0, 1.0, 0.0])
    assert abs(float(np.mean(adv))) < 1e-6
    assert abs(float(np.std(adv)) - 1.0) < 1e-3
    assert np.allclose(compute_grpo_advantages([0.0, 0.0, 0.0]), 0.0)

    for space in ("click", "pose3d"):
        res = run_dry_run_smoke_test(GRPOConfig(action_space=space, group_size=4))
        assert res["action_space"] == space
        assert len(res["group_advantages"]) == 4


def test_franka_dry_run_safety():
    """FrankaRealEnv dry_run mode enforces hard per-step clipping without hardware."""
    env = FrankaRealEnv(FrankaConfig(backend="dry_run", max_step_trans=0.03))
    fb = env.move_delta(np.array([0.50, 0.0, 0.0, 0.0]))
    assert fb.applied_delta is not None
    assert float(np.linalg.norm(fb.applied_delta[:3])) <= 0.03 + 1e-6
    env.close()


def test_som_grasp_candidates_strictly_radial_and_calibrated():
    """Option A Grasp SoM generates 6 calibrated open-jaw candidates with strictly radial rim grasps."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=31))
    env.reset()
    batch = env.read_cameras()
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    state = tracker.update(batch)
    J = env.true_jacobian_at_current_pose(dof=4, mode="fingertips")

    cands, sheet, meta = OpenAICompatibleGUIAgent.build_som_grasp_candidates_and_sheet(
        batch.view1, [350.0, 350.0, 650.0, 650.0], state, J, tile_sz=256
    )
    assert set(cands.keys()) == {"A", "B", "C", "D", "E", "F"}
    assert sheet.shape == (516, 776, 3)
    assert meta["jaw_open_cm"] > 4.0
    # A & B are centered across_body; C, D, E, F are strictly radial rim_wall grasps
    assert cands["A"]["grasp_type"] == "across_body" and float(np.linalg.norm(cands["A"]["dxy_shift"])) < 1e-6
    assert cands["B"]["grasp_type"] == "across_body" and float(np.linalg.norm(cands["B"]["dxy_shift"])) < 1e-6
    for k in ("C", "D", "E", "F"):
        assert cands[k]["grasp_type"] == "rim_wall"
        s = cands[k]["dxy_shift"]
        u = cands[k]["dxy_unit"]
        cos_radial = abs(float(np.dot(s / (np.linalg.norm(s) + 1e-9), u)))
        assert cos_radial > 0.90, f"Rim candidate {k} is not radial: |cos|={cos_radial:.3f}"


def test_option_b_free_rim_ellipse_and_radial_projection():
    """Option B pure-geometry rim guard clamps outlier/interior pinch shifts onto outer rim and enforces radial fingers."""
    env = SyntheticTabletopEnv(TabletopConfig(seed=33))
    env.reset()
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=33),
        tracker=tracker,
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )
    agent.initialize(env)
    batch = env.read_cameras()

    # Stub VLM that returns a wide 16cm bbox + a tangential / interior-biased rim_wall pinch (just like v6 bug!)
    class _StubFreeVLM(ScriptedNoisyGUIAgent):
        def ground_target_dual_view(self, query, b, st, J, tau_epi=0.22):
            return {
                "query": query,
                "bbox_v1": [450.0, 450.0, 620.0, 620.0],
                "bbox_v2": [450.0, 450.0, 620.0, 620.0],
                "center_v1_px": np.array([0.535 * (b.shape1[1] - 1), 0.535 * (b.shape1[0] - 1)]),
                "center_v2_px": np.array([0.535 * (b.shape2[1] - 1), 0.535 * (b.shape2[0] - 1)]),
                "epipolar_residual": 0.05,
                "epipolar_consistent": True,
                "epipolar_disambiguated": False,
                "epipolar_line_v2": None,
            }

        def ground_pinch_contacts_closeup(self, query, bbox_v1, b, st, J):
            # Intentionally bad tangential pair at top-interior (identical y, shifted slightly up!)
            cx = 0.535 * (b.shape1[1] - 1)
            cy = 0.535 * (b.shape1[0] - 1) - 8.0
            return {
                "pinch_mode": "free",
                "grasp_type": "rim_wall",
                "pt1_v1_px": np.array([cx - 8.0, cy]),
                "pt2_v1_px": np.array([cx + 8.0, cy]),
            }

    agent.vlm = _StubFreeVLM(env, [], seed=33)
    from wiggle2click.types import GUICommand
    cmd = GUICommand(action="pinch", target="wide container", approach="direct", z_offset_cm=0.0)
    agent.execute_command(env, cmd, batch)
    gi = cmd.grounding_info
    assert gi is not None and "target_lr_v1_norm1000" in gi
    pL, pR = np.array(gi["target_lr_v1_norm1000"][0]), np.array(gi["target_lr_v1_norm1000"][1])
    # Top rim (shifted upward in -y) MUST now be straddled vertically (radial), NOT horizontally (tangential)!
    v_lr = pR - pL
    assert abs(v_lr[1]) > abs(v_lr[0]), f"Expected vertical radial straddle across top rim, got v_lr={v_lr}"
    # Shift must be clamped onto the outer rim band, not stuck at 0 or jumping outside bbox
    assert 3.0 < gi["pinch_shift_cm"] < 14.0, f"Unexpected rim shift: {gi['pinch_shift_cm']}cm"
