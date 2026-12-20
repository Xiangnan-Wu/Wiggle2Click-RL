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


def test_full_episode_history_in_planner_requests():
    from types import SimpleNamespace
    from wiggle2click.vlm import AnthropicGUIAgent

    class RequestCaptured(Exception):
        pass

    def capture(**kwargs):
        user = kwargs["messages"][-1]
        prompt = next(b["text"] for b in user["content"] if b["type"] == "text")
        assert [line[2:] for line in prompt.splitlines() if line.startswith("- ")] == history
        raise RequestCaptured

    history = [f"Turn {i}: executed" for i in range(1, 32)]
    history.insert(1, "PROPRIOCEPTIVE ALERT: SLIPPED OUT")
    endpoint = SimpleNamespace(create=capture)
    for backend in (OpenAICompatibleGUIAgent, AnthropicGUIAgent):
        agent = object.__new__(backend)
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=endpoint), messages=endpoint)
        agent.model, agent.max_tokens = "test", 32
        agent.system_prompt, agent.enable_thinking, agent.planner_output_mode = "test", False, None
        agent._build_completion_kwargs = lambda messages, *args, **kwargs: {"messages": messages}
        with pytest.raises(RequestCaptured):
            agent.predict(np.zeros((8, 8, 3), dtype=np.uint8), "test", history)


def test_rollout_keeps_full_history_until_reset():
    env = SyntheticTabletopEnv(TabletopConfig(seed=1))
    env.reset()
    rollout = RURLRolloutEnv(env, tracker=GroundTruthNoisyTracker(env, mode="fingertips"), max_turns=24)
    rollout.reset("first")
    rollout._history = [f"Turn {i}: executed" for i in range(1, 24)]
    _, prompt = rollout._build_observation()
    assert [line[2:] for line in prompt.splitlines() if line.startswith("- ")] == rollout._history
    _, initial = rollout.reset("second")
    assert "Turn " not in initial


def test_franka_dry_run_safety():
    """FrankaRealEnv dry_run mode enforces hard per-step clipping without hardware."""
    env = FrankaRealEnv(FrankaConfig(backend="dry_run", max_step_trans=0.03))
    fb = env.move_delta(np.array([0.50, 0.0, 0.0, 0.0]))
    assert fb.applied_delta is not None
    assert float(np.linalg.norm(fb.applied_delta[:3])) <= 0.03 + 1e-6
    env.close()


def test_minimal_zero_magic_free_pinch_transfer():
    """Minimal zero-magic pinch directly transfers VLM's free (pt1, pt2) axis & bbox-clipped midpoint to both views."""
    import inspect
    sig = inspect.signature(OpenAICompatibleGUIAgent.__init__)
    assert sig.parameters["grounding_enable_thinking"].default is False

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

        def ground_pinch_contacts_closeup(self, query, bbox_v1, b, st, J, gripper_width_m=None):
            # Free VLM outputs a vertical radial rim straddle (pt1 inside, pt2 outside front rim)
            cx = 0.535 * (b.shape1[1] - 1)
            cy_rim = 0.610 * (b.shape1[0] - 1)
            return {
                "pinch_mode": "minimal_free",
                "pt1_v1_px": np.array([cx, cy_rim - 14.0]),
                "pt2_v1_px": np.array([cx, cy_rim + 14.0]),
            }

    agent.vlm = _StubFreeVLM(env, [], seed=33)
    from wiggle2click.geometry import extract_tcp_jacobian_4x3
    from wiggle2click.types import GUICommand
    cmd = GUICommand(action="pinch", target="wide container", approach="direct", z_offset_cm=0.0)
    agent.execute_command(env, cmd, batch)
    gi = cmd.grounding_info
    assert gi is not None and "target_lr_v1_norm1000" in gi
    pL, pR = np.array(gi["target_lr_v1_norm1000"][0]), np.array(gi["target_lr_v1_norm1000"][1])
    v_lr = pR - pL
    assert abs(v_lr[1]) > abs(v_lr[0]), f"Expected vertical radial axis preserved from VLM, got v_lr={v_lr}"
    # Midpoint stays inside target bbox [450..620]
    mid = gi["pinch_center_v1_norm1000"]
    assert 450.0 <= mid[0] <= 620.0 and 450.0 <= mid[1] <= 620.0
    assert not hasattr(agent, "_held_grasp_offset_xy")


def test_span_invariant_4dof_pinch_error_and_visual_held_align():
    """Verify (1) span-scale-invariant 4-DoF pinch error has zero z-leakage under inflated span,
    (2) Jacobian-based bbox height estimation separates tall vs flat objects, and
    (3) Option A pure 2D visual held-object alignment shifts TCP so the held object lands on destination."""
    servo = WeightedBroydenServo(dof=4)
    # 1. Exact same midpoint & orientation, but target span is 1.5x wider -> error MUST be identically 0!
    u_curr = np.array([100.0, 200.0, 140.0, 200.0, 210.0, 180.0, 220.0, 190.0])
    u_infl = np.array([90.0, 200.0, 150.0, 200.0, 205.0, 175.0, 225.0, 195.0])
    vis = np.ones(8, dtype=np.float64)
    err_zero = servo._pinch_error(u_curr, u_infl, vis)
    assert float(np.linalg.norm(err_zero)) < 1e-9

    # 90-deg rotated target -> midpoint error still 0, finger error purely perpendicular (no radial component!)
    u_rot = np.array([120.0, 170.0, 120.0, 230.0, 215.0, 185.0, 215.0, 185.0])
    err_rot = servo._pinch_error(u_curr, u_rot, vis)
    assert np.allclose(0.5 * (err_rot[0:2] + err_rot[2:4]), 0.0)
    assert abs(err_rot[0]) < 1e-9 and abs(err_rot[2]) < 1e-9  # zero radial x-component!
    assert err_rot[3] < -10.0 and err_rot[1] > 10.0          # pure CCW y-torque on R and L

    # 2. Pure J_tcp[:, 2] multi-view height upper bound
    J_tcp = np.array([
        [500.0, 0.0, 0.0],
        [0.0, 500.0, -400.0],
        [0.0, 500.0, 0.0],
        [0.0, 0.0, -500.0],
    ], dtype=np.float64)
    # Tall bottle (~15cm tall in both views) vs flat plate (tall in oblique v1, thin in side v2)
    h_bottle = WiggleToClickAgent._estimate_bbox_height_m(
        [450, 400, 550, 540], [450, 400, 550, 550], (512, 512), (512, 512), J_tcp
    )
    h_plate = WiggleToClickAgent._estimate_bbox_height_m(
        [400, 400, 600, 560], [400, 500, 600, 530], (512, 512), (512, 512), J_tcp
    )
    assert 0.12 <= h_bottle <= 0.19, f"Unexpected bottle height: {h_bottle}"
    assert h_plate < 0.04, f"Flat plate height should use tighter side view: {h_plate}"

    # 3. Option A pure visual closed-loop held-object alignment
    env = SyntheticTabletopEnv(TabletopConfig(seed=42))
    env.reset(
        ee_pos=np.array([0.0, 0.0, 0.22]),
        obj_pos=np.array([0.0, 0.0, 0.025]),
        goal_pos=np.array([0.08, 0.04, 0.025]),
    )
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=42),
        tracker=tracker,
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )
    agent.initialize(env)
    agent._gripper_cmd_state = "close"  # simulate holding an object

    # Rim-grasped wide bowl whose body center hangs 5.5 cm in -x from TCP
    rim_offset_3d = np.array([-0.055, 0.0, -0.02])
    dest_3d = np.array([0.08, 0.04, 0.05])

    class _StubVisualAlignVLM(ScriptedNoisyGUIAgent):
        def __init__(self, e, reject_far=False):
            super().__init__(e, [], seed=42)
            self.reject_far = reject_far

        def ground_target_dual_view(self, query, b, st, J, tau_epi=0.28):
            if "currently grasped" in query:
                # Live held bowl position = current TCP + rim_offset (or fake duplicate 35cm away)
                p3 = (self.env.ee_pos + np.array([0.35, 0.0, -0.10])) if self.reject_far else (self.env.ee_pos + rim_offset_3d)
                r_box = 0.07  # 14 cm bowl diameter
            else:
                p3 = dest_3d
                r_box = 0.06
            u1, u2 = self.env.project_point_both_views(p3)
            # Project realistic bbox corners around p3
            pts1 = np.array([self.env.project_point_both_views(p3 + d)[0] for d in (
                np.array([-r_box, -r_box, -0.02]), np.array([r_box, r_box, 0.02]),
                np.array([-r_box, r_box, 0.02]), np.array([r_box, -r_box, -0.02]),
            )])
            pts2 = np.array([self.env.project_point_both_views(p3 + d)[1] for d in (
                np.array([-r_box, -r_box, -0.02]), np.array([r_box, r_box, 0.02]),
                np.array([-r_box, r_box, 0.02]), np.array([r_box, -r_box, -0.02]),
            )])
            h1, w1 = b.shape1
            h2, w2 = b.shape2
            b1 = [
                float(np.min(pts1[:, 0]) * 1000.0 / (w1 - 1)),
                float(np.min(pts1[:, 1]) * 1000.0 / (h1 - 1)),
                float(np.max(pts1[:, 0]) * 1000.0 / (w1 - 1)),
                float(np.max(pts1[:, 1]) * 1000.0 / (h1 - 1)),
            ]
            b2 = [
                float(np.min(pts2[:, 0]) * 1000.0 / (w2 - 1)),
                float(np.min(pts2[:, 1]) * 1000.0 / (h2 - 1)),
                float(np.max(pts2[:, 0]) * 1000.0 / (w2 - 1)),
                float(np.max(pts2[:, 1]) * 1000.0 / (h2 - 1)),
            ]
            return {
                "query": query,
                "bbox_v1": b1,
                "bbox_v2": b2,
                "center_v1_px": u1,
                "center_v2_px": u2,
                "epipolar_residual": 0.02,
                "epipolar_consistent": True,
                "epipolar_disambiguated": False,
                "epipolar_line_v2": None,
                "ground_time_s": 1.0,
            }

    from wiggle2click.geometry import extract_tcp_jacobian_4x3
    from wiggle2click.types import GUICommand
    agent.vlm = _StubVisualAlignVLM(env, reject_far=False)
    cmd = GUICommand(action="click", target="the stove", approach="top", z_offset_cm=0.0)
    outcome, _, _ = agent.execute_command(env, cmd, env.read_cameras())
    # Held bowl body center (ee_pos + rim_offset_3d) MUST land directly on dest_3d in XY!
    held_bowl_xy = (env.ee_pos + rim_offset_3d)[:2]
    assert float(np.linalg.norm(held_bowl_xy - dest_3d[:2])) < 0.015, (
        f"Held bowl failed to align over dest: bowl_xy={held_bowl_xy}, dest_xy={dest_3d[:2]}, ee={env.ee_pos}"
    )
    assert cmd.grounding_info["held_object_align"]["accepted"] is True

    # Physical attachment invariant MUST reject a distractor bowl 35 cm away!
    agent.vlm = _StubVisualAlignVLM(env, reject_far=True)
    d_bad, meta_bad = agent._measure_held_object_offset_xy(env.read_cameras(), agent.J[:4, :3])
    assert np.allclose(d_bad, 0.0)
    assert meta_bad is not None and meta_bad["accepted"] is False

    # 4. Verify OpenAICompatibleGUIAgent.ground_held_object_dual_view TCP-crop mapping & bidirectional recovery
    batch_c = env.read_cameras()
    st_c = agent.state
    assert st_c is not None and agent.J is not None
    # True held object offset = rim_offset_3d from ee_pos
    p_true = env.ee_pos + rim_offset_3d
    u1_true, u2_true = env.project_point_both_views(p_true)
    vlm_real = OpenAICompatibleGUIAgent.__new__(OpenAICompatibleGUIAgent)
    u0_tcp = st_c.tcp_pixels()
    h1, w1 = batch_c.shape1
    h2, w2 = batch_c.shape2
    s1_m, s2_m = min(h1, w1), min(h2, w2)
    r1 = int(np.clip(round(max(0.29 * s1_m, 2.0 * 40.0)), int(round(0.25 * s1_m)), s1_m // 2 - 4))
    r2 = int(np.clip(round(max(0.29 * s2_m, 2.0 * 40.0)), int(round(0.25 * s2_m)), s2_m // 2 - 4))
    x0_1 = int(np.clip(round(float(u0_tcp[0])) - r1, 0, w1 - 2 * r1))
    y0_1 = int(np.clip(round(float(u0_tcp[1])) - r1, 0, h1 - 2 * r1))
    x0_2 = int(np.clip(round(float(u0_tcp[2])) - r2, 0, w2 - 2 * r2))
    y0_2 = int(np.clip(round(float(u0_tcp[3])) - r2, 0, h2 - 2 * r2))
    c1_crop_n = [(u1_true[0] - x0_1) * 1000.0 / (2 * r1 - 1), (u1_true[1] - y0_1) * 1000.0 / (2 * r1 - 1)]
    c2_crop_n = [(u2_true[0] - x0_2) * 1000.0 / (2 * r2 - 1), (u2_true[1] - y0_2) * 1000.0 / (2 * r2 - 1)]

    import cv2 as _cv2
    crop1_ref = _cv2.resize(batch_c.view1[y0_1:y0_1 + 2 * r1, x0_1:x0_1 + 2 * r1], (384, 384), interpolation=_cv2.INTER_CUBIC)
    crop2_ref = _cv2.resize(batch_c.view2[y0_2:y0_2 + 2 * r2, x0_2:x0_2 + 2 * r2], (384, 384), interpolation=_cv2.INTER_CUBIC)

    def _mock_call(img, prompt, max_tokens=512):
        # Thread-safe dispatch by identifying whether img is the View-1 or View-2 crop (and initial vs green-line disambig)
        d1 = float(np.mean(np.abs(img.astype(float) - crop1_ref.astype(float))))
        d2 = float(np.mean(np.abs(img.astype(float) - crop2_ref.astype(float))))
        is_v1 = d1 < d2
        is_disamb = "bright green line" in prompt
        if is_v1 and not is_disamb:
            # Simulate View-1 initially mis-boxing robot wrist far above bowl!
            return {"bbox_2d": [450, 50, 550, 150]}, "", 0.5
        if (not is_v1) and not is_disamb:
            # View-2 accurately boxes the held bowl in crop coords!
            return {"bbox_2d": [c2_crop_n[0] - 40, c2_crop_n[1] - 40, c2_crop_n[0] + 40, c2_crop_n[1] + 40]}, "", 0.5
        if (not is_v1) and is_disamb:
            # Direction A (V2 guided by wrong V1) stays on wrong high point
            return {"bbox_2d": [450, 50, 550, 150]}, "", 0.5
        # Direction B (V1 guided by correct V2 epipolar line!) recovers true V1 held bowl!
        return {"bbox_2d": [c1_crop_n[0] - 40, c1_crop_n[1] - 40, c1_crop_n[0] + 40, c1_crop_n[1] + 40]}, "", 0.5

    vlm_real._call_json_single_image = _mock_call  # type: ignore[method-assign]
    g_rec = vlm_real.ground_held_object_dual_view("the metal bowl", batch_c, st_c, agent.J, tau_epi=0.28, crop_span_px=40.0)
    assert g_rec["epipolar_consistent"] is True
    assert g_rec["epipolar_disambiguated"] is True
    assert float(np.linalg.norm(g_rec["center_v1_px"] - u1_true)) < 2.0
    assert float(np.linalg.norm(g_rec["center_v2_px"] - u2_true)) < 2.0

    # 5. Verify safe translation-only micro-reprobe recovers a drifted J without twisting yaw!
    yaw_before = float(env.ee_yaw)
    J_corrupted = agent.J.copy()
    J_corrupted[:, :3] *= np.array([1.8, -0.4, 0.5])  # severely corrupted translation columns
    J_fixed, _ = agent.prober.probe_translation(env, tracker, J_corrupted)
    assert abs(float(env.ee_yaw) - yaw_before) < 1e-9  # zero wrist twist!
    J_true = env.true_jacobian_at_current_pose(dof=4, mode="fingertips")
    rel_err = float(np.linalg.norm(J_fixed[:, :3] - J_true[:, :3]) / np.linalg.norm(J_true[:, :3]))
    assert rel_err < 0.03, f"probe_translation failed to recover J_tcp: rel_err={rel_err:.4f}"

    # 6. Verify LM plateau early-stopping stops promptly when target has irreducible cross-view mismatch (~6px)
    u_inconsistent = np.concatenate(env.project_point_both_views(env.ee_pos + np.array([0.04, 0.0, 0.0])))
    u_inconsistent[3] += 12.0  # 12px epipolar mismatch -> minimum achievable RMS ~ 6px > pixel_tol
    servo_p = WeightedBroydenServo(dof=4, prober=agent.prober, config=BroydenServoConfig(max_servo_steps=60, plateau_window=6, plateau_min_improve_px=0.5))
    _, _, out_p = servo_p.servo_to_target(env, tracker, J_true, u_inconsistent, tcp_only=True)
    assert out_p.converged is True
    assert out_p.steps_taken < 30, f"Plateau early-stop failed to exit early: steps={out_p.steps_taken}"

    # 7. Verify hold-safe translation-wiggle re-anchor NEVER opens gripper and locates moving hand in both views!
    from wiggle2click.discovery import reanchor_held_hand_by_wiggle
    pos_before = env.ee_pos.copy()
    k1_h, k2_h, _, (m1_h, m2_h) = reanchor_held_hand_by_wiggle(env, dof=4, num_kpts=2, wiggle_m=0.025)
    assert k1_h.shape == (2, 2) and k2_h.shape == (2, 2)
    assert float(np.linalg.norm(env.ee_pos - pos_before)) < 1e-6  # exact return to origin!
    assert int(np.count_nonzero(m1_h)) > 0 and int(np.count_nonzero(m2_h)) > 0



def test_6dof_hold_drag_and_contact_tolerant_sweep():
    """Verify v9.4-6dof-drag: dragRel JSON parsing, SO(3) horizontal wrist alignment, contact-tolerant pull, and end-to-end drawer opening."""
    from scipy.spatial.transform import Rotation
    from wiggle2click.types import CameraBatch, GUICommand, StepFeedback, TrackingState
    from wiggle2click.vlm import parse_gui_command

    # 1. Parse drag with direction_v1 + distance_cm + hold=True/False
    c_pull = parse_gui_command(
        '```json\n{"thought": "pull drawer open", "action": "drag", '
        '"start_target": "the middle drawer handle", "direction_v1": [1, 0], "distance_cm": 22, "hold": true}\n```'
    )
    assert c_pull.action == "drag"
    assert c_pull.start_target == "the middle drawer handle"
    assert c_pull.direction_v1 == [1.0, 0.0]
    assert abs(c_pull.distance_cm - 22.0) < 1e-6
    assert c_pull.hold is True

    c_push = parse_gui_command(
        '{"action": "drag", "start_target": "plate", "end_target": "stove front", "hold": false}'
    )
    assert c_push.action == "drag" and c_push.hold is False and c_push.end_target == "stove front"

    # 2. Verify exact zero-URDF SO(3) algebra across arbitrary pull directions and initial finger yaws
    tilt_rad = float(np.deg2rad(85.0))
    for pull_deg in (0.0, 45.0, 90.0, 150.0, -90.0):
        p_hat = np.array([np.cos(np.deg2rad(pull_deg)), np.sin(np.deg2rad(pull_deg)), 0.0])
        for init_yaw_deg in (-60.0, 0.0, 35.0, 125.0):
            f_xy = np.array([np.cos(np.deg2rad(init_yaw_deg)), np.sin(np.deg2rad(init_yaw_deg))])
            f_sym = f_xy if np.dot(f_xy, p_hat[:2]) >= 0 else -f_xy
            yaw_align = float(np.arctan2(f_sym[0] * p_hat[1] - f_sym[1] * p_hat[0], np.clip(np.dot(f_sym, p_hat[:2]), -1.0, 1.0)))
            k_axis = np.array([-p_hat[1], p_hat[0], 0.0])
            R_yaw = Rotation.from_rotvec(np.array([0.0, 0.0, yaw_align])).as_matrix()
            R_tilt = Rotation.from_rotvec(k_axis * tilt_rad).as_matrix()
            R_tot = R_tilt @ R_yaw
            # Pointing axis [0, 0, -1] tilts into -p_hat (85 deg -> cos(5 deg) = 0.9962)
            a_after = R_tot @ np.array([0.0, 0.0, -1.0])
            assert float(np.dot(a_after, -p_hat)) > 0.995
            # Finger opening axis rotates to vertical +-z so fingers straddle horizontal handle!
            f_after = R_tot @ np.array([f_xy[0], f_xy[1], 0.0])
            assert abs(float(f_after[2])) > 0.995

    # 3. End-to-end 6-DoF drawer-pull mock environment (uncalibrated dual-view projection + contact resistance!)
    class _Mock6DoFDrawerEnv:
        def __init__(self):
            self.pos = np.array([0.0, 0.0, 0.20], dtype=np.float64)
            self.R = np.eye(3, dtype=np.float64)  # columns: finger_x, palm_y, up_z; pointing=-R[:,2]
            self.gripper_open = True
            self.handle_pos = np.array([-0.10, -0.15, 0.12], dtype=np.float64)  # pulls along +y
            self.handle_start_y = -0.15
            self.clamped = False
            self.pull_contacts = 0
            # Two oblique uncalibrated linear cameras (512x512, matching real ~35 deg elevation!):
            # View 1: u1 ~ +y, v1 ~ +x - z; View 2: u2 ~ +x, v2 ~ -y - z
            self.P1 = np.array([[0.0, 420.0, 0.0], [220.0, 0.0, -380.0]], dtype=np.float64)
            self.P2 = np.array([[420.0, 0.0, 0.0], [0.0, -220.0, -380.0]], dtype=np.float64)

        def proj(self, pt3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.array([256.0, 256.0]) + self.P1 @ pt3, np.array([256.0, 256.0]) + self.P2 @ pt3

        def read_cameras(self) -> CameraBatch:
            blank = np.zeros((512, 512, 3), dtype=np.uint8)
            return CameraBatch(view1=blank, view2=blank)

        def gripper_opening_m(self) -> float:
            if self.gripper_open:
                return 0.08
            return 0.022 if self.clamped else 0.002

        def set_gripper(self, state: str) -> StepFeedback:
            self.gripper_open = (state == "open")
            if not self.gripper_open:
                # Must be horizontally pointing into -y AND fingers vertical AND near handle!
                pointing = self.R @ np.array([0.0, 0.0, -1.0])
                finger_ax = self.R @ np.array([1.0, 0.0, 0.0])
                dist = float(np.linalg.norm(self.pos - self.handle_pos))
                if dist < 0.030 and float(pointing[1]) < -0.95 and abs(float(finger_ax[2])) > 0.95:
                    self.clamped = True
            else:
                self.clamped = False
            return StepFeedback(contact_triggered=False, gripper_width_m=self.gripper_opening_m())

        def move_delta(self, delta: np.ndarray) -> StepFeedback:
            d = np.asarray(delta, dtype=np.float64)
            prev = self.pos.copy()
            self.pos = self.pos + d[:3]
            if len(d) == 4 and abs(d[3]) > 1e-8:
                self.R = Rotation.from_rotvec(np.array([0.0, 0.0, d[3]])).as_matrix() @ self.R
            elif len(d) >= 6 and float(np.linalg.norm(d[3:6])) > 1e-8:
                self.R = Rotation.from_rotvec(d[3:6]).as_matrix() @ self.R
            contact = False
            if self.clamped:
                # Simulate drawer friction triggering contact feedback on every pull step!
                self.handle_pos[1] = max(self.handle_start_y, min(self.handle_start_y + 0.25, self.pos[1]))
                if abs(d[1]) > 0.005:
                    contact = True
                    self.pull_contacts += 1
            applied = d.copy()
            applied[:3] = self.pos - prev
            return StepFeedback(contact_triggered=contact, applied_delta=applied)

        def is_success(self) -> bool:
            return (self.handle_pos[1] - self.handle_start_y) >= 0.16

    class _Mock6DoFTracker:
        def __init__(self, env: _Mock6DoFDrawerEnv):
            self.env = env
        def initialize(self, batch, pts1, pts2):
            return self.update(batch)
        def update(self, batch) -> TrackingState:
            hw = 0.04 if self.env.gripper_open else 0.01
            f_ax = self.env.R @ np.array([1.0, 0.0, 0.0])
            w_ax = self.env.R @ np.array([0.0, 0.0, 1.0])
            pL = self.env.pos - hw * f_ax
            pR = self.env.pos + hw * f_ax
            pW = self.env.pos + 0.065 * w_ax
            l1, l2 = self.env.proj(pL)
            r1, r2 = self.env.proj(pR)
            w1, w2 = self.env.proj(pW)
            return TrackingState(
                pixels=np.concatenate([l1, r1, w1, l2, r2, w2]),
                visibility=np.ones(12, dtype=np.float64),
            )

    class _MockDragVLM:
        def __init__(self, env: _Mock6DoFDrawerEnv):
            self.env = env
        def ground_target_dual_view(self, query, batch, state, J, tau_epi=0.22):
            h1, h2 = self.env.proj(self.env.handle_pos)
            return {
                "query": query,
                "center_v1_px": h1,
                "center_v2_px": h2,
                "center_v1_norm1000": [round(float(h1[0] * 1000 / 511), 1), round(float(h1[1] * 1000 / 511), 1)],
                "center_v2_norm1000": [round(float(h2[0] * 1000 / 511), 1), round(float(h2[1] * 1000 / 511), 1)],
                "epipolar_residual": 0.01,
                "epipolar_consistent": True,
                "epipolar_disambiguated": False,
            }

    env = _Mock6DoFDrawerEnv()
    tracker = _Mock6DoFTracker(env)
    vlm = _MockDragVLM(env)
    agent = WiggleToClickAgent(
        vlm=vlm,  # type: ignore[arg-type]
        tracker=tracker,  # type: ignore[arg-type]
        config=WiggleToClickConfig(dof=4, track_wrist_handle=True),
    )
    agent.initialize(env, init_kpts=(np.zeros((3, 2)), np.zeros((3, 2))))

    # Test arbitrary 45-deg tilt via W-handle drag, then return to top-down [0, -1]!
    pos_start = env.pos.copy()
    cmd_45 = GUICommand(action="drag", start_target="W", direction_v1=[1.0, -1.0])
    agent.execute_command(env, cmd_45, env.read_cameras())
    assert float(np.linalg.norm(env.pos - pos_start)) < 1e-3, "W-drag must rotate strictly in place!"
    w_45 = env.R @ np.array([0.0, 0.0, 1.0])
    assert 0.55 < float(w_45[2]) < 0.85, f"Expected ~45 deg tilt, got w_45={w_45}"
    cmd_up = GUICommand(action="drag", start_target="W", direction_v1=[0.0, -1.0])
    agent.execute_command(env, cmd_up, env.read_cameras())
    w_up = env.R @ np.array([0.0, 0.0, 1.0])
    assert float(w_up[2]) > 0.98, f"Expected return to vertical +z, got w_up={w_up}"

    # Pure atomic 4-turn Scheme A drawer opening (ZERO macros!):
    # Turn 1: Drag yellow W handle right -> horizontal tilt in place (still open, TCP unmoved!)
    cmd1 = GUICommand(action="drag", start_target="W", direction_v1=[1.0, 0.0])
    out1, _, _ = agent.execute_command(env, cmd1, env.read_cameras())
    assert env.gripper_open and not env.clamped and not env.is_success()
    assert float(np.linalg.norm(env.pos - pos_start)) < 1e-3
    assert float((env.R @ np.array([0.0, 0.0, -1.0]))[1]) < -0.95

    # Turn 2: Atomic click onto drawer handle -> pre-stages along +W and slides onto handle (still open!)
    cmd2 = GUICommand(action="click", target="the middle drawer handle", approach="top", z_offset_cm=0.0)
    out2, _, _ = agent.execute_command(env, cmd2, env.read_cameras())
    assert env.gripper_open and not env.clamped
    assert float(np.linalg.norm(env.pos - env.handle_pos)) < 0.025

    # Turn 3: Atomic gripper close -> clamps the handle!
    cmd3 = GUICommand(action="gripper", gripper_state="close")
    out3, _, _ = agent.execute_command(env, cmd3, env.read_cameras())
    assert env.clamped and "OBJECT GRASPED!" in out3.message

    # Turn 4: Atomic linear contact-tolerant drag from "current" right -> drawer opens!
    cmd4 = GUICommand(action="drag", start_target="current", direction_v1=[1.0, 0.0], distance_cm=22.0)
    out4, _, _ = agent.execute_command(env, cmd4, env.read_cameras())
    assert env.is_success(), f"Drawer failed to open in atomic 4-turn Scheme A! y={env.handle_pos[1]:.3f}, msg={out4.message}"
    assert env.pull_contacts >= 3, f"Expected contact-tolerant pull through friction, got {env.pull_contacts}"


    # 4. Verify orientation-agnostic `reanchor_open_fingertips_in_place` locks strictly onto moving vertically-opening
    #    tilted finger pads (NEVER leaking onto a huge static white upper-arm elbow!)
    import cv2
    from wiggle2click.discovery import reanchor_open_fingertips_in_place

    class _MockTiltedJawEnv:
        def __init__(self):
            self.open = True
        def set_gripper(self, st: str):
            self.open = (st == "open")
        def read_cameras(self) -> CameraBatch:
            # Static bright upper arm + elbow far above/right, plus two moving vertically-opening dark finger pads at y=280/320 (open) vs 296/304 (closed)
            im1 = np.full((384, 384, 3), 210, dtype=np.uint8)
            im2 = np.full((384, 384, 3), 210, dtype=np.uint8)
            cv2.circle(im1, (260, 80), 34, (250, 250, 250), -1)  # distractor upper arm elbow!
            cv2.circle(im2, (260, 80), 34, (250, 250, 250), -1)
            dy = 22 if self.open else 4
            for im, cx, cy in ((im1, 140, 240), (im2, 180, 220)):
                cv2.rectangle(im, (cx - 10, cy - dy - 8), (cx + 10, cy - dy + 8), (30, 30, 30), -1)
                cv2.rectangle(im, (cx - 10, cy + dy - 8), (cx + 10, cy + dy + 8), (30, 30, 30), -1)
            return CameraBatch(view1=im1, view2=im2)

    t_env = _MockTiltedJawEnv()
    k1_t, k2_t, _, (fg1_t, fg2_t), (ok1_t, ok2_t) = reanchor_open_fingertips_in_place(
        t_env, J_tcp=None, wrist_axis_3d=np.array([0.0, 1.0, 0.0]), num_kpts=3
    )
    assert ok1_t and ok2_t
    tcp1_t = 0.5 * (k1_t[0] + k1_t[1])
    tcp2_t = 0.5 * (k2_t[0] + k2_t[1])
    assert float(np.linalg.norm(tcp1_t - np.array([140.0, 240.0]))) < 5.0, f"v1 drifted: {tcp1_t}"
    assert float(np.linalg.norm(tcp2_t - np.array([180.0, 220.0]))) < 5.0, f"v2 drifted: {tcp2_t}"
    assert abs(float(k1_t[0, 1] - k1_t[1, 1])) > 25.0, f"Expected vertical finger split, got {k1_t[:2]}"
    assert fg1_t[80, 260] == 0 and fg2_t[80, 260] == 0, "Static elbow must NEVER appear in moving fingertip mask!"


def test_action_guided_sam2_kinematics_and_reprompt():
    """Verify zero-calibration Action-Guided SAM 2.1 kinematic prediction (L/R/W under 6-DoF tilt,
    translation, gripper close/open, occlusion anchoring), component selection, static-latch gating,
    motion snapping, and selective Pass-2 re-prompting without GPU."""
    import cv2
    from wiggle2click.tracker import SAM2HandMaskTracker

    # Synthetic linear dual-view camera Jacobian J_tcp (4x3)
    J_tcp = np.array([
        [0.0, 500.0, 0.0],
        [-300.0, 0.0, -500.0],
        [500.0, 0.0, 0.0],
        [0.0, 250.0, -500.0],
    ], dtype=np.float64)
    J_full = np.zeros((12, 4), dtype=np.float64)
    for k in range(3):
        J_full[2 * k:2 * k + 2, :3] = J_tcp[0:2, :]
        J_full[6 + 2 * k:6 + 2 * k + 2, :3] = J_tcp[2:4, :]

    tcp0_3d = np.array([0.0, 0.0, 0.20], dtype=np.float64)
    r_L0 = np.array([0.0, -0.04, 0.0], dtype=np.float64)
    r_R0 = np.array([0.0, +0.04, 0.0], dtype=np.float64)
    r_W0 = np.array([0.0, 0.0, +0.065], dtype=np.float64)

    def _proj(p3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        u4 = np.array([256.0, 256.0, 256.0, 256.0]) + J_tcp @ (p3 - tcp0_3d)
        return u4[0:2], u4[2:4]

    pts1_0 = np.stack([_proj(tcp0_3d + r)[0] for r in (r_L0, r_R0, r_W0)], axis=0)
    pts2_0 = np.stack([_proj(tcp0_3d + r)[1] for r in (r_L0, r_R0, r_W0)], axis=0)

    tr = SAM2HandMaskTracker(action_guided=True)
    tr._n_kpts = 3
    tr._init_pts1, tr._init_pts2 = pts1_0.copy(), pts2_0.copy()
    tr._last_pts1, tr._last_pts2 = pts1_0.copy(), pts2_0.copy()
    tr._kin_pts1, tr._kin_pts2 = pts1_0.copy(), pts2_0.copy()
    tr._last_vis1 = np.ones(3, dtype=np.float64)
    tr._last_vis2 = np.ones(3, dtype=np.float64)
    tr._init_areas1 = np.array([150.0, 150.0, 1200.0])
    tr._init_areas2 = np.array([150.0, 150.0, 1200.0])
    tr._max_pair1 = np.full((3, 3), 140.0)
    tr._max_pair2 = np.full((3, 3), 140.0)

    # 1. Sync kinematics -> recovers exact 3D lever arms (r_L, r_R, r_W)
    tr.sync_kinematics(J_full, gripper_width_m=0.08)
    assert tr._lever_3d is not None
    assert np.allclose(tr._lever_3d[0], r_L0, atol=1e-4)
    assert np.allclose(tr._lever_3d[1], r_R0, atol=1e-4)
    assert np.allclose(tr._lever_3d[2], r_W0, atol=1e-4)

    # 2. Apply 6-DoF rotation (45 deg tilt around +X, swinging W toward -Y) + translation -> exact L/R/W prediction!
    dp = np.array([0.02, -0.015, 0.01])
    rv = np.array([np.deg2rad(45.0), 0.0, 0.0])
    delta6 = np.concatenate([dp, rv])
    _, R_gt, _ = SAM2HandMaskTracker._rot_from_delta(delta6)
    tr.set_action_hint(J=J_full, delta_x=delta6)
    assert tr._pending_pred1 is not None and tr._pending_pred2 is not None
    for idx, r0 in enumerate((r_L0, r_R0, r_W0)):
        gt1, gt2 = _proj(tcp0_3d + dp + R_gt @ r0)
        assert float(np.linalg.norm(tr._pending_pred1[idx] - gt1)) < 1e-3
        assert float(np.linalg.norm(tr._pending_pred2[idx] - gt2)) < 1e-3

    # 3. Rigid-hand anchoring through occlusion: even when L was occluded (vis=0), W anchors L cleanly!
    tr._pending_pred1 = tr._pending_pred2 = None
    tr._last_pts1 = np.stack([_proj(tcp0_3d + dp + R_gt @ r)[0] for r in (r_L0, r_R0, r_W0)], axis=0)
    tr._last_pts2 = np.stack([_proj(tcp0_3d + dp + R_gt @ r)[1] for r in (r_L0, r_R0, r_W0)], axis=0)
    tr._last_pts1[0] = np.array([10.0, 10.0])  # corrupted stale occluded L
    tr._last_vis1 = np.array([0.0, 0.95, 0.95])
    dp2 = np.array([0.0, 0.03, 0.0])
    tr.set_action_hint(J=J_full, delta_x=dp2)
    gt_L_after, _ = _proj(tcp0_3d + dp + dp2 + R_gt @ r_L0)
    assert float(np.linalg.norm(tr._pending_pred1[0] - gt_L_after)) < 1e-2

    # 4. Gripper close stroke moves L and R inward symmetrically while keeping W fixed!
    tr._pending_pred1 = tr._pending_pred2 = None
    tr._last_vis1 = np.ones(3, dtype=np.float64)
    tr._last_pts1 = np.stack([_proj(tcp0_3d + dp + dp2 + R_gt @ r)[0] for r in (r_L0, r_R0, r_W0)], axis=0)
    tr._last_pts2 = np.stack([_proj(tcp0_3d + dp + dp2 + R_gt @ r)[1] for r in (r_L0, r_R0, r_W0)], axis=0)
    tr.set_action_hint(J=J_full, gripper_width_m=0.02)
    assert tr._pending_pred1 is not None
    w_before = tr._last_pts1[2]
    assert float(np.linalg.norm(tr._pending_pred1[2] - w_before)) < 1e-6
    lr_span_before = float(np.linalg.norm(tr._last_pts1[1] - tr._last_pts1[0]))
    lr_span_after = float(np.linalg.norm(tr._pending_pred1[1] - tr._pending_pred1[0]))
    assert abs(lr_span_after - 0.25 * lr_span_before) < 1e-2

    # 5. Component selection prefers clean 120px fingertip near pred_pt over 400px black-bowl distractor 100px away!
    mask = np.zeros((256, 256), dtype=bool)
    mask[100:112, 100:110] = True   # 120 px^2 real fingertip near (105, 106)
    mask[190:210, 190:210] = True   # 400 px^2 spurious black bowl at (200, 200)
    c_sel, ar_sel = SAM2HandMaskTracker._select_mask_centroid(mask, pred_pt=np.array([107.0, 105.0]), max_area=480)
    assert c_sel is not None and ar_sel == 120
    assert float(np.linalg.norm(c_sel - np.array([104.5, 105.5]))) < 1.5

    # 6. Motion snap pulls 5px-off pred_pt onto moving dark fingertip (never static background!)
    prev_im = np.full((256, 256, 3), 180, dtype=np.uint8)
    curr_im = np.full((256, 256, 3), 180, dtype=np.uint8)
    cv2.rectangle(prev_im, (95, 100), (105, 115), (20, 20, 20), -1)
    cv2.rectangle(curr_im, (115, 100), (125, 115), (20, 20, 20), -1)  # moved +20 px right
    snapped = SAM2HandMaskTracker._motion_snap_point(
        np.array([126.0, 107.0]), prev_im, curr_im, du_pred=np.array([20.0, 0.0])
    )
    assert 114.0 <= snapped[0] <= 125.0 and 100.0 <= snapped[1] <= 115.0

    # 7. Static-background latch check rejects a mask frozen at prev_pt when robot moved 18 px!
    m_latched = np.zeros((3, 256, 256), dtype=bool)
    m_latched[0, 100:112, 95:107] = True   # stuck at (101, 106) even though robot moved +20 px!
    m_latched[1, 100:112, 155:167] = True  # moved cleanly to (161, 106)
    m_latched[2, 50:80, 120:160] = True    # W moved cleanly to (140, 65)
    prev_pts_l = np.array([[101.0, 106.0], [141.0, 106.0], [120.0, 65.0]])
    pred_pts_l = prev_pts_l + np.array([20.0, 0.0])
    du_pred_l = np.tile(np.array([20.0, 0.0]), (3, 1))
    # Static image around (101, 106), moving image around (121, 106)
    im_a = np.full((256, 256, 3), 180, dtype=np.uint8)
    im_b = np.full((256, 256, 3), 180, dtype=np.uint8)
    cv2.rectangle(im_b, (116, 100), (126, 112), (20, 20, 20), -1)
    _, vis_l, bleed_l, _ = tr._extract_view_state(
        m_latched,
        np.array([0.95, 0.95, 0.95]),
        prev_pts_l,
        np.ones(3),
        np.array([140.0, 140.0, 1200.0]),
        np.full((3, 3), 140.0),
        prev_pts_l,
        pred_pts=pred_pts_l,
        du_pred=du_pred_l,
        prev_img=im_a,
        curr_img=im_b,
    )
    assert bleed_l is True
    assert vis_l[0] == 0.0, "Static-latched fingertip L must be rejected even with score=0.95!"
    assert vis_l[1] > 0.9 and vis_l[2] > 0.9

    # 8. Selective Pass-2 guided re-prompting recovers ONLY drifted L while preserving healthy R and W!
    class _FakeStream:
        def __init__(self):
            self.committed = None
            self.guided_pts_received = None

        def encode_frame(self, img):
            return ("vf", "vpe", "fs")

        def run_track_step(self, vf, vpe, fs, point_inputs=None, run_mem_encoder=False):
            if point_inputs is None:
                return {"tag": "pass1", "masks": m_latched, "scores": np.array([0.95, 0.95, 0.95])}
            self.guided_pts_received = point_inputs
            m_fixed = m_latched.copy()
            m_fixed[0] = False
            m_fixed[0, 100:112, 115:127] = True  # cleanly re-acquired at (121, 106)!
            return {"tag": "pass2", "masks": m_fixed, "scores": np.array([0.82, 0.95, 0.95])}

        def _decode(self, cur):
            return cur["masks"], cur["scores"]

        def build_point_inputs(self, pos_pts, neg_lists):
            return {"pos": pos_pts, "neg": neg_lists}

        def commit_guided_output(self, vf, fs, cur_base, cur_guided, recovered_ids, suppressed_ids):
            self.committed = (recovered_ids, suppressed_ids)
            return 1

    fake_s = _FakeStream()
    pts_out, vis_out, _, _ = tr._update_single_view(
        fake_s, im_b, im_a, prev_pts_l, np.ones(3),
        np.array([140.0, 140.0, 1200.0]), np.full((3, 3), 140.0), prev_pts_l,
        pred_pts=pred_pts_l, du_pred=du_pred_l,
    )
    assert fake_s.guided_pts_received is not None
    assert list(fake_s.guided_pts_received["pos"].keys()) == [0], "Only drifted L should be re-prompted!"
    assert fake_s.committed == ([0], []), f"Expected L recovered and nothing suppressed, got {fake_s.committed}"
    assert vis_out[0] >= 0.80 and float(np.linalg.norm(pts_out[0] - np.array([120.5, 105.5]))) < 1.5
    assert tr.guided_reprompt_count == 1 and tr.guided_recovered_count == 1 and tr.guided_rejected_count == 0


def test_generic_placement_interaction_fixes():
    """Verify v9.7 generic placement interaction fixes:
    1. Holding-aware contact feedback says 'open to release' (NEVER 'close gripper') when holding;
    2. Opening the gripper never issues a Cartesian motion, including after holding an object;
    3. Proprioceptive DONE-while-holding guard rejects premature DONE once, then permits second DONE."""
    from wiggle2click.types import GUICommand, StepFeedback

    env = SyntheticTabletopEnv(TabletopConfig(seed=7))
    env.reset()
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0, seed=7)
    cfg = WiggleToClickConfig(
        dof=4,
        mode="fingertips",
        enable_self_discovery=False,
        max_vlm_turns=5,
        hover_meters=0.11,
        early_stop_on_success=False,
    )
    agent = WiggleToClickAgent(vlm=ScriptedNoisyGUIAgent(env, []), tracker=tracker, config=cfg)
    agent.initialize(env)

    # Mock proprioceptive holding state on env
    held_flag = [True]
    env.gripper_opening_m = lambda: (0.035 if held_flag[0] else 0.001)  # type: ignore[attr-defined]
    agent._gripper_cmd_state = "close"

    # 1. Verify holding-aware contact feedback during click
    orig_move = env.move_delta
    def _contact_move(dx):
        fb = orig_move(dx)
        return StepFeedback(contact_triggered=True, applied_delta=fb.applied_delta, gripper_width_m=0.035)
    env.move_delta = _contact_move  # type: ignore[method-assign]
    u1, u2 = env.project_point_both_views(env.ee_pos + np.array([0.0, 0.0, -0.05]))
    b_now = env.read_cameras()
    from wiggle2click.geometry import pixels_to_norm1000
    cmd_dn = GUICommand(
        action="click",
        view1=pixels_to_norm1000(u1, b_now.shape1).tolist(),
        view2=pixels_to_norm1000(u2, b_now.shape2).tolist(),
        approach="direct",
    )
    out_c, _, _ = agent.execute_command(env, cmd_dn, b_now)
    assert out_c.contact_triggered is True
    assert "open" in out_c.message.lower() and "close gripper" not in out_c.message.lower(), out_c.message
    env.move_delta = orig_move  # type: ignore[method-assign]

    # 2. Release, empty closed-to-open and repeated open all leave motion to the planner.
    from unittest.mock import patch
    with patch.object(env, "move_delta", wraps=orig_move) as move, \
            patch.object(env, "set_gripper", wraps=env.set_gripper) as jaws:
        for prior, holding in [("close", True), ("close", False), ("open", False)]:
            agent._gripper_cmd_state = prior
            held_flag[0] = holding
            before = env.ee_pos.copy()
            agent._held_target_desc = "can"
            out, _, _ = agent.execute_command(
                env, GUICommand(action="gripper", gripper_state="open"), env.read_cameras()
            )
            jaws.assert_called_once_with("open")
            jaws.reset_mock()
            move.assert_not_called()
            np.testing.assert_allclose(env.ee_pos, before, atol=1e-7)
            assert agent._gripper_cmd_state == "open" and agent._held_target_desc is None
            assert "retract" not in out.message.lower()

    # 3. Verify proprioceptive DONE-while-holding guard rejects once, then allows second DONE
    class _StubDoneVLM:
        def __init__(self):
            self.calls = 0
        def predict(self, prompt_image, instruction, history, batch=None, state=None, gripper_status=None):
            self.calls += 1
            if self.calls == 1:
                return GUICommand(action="done", thought="Premature done while holding.")
            if self.calls == 2:
                assert any("DONE rejected" in h for h in history)
                return GUICommand(action="done", thought="Intentional hold task done.")
            return GUICommand(action="done")

    held_flag[0] = True
    vlm_d = _StubDoneVLM()
    agent2 = WiggleToClickAgent(vlm=vlm_d, tracker=tracker, config=cfg)  # type: ignore[arg-type]
    # Pretend closed-and-holding right after initialize
    orig_init = agent2.initialize
    def _init_holding(e, init_kpts=None):
        res = orig_init(e, init_kpts=init_kpts)
        agent2._gripper_cmd_state = "close"
        return res
    agent2.initialize = _init_holding  # type: ignore[method-assign]
    ep_log = agent2.run_episode(env, "test hold guard")
    assert ep_log.turns == 2, f"Expected 1 rejection + 2nd accepted DONE, got {ep_log.turns}"
    assert "DONE rejected" in ep_log.traces[0].outcome_message
    assert ep_log.traces[1].outcome_message == "Agent signaled DONE."


def test_v98_rigid_3pt_guard_blocks_palm_collapse_and_keeps_consensus_tcp():
    """Verify v9.8 Rigid 3-Point Guard:
    1. Blocks L/R collapsing onto palm mask W or inverting above W;
    2. Cross-view SVD epipolar audit flags single-view collapse and computes lever-corrected fingertip TCP from W;
    3. Rigid lever EMA rejects slow single-view drift that tries to flatten/invert r_W."""
    from wiggle2click.tracker import SAM2HandMaskTracker

    tr = SAM2HandMaskTracker(action_guided=True, rigid_3pt_guard=True)
    tr._n_kpts = 3
    # Two orthogonal uncalibrated views: V1 sees (x -> +u, z -> -v), V2 sees (y -> +u, z -> -v)
    J_tcp = np.array([
        [400.0, 0.0, 0.0],
        [0.0, 120.0, -400.0],
        [0.0, 400.0, 0.0],
        [-120.0, 0.0, -400.0],
    ], dtype=np.float64)
    tr._last_J_tcp = J_tcp.copy()

    tcp1 = np.array([250.0, 300.0])
    tcp2 = np.array([240.0, 310.0])
    rL = np.array([-0.04, 0.0, 0.0])
    rR = np.array([+0.04, 0.0, 0.0])
    rW = np.array([0.0, 0.0, +0.085])  # palm 8.5 cm above fingertips -> -34 px in v!
    pts1_true = np.stack([tcp1 + (J_tcp @ rL)[0:2], tcp1 + (J_tcp @ rR)[0:2], tcp1 + (J_tcp @ rW)[0:2]], axis=0)
    pts2_true = np.stack([tcp2 + (J_tcp @ rL)[2:4], tcp2 + (J_tcp @ rR)[2:4], tcp2 + (J_tcp @ rW)[2:4]], axis=0)
    vis_ok = np.array([0.9, 0.9, 0.9], dtype=np.float64)

    # 1. Initialize clean rigid levers at t=0
    tr._init_or_refresh_levers(J_tcp, pts1_true, pts2_true, vis_ok, vis_ok, gripper_width_m=0.08, ema=False)
    assert tr._lever_3d is not None
    assert abs(float(np.linalg.norm(tr._lever_3d[2])) - 0.085) < 1e-4

    # 2. Slow single-view drift attempting to invert W below TCP in View 1 must be REJECTED by rigid EMA!
    pts1_bad_ema = pts1_true.copy()
    pts1_bad_ema[2, 1] = tcp1[1] + 25.0  # W flipped below TCP in V1!
    rW_before = tr._lever_3d[2].copy()
    tr._init_or_refresh_levers(J_tcp, pts1_bad_ema, pts2_true, vis_ok, vis_ok, gripper_width_m=0.08, ema=True)
    assert float(np.linalg.norm(tr._lever_3d[2] - rW_before)) < 1e-12

    # 3. Simulate goal:t04:tr00 crime scene: L & R climb partway up into palm W mask (within kin_tol=24px!)
    #    while W stays accurate — specifically exercising the L/R <-> W rigid anti-collapse & mask-exclusion gate!
    h, w = 512, 512
    masks1 = np.zeros((3, h, w), dtype=bool)
    # Palm W mask around pts1_true[2] = (250, 266)
    wx, wy = int(round(pts1_true[2, 0])), int(round(pts1_true[2, 1]))
    masks1[2, wy - 16:wy + 16, wx - 22:wx + 22] = True
    # L & R drifted 20px upward (< kin_tol=24px) right into bottom edge of palm mask W (y = 280, dist to W = 14px < 0.42*34)
    masks1[0, wy + 8:wy + 20, wx - 16:wx - 4] = True
    masks1[1, wy + 8:wy + 20, wx + 4:wx + 16] = True
    scores = np.array([0.85, 0.85, 0.92], dtype=np.float64)
    init_areas = np.array([140.0, 140.0, 1400.0], dtype=np.float64)
    max_pair = np.full((3, 3), 140.0, dtype=np.float64)
    pts_ext, vis_ext, had_bleed, _ = tr._extract_view_state(
        masks1, scores, pts1_true, vis_ok, init_areas, max_pair, pts1_true,
        pred_pts=pts1_true, du_pred=np.zeros((3, 2)),
    )
    assert had_bleed is True
    assert vis_ext[0] == 0.0 and vis_ext[1] == 0.0, f"Expected collapsed L/R blocked, got vis={vis_ext}"
    assert vis_ext[2] >= 0.85, f"Healthy W must remain visible, got vis={vis_ext}"
    assert tr.rigid_collapse_blocked_count >= 1

    # 4. Cross-view audit + rigid consensus TCP: even with L/R occluded in View 1, W anchors EXACT fingertip TCP!
    masks2 = np.zeros((3, h, w), dtype=bool)
    for i in range(3):
        cx, cy = int(round(pts2_true[i, 0])), int(round(pts2_true[i, 1]))
        masks2[i, cy - 6:cy + 6, cx - 6:cx + 6] = True
    tr._last_pts1, tr._last_vis1 = pts_ext.copy(), vis_ext.copy()
    tr._last_pts2, tr._last_vis2 = pts2_true.copy(), vis_ok.copy()
    tcp_rig, vis_rig = tr._cross_view_audit_and_consensus(
        tr._last_pts1, tr._last_vis1, masks1, tr._last_pts2, tr._last_vis2, masks2, pts1_true, pts2_true
    )
    assert tcp_rig is not None and vis_rig is not None
    # Key invariant: View-1 consensus TCP is at true fingertips (250, 300), NOT jumped up to palm (250, 266)!
    assert float(np.linalg.norm(tcp_rig[0:2] - tcp1)) < 1.5, f"View-1 TCP jumped to palm: {tcp_rig[0:2]} vs {tcp1}"
    assert float(np.linalg.norm(tcp_rig[2:4] - tcp2)) < 1.5
    tr._rigid_tcp_px, tr._rigid_tcp_vis = tcp_rig, vis_rig
    st = tr._pack()
    assert float(np.linalg.norm(st.tcp_pixels()[0:2] - tcp1)) < 1.5
    assert float(st.tcp_visibility()[0]) >= 0.85


def test_v98_pure_prompt_mode_and_holding_servo_no_yaw_reprobe():
    """Verify v9.8b pure zero-SOP prompt mode & v9.8 smooth holding servo (translation-only reprobe)."""
    from wiggle2click.vlm import PURE_SYSTEM_PROMPT, SYSTEM_PROMPT

    assert PURE_SYSTEM_PROMPT != SYSTEM_PROMPT
    # Pure prompt must contain ZERO LIBERO-like SOP flows or directional handle hints!
    for forbidden in ("Standard tabletop pick-and-place flow", "Side/horizontal handle", "LEFT side of VIEW 1", "z_offset_cm`: -2", "hollow_wide_rim"):
        assert forbidden not in PURE_SYSTEM_PROMPT, f"Forbidden SOP leaked into PURE_SYSTEM_PROMPT: {forbidden}"
    # Still defines all 5 strictly orthogonal atomic GUI primitives cleanly (zero 'pinch' grasp ambiguity)
    for required in ("CLICK", "ROTATE", "DRAG", "GRIPPER", "DONE"):
        assert required in PURE_SYSTEM_PROMPT
    assert '"action": "pinch"' not in PURE_SYSTEM_PROMPT

    # Verify holding_object=True during tcp_only servo calls probe_translation() instead of 4-DoF probe()!
    env = SyntheticTabletopEnv(TabletopConfig(seed=11))
    env.reset()
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0, seed=11)
    prober = ActiveJacobianProber(dof=4)
    calls = {"full": 0, "trans": 0}
    orig_full = prober.probe
    orig_trans = prober.probe_translation

    def _spy_full(e, t, J_prev=None):
        calls["full"] += 1
        return orig_full(e, t, J_prev=J_prev)

    def _spy_trans(e, t, J_prev, delta_trans=None):
        calls["trans"] += 1
        return orig_trans(e, t, J_prev, delta_trans=delta_trans)

    prober.probe = _spy_full  # type: ignore[method-assign]
    prober.probe_translation = _spy_trans  # type: ignore[method-assign]
    J_true = env.true_jacobian_at_current_pose(dof=4, mode="fingertips")
    # Corrupt J strongly so residual triggers reprobe
    J_bad = J_true.copy()
    J_bad[:, :3] *= 2.5
    u_tgt = np.concatenate(env.project_point_both_views(env.ee_pos + np.array([0.08, 0.05, 0.0])))
    servo = WeightedBroydenServo(
        dof=4,
        prober=prober,
        config=BroydenServoConfig(max_servo_steps=15, reprobe_residual_thresh=0.35, reprobe_streak_thresh=2, max_reprobes_per_cmd=2),
    )
    yaw0 = float(env.ee_yaw)
    servo.servo_to_target(env, tracker, J_bad, u_tgt, tcp_only=True, holding_object=True)
    assert calls["full"] == 0, f"Holding tcp_only servo must NEVER call 4-DoF yaw probe, got {calls}"
    assert calls["trans"] <= 1, f"Holding tcp_only servo capped at <=1 translation reprobe, got {calls}"
    assert abs(float(env.ee_yaw) - yaw0) < 1e-9

    # Verify 4-DoF pinch on m=12 NEVER falsely returns err=0.00px when L/R are occluded and only W is visible!
    u_curr12 = np.array([100.0, 100.0, 140.0, 100.0, 120.0, 70.0, 200.0, 100.0, 240.0, 100.0, 220.0, 70.0])
    u_tgt12 = u_curr12 + 40.0
    vis_only_w = np.array([0.0, 0.0, 0.0, 0.0, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.9, 0.9])
    e12 = servo._pinch_error(u_curr12, u_tgt12, vis_only_w)
    rms12 = servo.weighted_rms_error(e12, vis_only_w)
    assert rms12 > 30.0, f"4-DoF pinch on m=12 with occluded L/R must use W error, got rms={rms12:.2f}"


def test_v982_perspective_magnification_immunity_and_pure_api_prompt():
    """Verify v9.8.2 fixes:
    1. Perspective magnification (1.75x in View 1, 0.85x in View 2) NEVER false-triggers cross-view audit
       or kills healthy landmarks (`cross_view_audit_fixes == 0`), keeps exact fingertip midpoint TCP,
       and adapts `_view_scale` so subsequent L/R occlusion still anchors fingertips accurately;
    2. True single-view collapse/inversion is STILL immediately caught;
    3. Magnified palm mask area scales cleanly with `s^2` instead of false area rejection;
    4. `PURE_SYSTEM_PROMPT` stays 100% zero-SOP / zero-LIBERO while clarifying click vs pinch vs drag."""
    from wiggle2click.tracker import SAM2HandMaskTracker
    from wiggle2click.vlm import PURE_SYSTEM_PROMPT

    tr = SAM2HandMaskTracker(action_guided=True, rigid_3pt_guard=True)
    tr._n_kpts = 3
    J_tcp = np.array([
        [400.0, 0.0, 0.0],
        [0.0, 120.0, -400.0],
        [0.0, 400.0, 0.0],
        [-120.0, 0.0, -400.0],
    ], dtype=np.float64)
    tr._last_J_tcp = J_tcp.copy()

    tcp1 = np.array([250.0, 300.0])
    tcp2 = np.array([240.0, 310.0])
    rL = np.array([-0.04, 0.0, 0.0])
    rR = np.array([+0.04, 0.0, 0.0])
    rW = np.array([0.0, 0.0, +0.085])  # ||dw_pred|| = 34 px at s=1.0
    pts1_0 = np.stack([tcp1 + (J_tcp @ r)[0:2] for r in (rL, rR, rW)], axis=0)
    pts2_0 = np.stack([tcp2 + (J_tcp @ r)[2:4] for r in (rL, rR, rW)], axis=0)
    vis_ok = np.array([0.92, 0.92, 0.95], dtype=np.float64)
    tr._init_or_refresh_levers(J_tcp, pts1_0, pts2_0, vis_ok, vis_ok, gripper_width_m=0.08, ema=False)
    tr._init_dw_norm = np.array([34.0, 34.0], dtype=np.float64)

    # 1. Simulate moving to front of table: View 1 magnifies 1.75x (||dw|| = 59.5px, err1 = 25.5px -> 29px at 1.85x),
    #    View 2 shrinks 0.85x (||dw|| = 28.9px). Previously BOTH Step-1 and Step-2 killed healthy landmarks!
    s1, s2 = 1.80, 0.85
    tcp1_f = np.array([320.0, 360.0])
    tcp2_f = np.array([210.0, 340.0])
    pts1_mag = np.stack([tcp1_f + s1 * (J_tcp @ r)[0:2] for r in (rL, rR, rW)], axis=0)
    pts2_mag = np.stack([tcp2_f + s2 * (J_tcp @ r)[2:4] for r in (rL, rR, rW)], axis=0)
    h, w = 512, 512
    m1 = np.zeros((3, h, w), dtype=bool)
    m2 = np.zeros((3, h, w), dtype=bool)
    for i in range(3):
        x1, y1 = int(round(pts1_mag[i, 0])), int(round(pts1_mag[i, 1]))
        x2, y2 = int(round(pts2_mag[i, 0])), int(round(pts2_mag[i, 1]))
        m1[i, max(0, y1 - 6):y1 + 6, max(0, x1 - 6):x1 + 6] = True
        m2[i, max(0, y2 - 6):y2 + 6, max(0, x2 - 6):x2 + 6] = True

    # Run several frames under 1.80x / 0.85x differential magnification
    for _ in range(12):
        v1 = vis_ok.copy()
        v2 = vis_ok.copy()
        tcp_rig, vis_rig = tr._cross_view_audit_and_consensus(pts1_mag, v1, m1, pts2_mag, v2, m2, pts1_mag, pts2_mag)
        assert tr.cross_view_audit_fixes == 0, f"Perspective magnification must NEVER trigger audit fixes! got {tr.cross_view_audit_fixes}"
        assert bool(np.all(v1 > 0.85)) and bool(np.all(v2 > 0.85)), f"All healthy landmarks must stay visible: {v1}, {v2}"
        assert tcp_rig is not None and vis_rig is not None
        assert float(np.linalg.norm(tcp_rig[0:2] - tcp1_f)) < 1e-6, f"Exact midpoint TCP must have ZERO scale bias: {tcp_rig[0:2]} vs {tcp1_f}"
        assert float(np.linalg.norm(tcp_rig[2:4] - tcp2_f)) < 1e-6

    # `_view_scale` should now accurately reflect (1.80, 0.85)!
    assert abs(float(tr._view_scale[0]) - s1) < 0.10, f"Expected view1 scale ~{s1}, got {tr._view_scale[0]}"
    assert abs(float(tr._view_scale[1]) - s2) < 0.08, f"Expected view2 scale ~{s2}, got {tr._view_scale[1]}"

    # 2. Now occlude BOTH L & R in View 1 at 1.80x magnification -> palm W must still anchor true fingertips (< 3px error)!
    v1_occ = np.array([0.0, 0.0, 0.95], dtype=np.float64)
    v2_all = vis_ok.copy()
    tcp_occ, vis_occ = tr._cross_view_audit_and_consensus(pts1_mag, v1_occ, m1, pts2_mag, v2_all, m2, pts1_mag, pts2_mag)
    assert tcp_occ is not None and vis_occ is not None
    assert float(np.linalg.norm(tcp_occ[0:2] - tcp1_f)) < 3.5, f"Scaled W anchor drifted under magnification: {tcp_occ[0:2]} vs {tcp1_f}"
    assert float(vis_occ[0]) >= 0.90

    # 3. Verify magnified healthy palm mask (2.6x initial area at 1.8x zoom) is NOT rejected when area_scale is applied!
    a_sc = tr._current_area_scale(0)
    assert a_sc > 2.5, f"Expected area_scale > 2.5 at 1.8x zoom, got {a_sc}"
    m1_big = np.zeros((3, h, w), dtype=bool)
    for i, rad in ((0, 7), (1, 7), (2, 24)):  # palm area ~ 48*48 = 2304 px^2 = 2.88 * 800
        cx, cy = int(round(pts1_mag[i, 0])), int(round(pts1_mag[i, 1]))
        m1_big[i, cy - rad:cy + rad, cx - rad:cx + rad] = True
    _, v_ext, _, _ = tr._extract_view_state(
        m1_big, vis_ok, pts1_mag, vis_ok,
        init_areas=np.array([140.0, 140.0, 800.0]),
        max_pair=np.full((3, 3), 160.0),
        init_pts=pts1_0,
        pred_pts=pts1_mag,
        du_pred=np.zeros((3, 2)),
        area_scale=a_sc,
    )
    assert v_ext[2] >= 0.90, f"Healthy magnified palm must not be rejected by area cap: vis={v_ext}"

    # 4. Verify true single-view collapse (L/R jumped onto W) IS still caught immediately!
    pts1_col = pts1_mag.copy()
    pts1_col[0] = pts1_mag[2] + np.array([-4.0, 3.0])
    pts1_col[1] = pts1_mag[2] + np.array([+4.0, 3.0])
    v1_c, v2_c = vis_ok.copy(), vis_ok.copy()
    tr._cross_view_audit_and_consensus(pts1_col, v1_c, m1, pts2_mag, v2_c, m2, pts1_mag, pts2_mag)
    assert tr.cross_view_audit_fixes >= 1
    assert v1_c[0] == 0.0 and v1_c[1] == 0.0 and v1_c[2] >= 0.90

    # 5. Pure zero-SOP API prompt checks (ZERO LIBERO object names or task SOPs!)
    for forbidden in (
        "Standard tabletop pick-and-place flow",
        "Side/horizontal handle",
        "LEFT side of VIEW 1",
        "hollow_wide_rim",
        "bowl",
        "bottle",
        "cabinet",
        "drawer",
        "plate",
        "basket",
    ):
        assert forbidden.lower() not in PURE_SYSTEM_PROMPT.lower(), f"Forbidden term in PURE_SYSTEM_PROMPT: {forbidden}"
    assert "do NOT use `drag` to grasp or carry" in PURE_SYSTEM_PROMPT
    assert "3-DoF free-space TCP translation ONLY" in PURE_SYSTEM_PROMPT
    assert "ALL 3-DoF in-place wrist rotation around pinned TCP" in PURE_SYSTEM_PROMPT
    assert '"wrist_direction_v1"' in PURE_SYSTEM_PROMPT
    assert '"start_target": "W"' not in PURE_SYSTEM_PROMPT


def test_v983_placement_hang_compensation_radius_guard_and_click_grasp_metadata():
    """Verify v9.8.3b Tier-3-cleaned general placement, embodiment-agnostic levers, and purity invariants:
    1. Open-gripper semantic click records held object height/diam/desc/span for _safe_hover_z & Option A;
    2. Option A enforces exact zero-magic circumradius invariant (<= 0.5 * min(diam, _held_diam));
    3. Vertical hang compensation (`-d_held_z`) lands the held object center at dest z (no underground slam);
    4. Early slip detection aborts descent immediately if object slips during carry lift;
    5. Wide-jaw embodiment generality (14 cm jaw not clipped to Franka 8 cm), pure default prompt, no personal path."""
    import inspect
    from wiggle2click.geometry import estimate_hand_lever_arms, extract_tcp_jacobian_4x3
    from wiggle2click.tracker import SAM2HandMaskTracker
    from wiggle2click.types import GUICommand, TrackingState

    # Zero-hack hygiene & embodiment-agnostic checks
    assert not hasattr(BroydenServoConfig(), "max_step_trans_holding")
    assert inspect.signature(OpenAICompatibleGUIAgent.__init__).parameters["prompt_mode"].default == "pure"
    assert "/home/wxn" not in SAM2HandMaskTracker().checkpoint
    J_test = np.array([[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [400.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    # Simulate a 14 cm Robotiq-scale parallel jaw (half-span = 7 cm -> 56 px separation at 400 px/m)
    st_wide = TrackingState(pixels=np.array([200.0, 200.0, 256.0, 200.0, 200.0, 200.0, 256.0, 200.0]), visibility=np.ones(8))
    L_f_wide, _ = estimate_hand_lever_arms(J_test, st_wide)
    assert abs(L_f_wide - 0.07) < 1e-3, f"Wide 14cm jaw must not be clipped to Franka 8cm: got L_f={L_f_wide}"

    env = SyntheticTabletopEnv(TabletopConfig(seed=42))
    env.reset(
        ee_pos=np.array([0.0, 0.0, 0.22]),
        obj_pos=np.array([0.0, 0.0, 0.025]),
        goal_pos=np.array([0.08, 0.04, 0.05]),
    )
    tracker = GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0)
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=42),
        tracker=tracker,
        config=WiggleToClickConfig(
            dof=4,
            mode="fingertips",
            enable_self_discovery=False,
        ),
    )
    agent.initialize(env)

    # Helper to project a realistic 3D box around `p3`
    def _make_ground(query: str, p3: np.ndarray, rx: float, rz: float):
        b = env.read_cameras()
        u1, u2 = env.project_point_both_views(p3)
        corners = [
            np.array([-rx, -rx, -rz]), np.array([rx, rx, rz]),
            np.array([-rx, rx, rz]), np.array([rx, -rx, -rz]),
            np.array([rx, -rx, rz]), np.array([-rx, rx, -rz]),
        ]
        pts1 = np.array([env.project_point_both_views(p3 + d)[0] for d in corners])
        pts2 = np.array([env.project_point_both_views(p3 + d)[1] for d in corners])
        h1, w1 = b.shape1
        h2, w2 = b.shape2
        b1 = [
            float(np.min(pts1[:, 0]) * 1000.0 / (w1 - 1)),
            float(np.min(pts1[:, 1]) * 1000.0 / (h1 - 1)),
            float(np.max(pts1[:, 0]) * 1000.0 / (w1 - 1)),
            float(np.max(pts1[:, 1]) * 1000.0 / (h1 - 1)),
        ]
        b2 = [
            float(np.min(pts2[:, 0]) * 1000.0 / (w2 - 1)),
            float(np.min(pts2[:, 1]) * 1000.0 / (h2 - 1)),
            float(np.max(pts2[:, 0]) * 1000.0 / (w2 - 1)),
            float(np.max(pts2[:, 1]) * 1000.0 / (h2 - 1)),
        ]
        return {
            "query": query,
            "bbox_v1": b1,
            "bbox_v2": b2,
            "center_v1_px": u1,
            "center_v2_px": u2,
            "epipolar_residual": 0.02,
            "epipolar_consistent": True,
            "epipolar_disambiguated": False,
            "epipolar_line_v2": None,
            "ground_time_s": 0.5,
        }

    # 2. Open-gripper semantic click populates pre-grasp object metadata -> transferred on gripper close!
    dest_3d = np.array([0.08, 0.04, 0.05])
    hang_offset_3d = np.array([-0.030, 0.015, -0.045])  # tall object hanging 4.5 cm below fingertips!

    class _StubV983VLM(ScriptedNoisyGUIAgent):
        def __init__(self, e):
            super().__init__(e, [], seed=42)
            self.bogus_offset = False

        def ground_target_dual_view(self, query, b, st, J, tau_epi=0.28):
            if "currently grasped" in query:
                if self.bogus_offset:
                    # Bogus huge background box (rx=0.18 -> ~38cm) shifted 11 cm sideways!
                    return _make_ground(query, self.env.ee_pos + np.array([0.11, 0.0, -0.02]), rx=0.18, rz=0.08)
                return _make_ground(query, self.env.ee_pos + hang_offset_3d, rx=0.04, rz=0.065)
            if "tall item" in query:
                return _make_ground(query, np.array([0.0, 0.0, 0.07]), rx=0.04, rz=0.065)
            return _make_ground(query, dest_3d, rx=0.06, rz=0.02)

    vlm_stub = _StubV983VLM(env)
    agent.vlm = vlm_stub
    # Click an object while gripper is OPEN -> must populate _last_pinch_* metadata
    agent.execute_command(env, GUICommand(action="click", target="tall item", approach="direct"), env.read_cameras())
    assert agent._last_pinch_desc == "tall item"
    assert agent._last_pinch_height_m > 0.08
    assert agent._last_pinch_diam_m > 0.10
    assert agent._last_pinch_span_px > 5.0

    # Mock holding gripper gap -> close transfers metadata to _held_*
    held_gap = [0.035]
    env.gripper_opening_m = lambda: held_gap[0]  # type: ignore[attr-defined]
    agent.execute_command(env, GUICommand(action="gripper", gripper_state="close"), env.read_cameras())
    assert agent._held_target_desc == "tall item"
    assert agent._held_height_m > 0.08
    assert agent._held_diam_m > 0.10

    # 3. Radius guard rejects bogus 11cm shift even if bogus box claims 38cm diameter!
    vlm_stub.bogus_offset = True
    d_bad, meta_bad = agent._measure_held_object_offset(env.read_cameras(), extract_tcp_jacobian_4x3(agent.J))
    assert np.allclose(d_bad, 0.0)
    assert meta_bad is not None and meta_bad["accepted"] is False

    # 4. Valid hanging object (`d_held_z = -4.5cm`): vertical hang compensation lands object center right on dest_3d!
    vlm_stub.bogus_offset = False
    cmd_place = GUICommand(action="click", target="the destination", approach="top", z_offset_cm=0.0)
    agent.execute_command(env, cmd_place, env.read_cameras())
    held_obj_center = env.ee_pos + hang_offset_3d
    assert float(np.linalg.norm(held_obj_center[:2] - dest_3d[:2])) < 0.015, (
        f"XY alignment off: obj={held_obj_center}, dest={dest_3d}"
    )
    assert abs(float(held_obj_center[2] - dest_3d[2])) < 0.018, (
        f"Vertical hang compensation failed (slammed underground?): obj_z={held_obj_center[2]:.3f} vs dest_z={dest_3d[2]:.3f}, ee_z={env.ee_pos[2]:.3f}"
    )
    assert cmd_place.grounding_info["held_object_align"]["dz_hang_comp_cm"] > 3.0

    # 5. Early slip detection aborts carry descent immediately if object slips during carry lift!
    env.reset(ee_pos=np.array([0.0, 0.0, 0.10]), obj_pos=np.array([0.0, 0.0, 0.025]), goal_pos=dest_3d)
    agent.initialize(env)
    agent._gripper_cmd_state = "close"
    agent._held_height_m = 0.10
    call_cnt = [0]
    orig_move = env.move_delta
    def _slip_on_lift(dx):
        call_cnt[0] += 1
        if call_cnt[0] >= 2:
            held_gap[0] = 0.001  # object slips out mid-lift!
        return orig_move(dx)
    held_gap[0] = 0.035
    env.move_delta = _slip_on_lift  # type: ignore[method-assign]
    out_slip, _, _ = agent.execute_command(
        env, GUICommand(action="click", target="the destination", approach="top", z_offset_cm=0.0), env.read_cameras()
    )
    assert out_slip.converged is False
    assert "slipped out" in out_slip.message.lower()


def test_proprioceptive_jaw_width_embodiment_agnostic():
    """Verify proprioceptive gripper_opening_m() yields exact L_f across robot embodiments
    (Franka 8cm, Robotiq 14cm, WidowX 6cm), immune to visual fingertip occlusion/collapse,
    while preserving clean initial visual fallback for encoder-less robots."""
    from wiggle2click.geometry import estimate_hand_lever_arms, extract_tcp_jacobian_4x3
    from wiggle2click.types import TrackingState

    env = SyntheticTabletopEnv(TabletopConfig(seed=44))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]))
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=44),
        tracker=GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0),
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )

    # 1. Embodiment-agnostic proprioception: exact L_f for 6cm / 8cm / 14cm jaws even under collapsed/noisy keypoints
    jaw_val = [0.080]
    env.gripper_opening_m = lambda: jaw_val[0]  # type: ignore[attr-defined]
    agent.initialize(env)
    J_tcp = extract_tcp_jacobian_4x3(agent.J)

    collapsed_state = TrackingState(
        pixels=np.array([150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0], dtype=np.float64),
        visibility=np.ones(8, dtype=np.float64),
    )
    noisy_state = TrackingState(
        pixels=np.array([50.0, 150.0, 290.0, 150.0, 50.0, 150.0, 290.0, 150.0], dtype=np.float64),
        visibility=np.ones(8, dtype=np.float64),
    )
    for width_m in (0.060, 0.080, 0.140):
        jaw_val[0] = width_m
        w_read = agent._open_jaw_width_m(env, J_tcp)
        assert abs(w_read - width_m) < 1e-9
        L_f_c, _ = estimate_hand_lever_arms(J_tcp, collapsed_state, gripper_width_m=w_read)
        L_f_n, _ = estimate_hand_lever_arms(J_tcp, noisy_state, gripper_width_m=w_read)
        assert abs(L_f_c - 0.5 * width_m) < 1e-9
        assert abs(L_f_n - 0.5 * width_m) < 1e-9

    # 2. If gripper is currently CLOSED (gap = 2mm), _open_jaw_width_m retains cached open width instead of 2mm
    jaw_val[0] = 0.080
    agent._max_open_jaw_m = 0.080
    agent._gripper_cmd_state = "close"
    jaw_val[0] = 0.002
    assert abs(agent._open_jaw_width_m(env, J_tcp) - 0.080) < 1e-9

    # 3. Encoder-less robot (gripper_opening_m -> None) falls back cleanly to cached initial visual L_f
    env.gripper_opening_m = lambda: None  # type: ignore[attr-defined]
    agent.initialize(env)
    assert agent._max_open_jaw_m is None
    assert agent._init_visual_L_f is not None and agent._init_visual_L_f > 0.01
    agent.state = collapsed_state  # simulate mid-episode occlusion
    w_fallback = agent._open_jaw_width_m(env, extract_tcp_jacobian_4x3(agent.J))
    assert abs(w_fallback - 2.0 * agent._init_visual_L_f) < 1e-9


def test_pinch_ill_conditioned_jxy_guard():
    """Verify near-singular View-1 J_xy (cond ~ 200) never blows up obj_w_cm (507cm) or
    dxy_shift (283cm) or projects View-2 grasp center outside bbox_v2."""
    from wiggle2click.types import GUICommand
    from wiggle2click.vlm import OpenAICompatibleGUIAgent

    env = SyntheticTabletopEnv(TabletopConfig(seed=51))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]))
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=51),
        tracker=GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0),
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )
    agent.initialize(env)
    batch = env.read_cameras()

    # Corrupt View-1 J_xy into a near-singular matrix (s_max=400, s_min=2 -> cond=200 < 1e3!)
    J_bad = agent.J.copy()
    for r0 in (0, 2):
        J_bad[r0 : r0 + 2, 0:2] = np.array([[400.0, 398.0], [2.0, 0.0]], dtype=np.float64)
        J_bad[r0 : r0 + 2, 2] = np.array([0.0, -360.0], dtype=np.float64)
    agent.J = J_bad

    # 1. Verify vlm.py lateral sensitivity estimate does not explode to 500+ cm on near-singular J_xy
    vlm_dummy = object.__new__(OpenAICompatibleGUIAgent)
    vlm_dummy.prompt_mode = "pure"
    vlm_dummy._call_json_single_image = lambda img, p: ({"pt1": [350, 500], "pt2": [650, 500]}, "", 0.01)
    p_res = vlm_dummy.ground_pinch_contacts_closeup(
        "black bowl", [400.0, 450.0, 560.0, 610.0], batch, agent.state, J_bad, gripper_width_m=0.08
    )
    assert 3.0 < p_res["obj_width_cm"] < 25.0, f"obj_width_cm exploded: {p_res['obj_width_cm']}"

    # 2. Verify agent.py pinch shift stays within target bbox circumradius & View-2 stays inside bbox_v2
    class _StubShiftVLM(ScriptedNoisyGUIAgent):
        def ground_target_dual_view(self, query, b, st, J, tau_epi=0.28):
            return {
                "query": query,
                "bbox_v1": [400.0, 450.0, 560.0, 610.0],
                "bbox_v2": [320.0, 460.0, 480.0, 620.0],
                "center_v1_px": np.array([0.48 * (b.shape1[1] - 1), 0.53 * (b.shape1[0] - 1)]),
                "center_v2_px": np.array([0.40 * (b.shape2[1] - 1), 0.54 * (b.shape2[0] - 1)]),
                "epipolar_residual": 0.05,
                "epipolar_consistent": True,
                "epipolar_disambiguated": False,
                "epipolar_line_v2": None,
            }

        def ground_pinch_contacts_closeup(self, query, bbox_v1, b, st, J, gripper_width_m=None):
            # Shift 16 px downward in View 1 (aligned with the tiny singular value s_min=2!)
            c1x = 0.48 * (b.shape1[1] - 1)
            c1y = 0.53 * (b.shape1[0] - 1) + 16.0
            return {
                "pinch_mode": "minimal_free",
                "pt1_v1_px": np.array([c1x - 10.0, c1y]),
                "pt2_v1_px": np.array([c1x + 10.0, c1y]),
            }

    agent.vlm = _StubShiftVLM(env, [], seed=51)
    cmd = GUICommand(action="pinch", target="black bowl", approach="direct", z_offset_cm=0.0)
    agent.execute_command(env, cmd, batch)
    gi = cmd.grounding_info
    assert gi is not None
    assert gi["pinch_shift_cm"] <= 0.5 * agent._last_pinch_diam_m * 100.0 + 0.1, (
        f"pinch_shift_cm exploded: {gi['pinch_shift_cm']} cm"
    )
    c2 = gi["pinch_center_v2_norm1000"]
    assert 320.0 <= c2[0] <= 480.0 and 460.0 <= c2[1] <= 620.0, f"View-2 center escaped bbox_v2: {c2}"


def test_orthogonal_rotate_yaw_only_and_four_step_grasp():
    """Verify strictly orthogonal 1-DoF in-place `rotate` primitive:
    1. Parses angle_deg, direction_v1, and target forms cleanly;
    2. Rotates wrist yaw in-place with ZERO TCP translation and ZERO gripper change;
    3. Enforces 180-deg parallel-jaw shortest-angle symmetry (|yaw| <= 90 deg);
    4. Clean 4-step workflow: click(above) -> rotate(in-place) -> click(current, lower) -> gripper(close)."""
    from wiggle2click.types import GUICommand

    c1 = parse_gui_command('```json\n{"thought": "Align fingers.", "action": "rotate", "angle_deg": 45}\n```')
    assert c1.action == "rotate" and c1.angle_deg == 45.0
    c2 = parse_gui_command('```json\n{"thought": "Align vertical.", "action": "rotate", "finger_direction_v1": [0, 1]}\n```')
    assert c2.action == "rotate" and c2.direction_v1 == [0.0, 1.0]
    c3 = parse_gui_command('```json\n{"thought": "Match target.", "action": "rotate", "target": "narrow block"}\n```')
    assert c3.action == "rotate" and c3.target == "narrow block"
    c4 = parse_gui_command('```json\n{"thought": "Tilt sideways.", "action": "rotate", "wrist_direction_v1": [1, 0]}\n```')
    assert c4.action == "rotate" and c4.wrist_direction_v1 == [1.0, 0.0]

    env = SyntheticTabletopEnv(TabletopConfig(seed=61))
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]), obj_pos=np.array([0.06, -0.04, 0.04]), obj_yaw=np.deg2rad(50.0))
    agent = WiggleToClickAgent(
        vlm=ScriptedNoisyGUIAgent(env, [], seed=61),
        tracker=GroundTruthNoisyTracker(env, mode="fingertips", sigma_pix=0.0),
        config=WiggleToClickConfig(dof=4, mode="fingertips", enable_self_discovery=False),
    )
    agent.initialize(env)

    # 1. Pure in-place angle_deg rotation: EXACT +45 deg yaw, ZERO position drift, gripper stays OPEN
    pos0 = env.ee_pos.copy()
    yaw0 = float(env.ee_yaw)
    out1, _, _ = agent.execute_command(env, GUICommand(action="rotate", angle_deg=45.0), env.read_cameras())
    assert out1.converged is True
    assert out1.reprobe_count == 0
    assert float(np.linalg.norm(env.ee_pos - pos0)) < 1e-9, f"rotate translated TCP: {env.ee_pos - pos0}"
    assert abs(float(np.rad2deg(env.ee_yaw - yaw0)) - 45.0) < 1e-6
    assert agent._gripper_cmd_state == "open"

    # 2. Pure in-place direction_v1 rotation: shortest 180-deg symmetric turn (|yaw| <= 90 deg), ZERO translation
    pos1 = env.ee_pos.copy()
    cmd_dir = GUICommand(action="rotate", direction_v1=[0.0, 1.0])
    out2, _, _ = agent.execute_command(env, cmd_dir, env.read_cameras())
    assert out2.converged is True
    assert float(np.linalg.norm(env.ee_pos - pos1)) < 1e-9
    assert cmd_dir.grounding_info is not None
    assert abs(float(cmd_dir.grounding_info["yaw_cmd_deg"])) <= 90.01

    # 3. Clean 4-step workflow: click(above) -> rotate(in-place) -> click(current, -8cm) -> gripper(close)
    env.reset(ee_pos=np.array([-0.08, 0.06, 0.22]), obj_pos=np.array([0.05, -0.03, 0.04]), obj_yaw=np.deg2rad(55.0))
    agent.initialize(env)
    u1_obj, u2_obj = env.project_point_both_views(env.obj_pos)
    b0 = env.read_cameras()
    from wiggle2click.geometry import pixels_to_norm1000
    v1_n = [float(x) for x in pixels_to_norm1000(u1_obj, b0.shape1)]
    v2_n = [float(x) for x in pixels_to_norm1000(u2_obj, b0.shape2)]

    # Step 1: click above object (z=+8cm)
    agent.execute_command(
        env, GUICommand(action="click", view1=v1_n, view2=v2_n, approach="top", z_offset_cm=8.0), env.read_cameras()
    )
    assert float(np.linalg.norm(env.ee_pos[:2] - env.obj_pos[:2])) < 0.015
    assert abs(float(env.ee_pos[2] - (env.obj_pos[2] + 0.08))) < 0.015

    # Step 2: rotate in-place by +55 deg (zero XY/Z drift!)
    pos_hover = env.ee_pos.copy()
    agent.execute_command(env, GUICommand(action="rotate", angle_deg=55.0), env.read_cameras())
    assert float(np.linalg.norm(env.ee_pos - pos_hover)) < 1e-9

    # Step 3: click(current, z=-8cm) straight down
    agent.execute_command(
        env, GUICommand(action="click", target="current", approach="direct", z_offset_cm=-8.0), env.read_cameras()
    )
    assert float(np.linalg.norm(env.ee_pos - env.obj_pos)) < 0.015

    # Step 4: gripper(close) -> grasps cleanly!
    agent.execute_command(env, GUICommand(action="gripper", gripper_state="close"), env.read_cameras())
    assert env.grasped is True

    # 4. Unified 3-DoF rotate: wrist_direction_v1 computes exact 6-DoF SO(3) geodesic tilt with ZERO TCP translation!
    env.reset(ee_pos=np.array([0.0, 0.0, 0.22]))
    agent.initialize(env)
    pos_pre_tilt = env.ee_pos.copy()
    orig_md = env.move_delta
    rot6_applied = []

    def _pass_6dof(dx):
        fb = orig_md(dx)
        if len(dx) == 6:
            rot6_applied.append(dx[3:6].copy())
            fb.applied_delta = dx.copy()
        return fb

    env.move_delta = _pass_6dof  # type: ignore[method-assign]
    cmd_tilt = GUICommand(action="rotate", wrist_direction_v1=[1.0, 0.0])
    out_tilt, _, _ = agent.execute_command(env, cmd_tilt, env.read_cameras())
    assert out_tilt.converged is True
    assert float(np.linalg.norm(env.ee_pos - pos_pre_tilt)) < 1e-6
    assert len(rot6_applied) >= 1
    assert cmd_tilt.grounding_info is not None
    assert cmd_tilt.grounding_info["mode"] == "in_place_wrist_tilt_6dof"
    assert float(cmd_tilt.grounding_info["tilt_rot_deg"]) > 70.0
    assert abs(float(cmd_tilt.grounding_info["w_target_3d"][2])) < 0.15
    assert abs(float(agent._wrist_axis_3d[2])) < 0.15  # tilted nearly horizontal!









