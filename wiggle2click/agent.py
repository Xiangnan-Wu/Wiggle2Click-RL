"""End-to-end Wiggle-to-Click Agent orchestrating self-discovery, probing, epipolar checks, and servoing."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional
import numpy as np

from wiggle2click import execution as ex
from wiggle2click.discovery import (
    _deterministic,
    DiscoveryConfig,
    reanchor_held_hand_by_wiggle,
    reanchor_open_fingertips_in_place,
    self_discover_fingertips,
    self_discover_hand_keypoints,
    self_discover_tcp,
    self_discover_tool_tip,
)
from wiggle2click.geometry import (
    ActiveJacobianProber,
    ProbeConfig,
    compute_epipolar_line_view2,
    compute_hover_target,
    epipolar_consistency_check,
    estimate_hand_lever_arms,
    extract_tcp_jacobian_4x3,
    norm1000_to_pixels,
    pixels_to_norm1000,
    resolve_pinch_symmetry,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import BaseMultiViewTracker, LucasKanadeTracker, RigidHandFlowTracker, SAM2HandMaskTracker
from wiggle2click.types import CameraBatch, GUICommand, ServoOutcome, TrackingState
from wiggle2click.vlm import BaseGUIAgent, render_cursor_overlay
from wiggle2click.wrist import WristPlane


@dataclass
class WiggleToClickConfig:
    """Top-level agent configuration."""

    dof: int = 4                           # 3 (TCP / tool tip), 4 (x, y, z, yaw), or 6 (full 6-DoF)
    mode: str = "fingertips"               # "fingertips", "hand_keypoints", "tcp", or "tool_tip"
    max_vlm_turns: int = 12
    tau_epi: float = 0.28                  # zero-calib SVD epipolar hallucination threshold
    hover_meters: float = 0.08             # camera-agnostic vertical pre-grasp offset via J[:, 2]
    pure_air_avoidance: bool = False       # Option 1: zero rule-based hover/arch/z_offset; learned air-point obstacle avoidance
    pinch_pad_depth_m: float = 0.012       # generic finger-pad center-to-tip depth offset on grounded pinch
    unocclude_yaw_deg: float = 35.0        # wrist separation angle during hand_keypoints self-discovery
    enable_epipolar_check: bool = True
    enable_self_discovery: bool = True
    track_wrist_handle: bool = False       # track 3rd yellow wrist handle W (m=12) for Scheme A 6-DoF W-drag
    draw_coord_grid: bool = False
    early_stop_on_success: bool = False    # stop turn loop immediately once simulator reports success
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    servo: BroydenServoConfig = field(default_factory=BroydenServoConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)


@dataclass
class TurnTrace:
    """Full auditable record of a single multi-turn CUA decision + physical execution."""

    turn: int
    prompt_text: str = ""
    raw_reasoning: str = ""
    raw_content: str = ""
    thought: str = ""
    action: str = ""
    command: dict = field(default_factory=dict)
    grounding_info: Optional[dict] = None
    gripper_status_before: str = ""
    cursor_before_norm1000: dict = field(default_factory=dict)
    cursor_after_norm1000: dict = field(default_factory=dict)
    outcome_message: str = ""
    converged: bool = False
    contact_triggered: bool = False
    epipolar_rejected: bool = False
    epipolar_residual: float = 0.0
    servo_steps: int = 0
    servo_iterations: int = 0
    exit_reason: str = "not_servo"
    executor: dict = field(default_factory=dict)
    final_pixel_error: float = 0.0
    reprobe_count: int = 0
    vlm_time_s: float = 0.0
    sim_steps_after: int = 0
    is_success_after: bool = False
    parse_error: Optional[str] = None


@dataclass
class EpisodeLog:
    """Structured telemetry recorded across one full Wiggle-to-Click episode."""

    instruction: str
    turns: int = 0
    total_servo_steps: int = 0
    total_reprobes: int = 0
    epipolar_rejections: int = 0
    commands: list[GUICommand] = field(default_factory=list)
    outcomes: list[ServoOutcome] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    traces: list[TurnTrace] = field(default_factory=list)
    initial_jacobian: Optional[np.ndarray] = None
    final_jacobian: Optional[np.ndarray] = None


class WiggleToClickAgent:
    """Minimalist Robot-Use Agent collapsing 4/6-DoF robot control into 2D Computer-Use.

    Zero camera calibration, zero depth sensor, zero URDF, zero model training required.
    """

    def __init__(
        self,
        vlm: BaseGUIAgent,
        tracker: Optional[BaseMultiViewTracker] = None,
        config: Optional[WiggleToClickConfig] = None,
    ):
        self.vlm = vlm
        self.config = config or WiggleToClickConfig()
        self.tracker = tracker or LucasKanadeTracker()
        from wiggle2click.calibrated import CalibratedHand
        if isinstance(self.tracker, CalibratedHand):
            self.config.enable_self_discovery = False
            self.prober = self.tracker
        else:
            self.prober = ActiveJacobianProber(dof=self.config.dof, config=self.config.probe)
        self.servo = WeightedBroydenServo(
            dof=self.config.dof,
            prober=self.prober,
            config=self.config.servo,
        )
        # Planner history is part of the policy input; opt in to new text separately.
        self.servo.legacy_feedback = os.getenv("WIGGLE_SERVO_FEEDBACK_V2") != "1"
        self.J: Optional[np.ndarray] = None
        self.state: Optional[TrackingState] = None
        self._gripper_cmd_state: str = "open"
        self._was_holding: bool = False
        self._last_pinch_height_m: float = 0.0
        self._held_height_m: float = 0.0
        self._last_pinch_diam_m: float = 0.0
        self._held_diam_m: float = 0.0
        self._last_pinch_desc: Optional[str] = None
        self._last_pinch_span_px: float = 0.0
        self._held_target_desc: Optional[str] = None
        self._held_span_px: float = 0.0
        self._max_open_jaw_m: Optional[float] = None
        self._init_visual_L_f: Optional[float] = None
        self._wrist_axis_3d: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self._done_holding_guard_used: bool = False
        self._target_cb: Optional[Callable[[str, Optional[np.ndarray], Optional[dict]], None]] = None

    def _current_wrist_axis_3d(self, J_tcp: np.ndarray) -> np.ndarray:
        """Current 3D unit vector pointing from TCP -> wrist W (visually grounded via W - TCP when visible)."""
        w_fallback = self._wrist_axis_3d / (float(np.linalg.norm(self._wrist_axis_3d)) + 1e-9)
        if self.state is not None and self.state.pixels.shape[0] == 12:
            u_tcp = self.state.tcp_pixels()
            u_w = np.concatenate([self.state.pixels[4:6], self.state.pixels[10:12]])
            vis_tcp = self.state.tcp_visibility()
            vis_w = np.array([
                min(float(vis_tcp[0]), float(self.state.visibility[4])),
                min(float(vis_tcp[1]), float(self.state.visibility[5])),
                min(float(vis_tcp[2]), float(self.state.visibility[10])),
                min(float(vis_tcp[3]), float(self.state.visibility[11])),
            ], dtype=np.float64)
            if float(np.min(vis_w)) > 0.25 and float(np.linalg.norm(u_w - u_tcp)) > 8.0:
                w_vis = np.linalg.lstsq(J_tcp, u_w - u_tcp, rcond=None)[0]
                wn = float(np.linalg.norm(w_vis))
                if wn > 1e-4:
                    w_vis = w_vis / wn
                    if float(np.dot(w_vis, w_fallback)) > 0.65:
                        return w_vis
        return w_fallback

    def _emit_target(
        self,
        phase: str,
        target_px: Optional[np.ndarray],
        grounding_info: Optional[dict] = None,
    ) -> None:
        if self._target_cb is not None:
            self._target_cb(phase, None if target_px is None else target_px.copy(), grounding_info)

    def _is_holding_object(self, env) -> bool:
        """Pure proprioceptive check: gripper commanded closed AND finger encoder gap >= 3.5 mm."""
        if self._gripper_cmd_state != "close":
            return False
        target_adapter = getattr(env, "adapter", env)
        w_m = target_adapter.gripper_opening_m() if hasattr(target_adapter, "gripper_opening_m") else None
        if w_m is None:
            return True
        return float(w_m) >= 0.0035

    def _open_jaw_width_m(self, env, J_tcp: np.ndarray) -> float:
        """Embodiment-agnostic physical open jaw width (in meters).

        Prefers live proprioception `gripper_opening_m()` when the gripper is open (> 1 cm),
        falls back to the cached open-jaw reading if temporarily closed, and only falls back
        to clean initial visual calibration when the robot has no finger joint encoder.
        """
        ta = getattr(env, "adapter", env)
        gw = ta.gripper_opening_m() if hasattr(ta, "gripper_opening_m") else None
        if gw is not None and float(gw) > 0.01:
            gw_f = float(gw)
            if self._gripper_cmd_state == "open":
                self._max_open_jaw_m = max(self._max_open_jaw_m or 0.0, gw_f)
                return gw_f
        if self._max_open_jaw_m is not None and self._max_open_jaw_m > 0.01:
            return float(self._max_open_jaw_m)
        if self._init_visual_L_f is not None and self._init_visual_L_f > 0.005:
            return 2.0 * float(self._init_visual_L_f)
        assert self.state is not None
        L_f_vis, _ = estimate_hand_lever_arms(J_tcp, self.state)
        return 2.0 * float(L_f_vis)

    @staticmethod
    def _estimate_bbox_height_m(
        bbox_v1: Optional[list[float]],
        bbox_v2: Optional[list[float]],
        shape1: tuple[int, int],
        shape2: tuple[int, int],
        J_tcp: np.ndarray,
    ) -> float:
        """Zero-calibration multi-view upper bound on an object's 3D vertical height purely via J_tcp[:, 2]."""
        ests: list[float] = []
        for bbox, shape, jz in (
            (bbox_v1, shape1, J_tcp[0:2, 2]),
            (bbox_v2, shape2, J_tcp[2:4, 2]),
        ):
            if bbox is None or len(bbox) != 4:
                continue
            jz_norm = float(np.linalg.norm(jz))
            if jz_norm < 1e-3:
                continue
            h_img, w_img = shape
            bw_px = abs(float(bbox[2]) - float(bbox[0])) * (w_img - 1) / 1000.0
            bh_px = abs(float(bbox[3]) - float(bbox[1])) * (h_img - 1) / 1000.0
            n_hat = jz / jz_norm
            proj_px = abs(float(n_hat[0])) * bw_px + abs(float(n_hat[1])) * bh_px
            ests.append(proj_px / jz_norm)
        return float(min(ests)) if ests else 0.0

    @staticmethod
    def _estimate_bbox_xy_diam_m(
        bbox_v1: Optional[list[float]],
        bbox_v2: Optional[list[float]],
        shape1: tuple[int, int],
        shape2: tuple[int, int],
        J_tcp: np.ndarray,
    ) -> float:
        """Zero-calibration horizontal diameter estimate orthogonal to J_tcp[:, 2] (zero vertical-height inflation)."""
        ests: list[float] = []
        for bbox, shape, jxy, jz in (
            (bbox_v1, shape1, J_tcp[0:2, 0:2], J_tcp[0:2, 2]),
            (bbox_v2, shape2, J_tcp[2:4, 0:2], J_tcp[2:4, 2]),
        ):
            if bbox is None or len(bbox) != 4:
                continue
            jz_norm = float(np.linalg.norm(jz))
            if jz_norm < 1e-3:
                continue
            n_z = jz / jz_norm
            t_h = np.array([-float(n_z[1]), float(n_z[0])], dtype=np.float64)
            sens = float(np.linalg.norm(t_h @ jxy))
            if sens < 1e-3:
                continue
            h_img, w_img = shape
            bw_px = abs(float(bbox[2]) - float(bbox[0])) * (w_img - 1) / 1000.0
            bh_px = abs(float(bbox[3]) - float(bbox[1])) * (h_img - 1) / 1000.0
            proj_h = abs(float(t_h[0])) * bw_px + abs(float(t_h[1])) * bh_px
            ests.append(proj_h / sens)
        return float(max(ests)) if ests else 0.0

    @classmethod
    def _estimate_bbox_diam_m(
        cls,
        bbox_v1: Optional[list[float]],
        bbox_v2: Optional[list[float]],
        shape1: tuple[int, int],
        shape2: tuple[int, int],
        J_tcp: np.ndarray,
    ) -> float:
        """Zero-calibration 3D visual diameter estimate `hypot(d_xy, h_z)` from dual-view bboxes and probed J_tcp."""
        d_obj_xy = cls._estimate_bbox_xy_diam_m(bbox_v1, bbox_v2, shape1, shape2, J_tcp)
        h_obj_z = cls._estimate_bbox_height_m(bbox_v1, bbox_v2, shape1, shape2, J_tcp)
        return float(np.hypot(d_obj_xy, h_obj_z))

    @staticmethod
    def _clamp_vertical_lift(
        u_base4: np.ndarray,
        j_z: np.ndarray,
        dz_req: float,
        shape1: tuple[int, int],
        shape2: tuple[int, int],
        margin: float = 16.0,
    ) -> float:
        """Analytically clamp a vertical lift along J_tcp[:, 2] so TCP remains visible in both frames."""
        if dz_req <= 0.0:
            return 0.0
        h1, w1 = shape1
        h2, w2 = shape2
        bounds = (
            (margin, float(w1) - margin),
            (margin, float(h1) - margin),
            (margin, float(w2) - margin),
            (margin, float(h2) - margin),
        )
        dz_max = float(dz_req)
        for i, (lo, hi) in enumerate(bounds):
            v = float(j_z[i])
            if v > 1e-6:
                dz_max = min(dz_max, (hi - float(u_base4[i])) / v)
            elif v < -1e-6:
                dz_max = min(dz_max, (lo - float(u_base4[i])) / v)
        return float(max(0.0, dz_max))

    def _safe_hover_z(
        self,
        env,
        J_tcp: np.ndarray,
        u_target_raw: np.ndarray,
        z_off_m: float,
        dest_height_m: float = 0.0,
    ) -> float:
        """Self-measured vertical clearance purely from `config.hover_meters` and Jacobian-measured bbox heights."""
        base_hover = max(self.config.hover_meters, z_off_m)
        if not self._is_holding_object(env):
            return base_hover
        assert self.state is not None
        d_curr = np.linalg.lstsq(J_tcp, self.state.tcp_pixels() - u_target_raw, rcond=None)[0]
        # Account for both the held object hanging below TCP and container rim sitting above target point.
        # Keep a >=17 cm physical carry clearance floor (still clamped in-frame by _clamp_vertical_lift)
        # so tall bottles & rim-grasped bowls clear basket/plate rims cleanly in both point_2d and bbox_2d modes.
        min_held_clearance = max(base_hover, self.config.hover_meters + 0.06, 0.17)
        clearance_z = max(min_held_clearance, self._held_height_m + 0.5 * max(0.0, dest_height_m) + 0.04)
        return float(max(clearance_z, float(d_curr[2])))

    def _measure_held_object_offset(
        self,
        batch_live: CameraBatch,
        J_tcp: np.ndarray,
    ) -> tuple[np.ndarray, Optional[dict]]:
        """Option A: Pure 2D visual closed-loop measurement of the held object's live 3D offset
        from the tracked TCP (`d_held_3d = p_held - p_tcp`) across both uncalibrated fixed views.

        Zero hardcoded magic numbers: validated purely by SVD epipolar consistency and the exact
        rigid-body circumradius invariant `||p_held - p_tcp|| <= 0.5 * D_eff` (since the grasp contact
        lies on or inside the object boundary, centroid distance cannot exceed the object's radius).
        """
        if not hasattr(self.vlm, "ground_target_dual_view") or self.state is None or self.J is None:
            return np.zeros(3, dtype=np.float64), None
        try:
            if hasattr(self.vlm, "ground_held_object_dual_view"):
                g_held = self.vlm.ground_held_object_dual_view(
                    self._held_target_desc,
                    batch_live,
                    self.state,
                    self.J,
                    tau_epi=self.config.tau_epi,
                    crop_span_px=self._held_span_px,
                )
            else:
                query = (
                    "the object currently grasped and held by the robot gripper fingers "
                    "(tight box around the held object only, excluding the robot arm)"
                )
                g_held = self.vlm.ground_target_dual_view(
                    query, batch_live, self.state, self.J, tau_epi=self.config.tau_epi
                )
        except Exception:
            return np.zeros(3, dtype=np.float64), None

        if not g_held.get("epipolar_consistent", False) or float(np.linalg.cond(J_tcp)) >= 1e3:
            return np.zeros(3, dtype=np.float64), {**g_held, "accepted": False}

        u_held4 = np.concatenate([g_held["center_v1_px"], g_held["center_v2_px"]])
        u_tcp4 = self.state.tcp_pixels()
        d_held_3d = np.linalg.lstsq(J_tcp, u_held4 - u_tcp4, rcond=None)[0]

        diam_m = self._estimate_bbox_diam_m(
            g_held.get("bbox_v1"), g_held.get("bbox_v2"), batch_live.shape1, batch_live.shape2, J_tcp
        )
        # Rigid-body size conservation + circumradius invariant: grasp point lies on/inside object -> ||d|| <= D / 2.
        # In pure point_2d mode (no bbox returned), use a conservative 18 cm max tabletop object diameter (r <= 9 cm)
        # so rim-grasped wide bowls still receive full Option A closed-loop visual offset alignment.
        if diam_m > 1e-3:
            eff_diam_m = min(diam_m, self._held_diam_m) if self._held_diam_m > 1e-3 else diam_m
        elif self._held_diam_m > 1e-3:
            eff_diam_m = self._held_diam_m
        else:
            eff_diam_m = 0.18
        r_bound_m = 0.5 * eff_diam_m
        accepted = eff_diam_m > 1e-3 and float(np.linalg.norm(d_held_3d)) <= r_bound_m
        meta = {
            **g_held,
            "accepted": bool(accepted),
            "d_held_cm": [round(float(x) * 100.0, 2) for x in d_held_3d],
            "diam_cm": round(diam_m * 100.0, 2),
            "r_bound_cm": round(r_bound_m * 100.0, 2),
        }
        if not accepted:
            return np.zeros(3, dtype=np.float64), meta
        return d_held_3d.copy(), meta

    def _measure_held_object_offset_xy(
        self,
        batch_live: CameraBatch,
        J_tcp: np.ndarray,
    ) -> tuple[np.ndarray, Optional[dict]]:
        """Backward-compatible XY slice of `_measure_held_object_offset`."""
        d_held_3d, meta = self._measure_held_object_offset(batch_live, J_tcp)
        return d_held_3d[:2].copy(), meta

    def _gripper_status_str(self, env) -> str:
        """Proprioceptive gripper status string shown to the CUA Planner every turn."""
        target_adapter = getattr(env, "adapter", env)
        w_m = target_adapter.gripper_opening_m() if hasattr(target_adapter, "gripper_opening_m") else None
        if w_m is None:
            return self._gripper_cmd_state.upper()
        gap_cm = float(w_m) * 100.0
        if self._gripper_cmd_state == "open":
            return f"OPEN (finger gap = {gap_cm:.2f} cm)"
        if gap_cm < 0.35:
            return (
                f"CLOSED — EMPTY (finger gap = {gap_cm:.2f} cm; nothing is held! "
                "Call gripper 'open' first before trying to grasp)"
            )
        return f"CLOSED — HOLDING OBJECT (finger gap = {gap_cm:.2f} cm)"

    def _fingertips_lost(self) -> bool:
        """True if EITHER camera lost BOTH fingertips L & R (ignoring wrist W elbow fallback)."""
        if self.state is None:
            return True
        m = self.state.pixels.shape[0]
        if m in (8, 12):
            v2_o = 4 if m == 8 else 6
            v1_ok = max(float(self.state.visibility[0]), float(self.state.visibility[2])) >= 0.15
            v2_ok = max(float(self.state.visibility[v2_o]), float(self.state.visibility[v2_o + 2])) >= 0.15
            return not (v1_ok and v2_ok)
        return float(np.sum(self.state.tcp_visibility())) < 0.25

    def _reanchor_open_fingertips(self, env, hint_tcp_4: Optional[np.ndarray] = None) -> bool:
        """Orientation-agnostic in-place open-jaw fingertip re-lock (ZERO arm motion, ZERO top-down bias)."""
        if self.prober is self.tracker:
            self.J, self.state = self.prober.probe(env, self.tracker)
            return True
        if self._gripper_cmd_state != "open" or self._is_holding_object(env):
            return False
        assert self.J is not None and self.state is not None
        J_tcp_now = extract_tcp_jacobian_4x3(self.J)
        num_kpts = (
            3 if (self.config.dof >= 6 or self.config.track_wrist_handle)
            else (1 if self.config.mode in ("tcp", "tool_tip") else 2)
        )
        h1 = np.asarray(hint_tcp_4[0:2], dtype=np.float64) if hint_tcp_4 is not None else None
        h2 = np.asarray(hint_tcp_4[2:4], dtype=np.float64) if hint_tcp_4 is not None else None
        ex.reanchoring(self.state, self.J)
        k1, k2, b_restored, fg_masks, (ok1, ok2) = reanchor_open_fingertips_in_place(
            env,
            J_tcp=J_tcp_now,
            wrist_axis_3d=self._wrist_axis_3d,
            num_kpts=num_kpts,
            wrist_offset_m=0.065,
            config=self.config.discovery,
            hint_tcp_v1=h1,
            hint_tcp_v2=h2,
        )
        if _deterministic() and num_kpts >= 2:
            # Preserve cross-view pairing: swap both views together if available.
            previous = self.state.pixels.reshape(2, -1, 2)
            visible = self.state.visibility.reshape(2, -1, 2)
            votes = [np.dot(k[1] - k[0], p[1] - p[0])
                     for k, p, w, ok in zip((k1, k2), previous, visible, (ok1, ok2))
                     if ok and np.min(w[:2]) > 0.2]
            if sum(votes) < 0:
                for points, valid in ((k1, ok1), (k2, ok2)):
                    if valid:
                        points[:2] = points[[1, 0]]
        if not (ok1 or ok2):
            return False
        # If one view was self-occluded behind the tilted wrist, anchor it cleanly around the pinned
        # pre-rotation TCP `hint_tcp_4` (if provided) rather than keeping a drifted post-tilt mask!
        if not ok2:
            if h2 is not None and np.all(np.isfinite(h2)):
                # k2 already uses fallback_c = h2 and W = h2 + dw2 from reanchor_open_fingertips_in_place
                pass
            elif self.state.pixels.shape[0] in (8, 12):
                v2_o = 4 if self.state.pixels.shape[0] == 8 else 6
                k2 = self.state.pixels[v2_o:].reshape(-1, 2).copy()
        if not ok1:
            if h1 is not None and np.all(np.isfinite(h1)):
                pass
            elif self.state.pixels.shape[0] in (8, 12):
                v2_o = 4 if self.state.pixels.shape[0] == 8 else 6
                k1 = self.state.pixels[:v2_o].reshape(-1, 2).copy()
        if isinstance(self.tracker, SAM2HandMaskTracker):
            fg_clean = (
                fg_masks[0] if ok1 else None,
                fg_masks[1] if ok2 else None,
            )
            self.state = self.tracker.initialize(b_restored, k1, k2, fg_masks=fg_clean)
        else:
            self.state = self.tracker.initialize(b_restored, k1, k2)
        self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
        if hasattr(self.tracker, "sync_kinematics"):
            ta = getattr(env, "adapter", env)
            gw = ta.gripper_opening_m() if hasattr(ta, "gripper_opening_m") else None
            self.tracker.sync_kinematics(self.J, gripper_width_m=gw)
        return not self._fingertips_lost()

    def _reanchor_while_holding(self, env) -> bool:
        """Hold-safe tracker recovery: re-anchors SAM2/tracker via tiny translation wiggles (zero gripper opening!)."""
        if self.prober is self.tracker:
            self.J, self.state = self.prober.probe(env, self.tracker)
            return True
        assert self.J is not None
        num_kpts = (
            3 if (self.config.dof >= 6 or self.config.track_wrist_handle)
            else (1 if self.config.mode in ("tcp", "tool_tip") else 2)
        )
        ex.reanchoring(self.state, self.J)
        k1, k2, b_restored, fg_masks = reanchor_held_hand_by_wiggle(
            env,
            dof=self.config.dof,
            num_kpts=num_kpts,
            wiggle_m=float(self.config.probe.delta_trans),
            J_tcp=extract_tcp_jacobian_4x3(self.J),
            wrist_axis_3d=self._wrist_axis_3d,
        )
        if isinstance(self.tracker, SAM2HandMaskTracker):
            self.state = self.tracker.initialize(b_restored, k1, k2, fg_masks=fg_masks)
        else:
            self.state = self.tracker.initialize(b_restored, k1, k2)
        self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
        if hasattr(self.tracker, "sync_kinematics"):
            ta = getattr(env, "adapter", env)
            gw = ta.gripper_opening_m() if hasattr(ta, "gripper_opening_m") else None
            self.tracker.sync_kinematics(self.J, gripper_width_m=gw)
        return float(np.sum(self.state.tcp_visibility())) > 0.1

    def initialize(
        self,
        env,
        init_kpts: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> tuple[np.ndarray, TrackingState]:
        """Step 1: Self-Discover gripper/tool tips (0.2s) + Active Micro-Probe initial Jacobian (0.4s)."""
        self._gripper_cmd_state = "open"
        self._was_holding = False
        self._done_holding_guard_used = False
        self._last_pinch_height_m = 0.0
        self._held_height_m = 0.0
        self._last_pinch_diam_m = 0.0
        self._held_diam_m = 0.0
        self._last_pinch_desc = None
        self._last_pinch_span_px = 0.0
        self._held_target_desc = None
        self._held_span_px = 0.0
        self._wrist_axis_3d = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        fg_masks = None
        if init_kpts is not None:
            kpts1, kpts2 = init_kpts
            init_batch = env.read_cameras()
        elif self.config.enable_self_discovery:
            if self.config.mode == "tool_tip":
                kpts1, kpts2, init_batch = self_discover_tool_tip(
                    env, dof=self.config.dof, config=self.config.discovery
                )
            elif self.config.mode == "tcp":
                kpts1, kpts2, init_batch, hand_masks = self_discover_tcp(
                    env, dof=self.config.dof, config=self.config.discovery
                )
                if isinstance(self.tracker, RigidHandFlowTracker):
                    self.tracker.hand_masks = hand_masks
            elif self.config.mode == "hand_keypoints":
                num_kpts = 3 if (self.config.dof >= 6 or self.config.track_wrist_handle) else 2
                wrist_off = 0.065 if num_kpts == 3 else 0.085
                kpts1, kpts2, init_batch, fg_masks = self_discover_hand_keypoints(
                    env,
                    num_kpts=num_kpts,
                    dof=self.config.dof,
                    unocclude_yaw_deg=self.config.unocclude_yaw_deg,
                    wrist_offset_m=wrist_off,
                    config=self.config.discovery,
                    return_masks=True,
                )
            else:
                kpts1, kpts2, init_batch = self_discover_fingertips(
                    env, config=self.config.discovery
                )
        else:
            init_batch = env.read_cameras()
            kpts1, kpts2 = np.zeros((1, 2)), np.zeros((1, 2))

        if isinstance(self.tracker, SAM2HandMaskTracker):
            self.tracker.initialize(init_batch, kpts1, kpts2, fg_masks=fg_masks)
        else:
            self.tracker.initialize(init_batch, kpts1, kpts2)
        # Wire substep frame streaming into LiberoEnvAdapter / WildCamWrapper if present
        target_adapter = getattr(env, "adapter", env)
        if hasattr(target_adapter, "on_substep_callback") and isinstance(self.tracker, RigidHandFlowTracker):
            target_adapter.on_substep_callback = self.tracker.update
        self.J, self.state = self.prober.probe(env, self.tracker)
        self._init_J_tcp = extract_tcp_jacobian_4x3(self.J).copy()
        gw0 = target_adapter.gripper_opening_m() if hasattr(target_adapter, "gripper_opening_m") else None
        self._max_open_jaw_m = float(gw0) if (gw0 is not None and float(gw0) > 0.01) else None
        self._init_visual_L_f, _ = estimate_hand_lever_arms(extract_tcp_jacobian_4x3(self.J), self.state)
        if hasattr(self.tracker, "sync_kinematics"):
            self.tracker.sync_kinematics(self.J, gripper_width_m=gw0)
        return self.J, self.state

    def _execute_wrist_tilt_inplace(
        self,
        env,
        cmd: GUICommand,
        batch: CameraBatch,
        J_tcp: np.ndarray,
        *,
        tilt: Optional[tuple[int, list[float]]] = None,
    ) -> ServoOutcome:
        """Single-plane rotate or legacy wrist-handle drag around the pinned TCP."""
        from scipy.spatial.transform import Rotation

        assert self.state is not None and self.J is not None
        w_tgt: Optional[np.ndarray] = None
        mode_name = "in_place_wrist_tilt_6dof" if tilt is not None else "wrist_handle_drag_6dof"
        direction_v1, end_view1, end_view2 = cmd.direction_v1, cmd.end_view1, cmd.end_view2
        if tilt is not None:
            view, direction = tilt
            ex.record(target_kind="wrist_direction", wrist_view=view, wrist_direction=ex.vector(direction))
            # Calibrated trackers can read the wrist directly. Otherwise use the
            # integrated orientation, independent of the unselected camera.
            read_axis = getattr(self.tracker, "wrist_axis_3d", None)
            w_curr = read_axis() if callable(read_axis) else self._wrist_axis_3d.copy()
            rv, w_tgt = WristPlane.from_view(J_tcp, view).turn(w_curr, direction)
            self._wrist_axis_3d = w_curr.copy()
        else:
            w_curr = self._current_wrist_axis_3d(J_tcp)

        if tilt is None and end_view1 is not None and end_view2 is not None:
            u_tcp_now = self.state.tcp_pixels()
            e1 = norm1000_to_pixels(end_view1, batch.shape1)
            e2 = norm1000_to_pixels(end_view2, batch.shape2)
            ex.record(raw_target=ex.vector(np.r_[e1, e2]), target_kind="wrist")
            du_w_tgt = np.concatenate([e1 - u_tcp_now[0:2], e2 - u_tcp_now[2:4]])
            w_raw = np.linalg.lstsq(J_tcp, du_w_tgt, rcond=None)[0]
            wn = float(np.linalg.norm(w_raw))
            if wn > 1e-5:
                w_tgt = w_raw / wn
        elif tilt is None and direction_v1 is not None:
            ex.record(target_kind="wrist_direction", direction_v1=ex.vector(direction_v1))
            d_v1 = np.asarray(direction_v1, dtype=np.float64).ravel()[:2]
            dn = float(np.linalg.norm(d_v1))
            if dn > 1e-6:
                d_u = d_v1 / dn
                # Use the clean open-air initial Jacobian for fixed-camera up/horizontal axes so
                # contact-drag Broyden drift never corrupts `wrist_direction_v1` (e.g. [0, -1] over-tilting).
                J_ref = getattr(self, "_init_J_tcp", None)
                if J_ref is None or J_ref.shape != (4, 3):
                    J_ref = J_tcp
                j1_z = J_ref[0:2, 2]
                jzn = float(np.linalg.norm(j1_z))
                e_up_raw = (j1_z / jzn) if jzn > 1e-5 else np.array([0.0, -1.0], dtype=np.float64)
                # For standard upright cameras (world +z maps near image-up [0, -1]), snap canonical
                # image-up/right so [0, -1] always maps to exact vertical [0, 0, +1] regardless of
                # perspective tilt near image edges; sideways/inverted cameras keep raw e_up_raw.
                e_up = np.array([0.0, -1.0], dtype=np.float64) if float(e_up_raw[1]) < -0.75 else e_up_raw
                e_horiz = np.array([-e_up[1], e_up[0]], dtype=np.float64)
                c_up = float(np.dot(d_u, e_up))
                c_h = float(np.dot(d_u, e_horiz))
                J_xy_use = J_ref[0:2, 0:2] if float(np.linalg.cond(J_tcp[0:2, 0:2])) > 25.0 else J_tcp[0:2, 0:2]
                h_xy = np.linalg.lstsq(J_xy_use, e_horiz, rcond=1e-3)[0]
                hn = float(np.linalg.norm(h_xy))
                h_xy = (h_xy / hn) if hn > 1e-6 else np.array([0.0, 1.0], dtype=np.float64)
                w_raw = np.array([c_h * h_xy[0], c_h * h_xy[1], c_up], dtype=np.float64)
                w_tgt = w_raw / (float(np.linalg.norm(w_raw)) + 1e-9)

        if w_tgt is None:
            raise ValueError("Legacy wrist drag requires direction_v1 or both end_view1 and end_view2.")

        # Robot wrist joint safety cap: keep within 85 deg of vertical +z
        min_wz = float(np.cos(np.deg2rad(85.0)))
        if tilt is None and float(w_tgt[2]) < min_wz:
            xy_n = float(np.linalg.norm(w_tgt[:2]))
            if xy_n > 1e-6:
                scale_xy = float(np.sqrt(max(0.0, 1.0 - min_wz * min_wz))) / xy_n
                w_tgt = np.array([w_tgt[0] * scale_xy, w_tgt[1] * scale_xy, min_wz], dtype=np.float64)
            else:
                w_tgt = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        w_tgt = w_tgt / (float(np.linalg.norm(w_tgt)) + 1e-9)

        total_steps = 0

        def _apply_rot(delta_vec: np.ndarray, n_sub: int) -> None:
            nonlocal total_steps
            inc = delta_vec / float(max(1, n_sub))
            move = env.move_delta
            if tilt is not None and hasattr(env, "pinned_wrist_stepper"):
                move = env.pinned_wrist_stepper()
            for _ in range(max(1, n_sub)):
                fb_r = move(inc)
                total_steps += 1
                dx_r = fb_r.applied_delta if fb_r.applied_delta is not None else inc
                if len(dx_r) == 4:
                    R_i = Rotation.from_rotvec(np.array([0.0, 0.0, dx_r[3]])).as_matrix()
                elif len(dx_r) >= 6:
                    R_i = Rotation.from_rotvec(dx_r[3:6]).as_matrix()
                else:
                    R_i = np.eye(3, dtype=np.float64)
                self._wrist_axis_3d = R_i @ self._wrist_axis_3d
                self._wrist_axis_3d = self._wrist_axis_3d / (float(np.linalg.norm(self._wrist_axis_3d)) + 1e-9)
                if hasattr(self.tracker, "set_action_hint"):
                    self.tracker.set_action_hint(J=self.J, delta_x=dx_r)
                self.state = self.tracker.update(env.read_cameras())

        # When tilting away from vertical top-down toward horizontal, align parallel jaw axis cleanly
        # with the tilt plane first (zero URDF: read live L->R axis via J_tcp!) so wrist avoids twist limits.
        yaw_align = 0.0
        w_tgt_xy = w_tgt[:2]
        if tilt is None and float(w_curr[2]) > 0.70 and float(w_tgt[2]) < 0.55 and float(np.linalg.norm(w_tgt_xy)) > 1e-3:
            p_xy = w_tgt_xy / float(np.linalg.norm(w_tgt_xy))
            if self.state.pixels.shape[0] >= 8:
                v2_o = 4 if self.state.pixels.shape[0] == 8 else 6
                du_lr = np.concatenate([
                    self.state.pixels[2:4] - self.state.pixels[0:2],
                    self.state.pixels[v2_o + 2:v2_o + 4] - self.state.pixels[v2_o:v2_o + 2],
                ])
                vis_lr = np.concatenate([
                    np.minimum(self.state.visibility[0:2], self.state.visibility[2:4]),
                    np.minimum(self.state.visibility[v2_o:v2_o + 2], self.state.visibility[v2_o + 2:v2_o + 4]),
                ])
                w_lr = np.sqrt(np.clip(vis_lr, 0.0, 1.0))
                if float(np.sum(w_lr > 0.2)) >= 2:
                    f_3d = np.linalg.lstsq(J_tcp * w_lr[:, None], du_lr * w_lr, rcond=None)[0]
                    fn = float(np.linalg.norm(f_3d[:2]))
                    if fn > 1e-4:
                        f_xy = f_3d[:2] / fn
                        if float(np.dot(f_xy, p_xy)) < 0.0:
                            f_xy = -f_xy
                        cross_z = float(f_xy[0] * p_xy[1] - f_xy[1] * p_xy[0])
                        dot_xy = float(np.clip(np.dot(f_xy, p_xy), -1.0, 1.0))
                        yaw_align = float(np.arctan2(cross_z, dot_xy))
            if abs(yaw_align) > np.deg2rad(3.0):
                n_y = max(1, int(np.ceil(abs(yaw_align) / max(self.config.servo.max_step_rot, 1e-3))))
                _apply_rot(np.array([0.0, 0.0, 0.0, yaw_align], dtype=np.float64), n_y)

        if tilt is None:
            # Legacy handle drags used the shortest arc and automatic jaw alignment.
            w_now = self._wrist_axis_3d / (float(np.linalg.norm(self._wrist_axis_3d)) + 1e-9)
            dot_w = float(np.clip(np.dot(w_now, w_tgt), -1.0, 1.0))
            k_vec = np.cross(w_now, w_tgt)
            kn = float(np.linalg.norm(k_vec))
            rv = k_vec * (np.arccos(dot_w) / kn) if kn > 1e-5 else np.zeros(3)
        rot_rad = float(np.linalg.norm(rv))
        self._emit_target("ROTATE WRIST TILT W", None, cmd.grounding_info)
        if rot_rad > np.deg2rad(2.0):
            max_rot = self.config.servo.max_step_rot
            if tilt is not None:
                # Large OSC steps can lose the fixed TCP during consecutive tilts.
                max_rot = min(max_rot, np.deg2rad(5.))
            n_r = max(1, int(np.ceil(rot_rad / max(max_rot, 1e-3))))
            _apply_rot(np.array([0.0, 0.0, 0.0, rv[0], rv[1], rv[2]], dtype=np.float64), n_r)

        relocked = False
        if (
            self._gripper_cmd_state == "open"
            and (not self._is_holding_object(env))
            and (self._fingertips_lost() or rot_rad > np.deg2rad(30.0))
        ):
            try:
                relocked = self._reanchor_open_fingertips(env, hint_tcp_4=u_tcp_now)
            except ex.UnreliableJacobian:
                raise
            except Exception:
                relocked = False
        if not relocked:
            if float(np.sum(self.state.tcp_visibility())) < 0.25:
                try:
                    self._reanchor_while_holding(env)
                except ex.UnreliableJacobian:
                    raise
                except Exception:
                    pass
            self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)

        cmd.grounding_info = {
            "mode": mode_name,
            **({"wrist_view": tilt[0]} if tilt is not None else {}),
            "w_curr_before": [round(float(v), 3) for v in w_curr],
            "w_target_3d": [round(float(v), 3) for v in w_tgt],
            "yaw_align_deg": round(float(np.rad2deg(yaw_align)), 1),
            "tilt_rot_deg": round(float(np.rad2deg(rot_rad)), 1),
            "fingertips_relocked": bool(relocked),
        }
        return ServoOutcome(
            converged=True,
            contact_triggered=False,
            steps_taken=total_steps,
            final_pixel_error=0.0,
            reprobe_count=1,
            message=(
                f"Tilted wrist handle W in-place by {np.rad2deg(rot_rad):.1f} deg "
                f"(TCP position held fixed; wrist axis now {[round(float(v), 2) for v in self._wrist_axis_3d]}). "
                "Check latest image — fingers now point along -W; use click/rotate/gripper/drag next."
            ),
        )

    def execute_command(self, env, cmd: GUICommand, batch: CameraBatch):
        if (cmd.action not in ("click", "drag", "rotate", "pinch") or self.state is None
                or (os.getenv("WIGGLE_EXECUTOR_LOG") == "off"
                    and not ex.enabled("VERIFY_CONVERGENCE")
                    and os.getenv("WIGGLE_VALIDATE_JACOBIAN", "0") == "0")):
            return self._execute_command(env, cmd, batch)
        trace = ex.new_trace(self.state)
        trace["action"] = cmd.action
        if cmd.action == "click" and cmd.target is not None:
            trace["target_kind"] = "air" if cmd.grounder_mode == "point_2d" else "solid"
        token = ex.current.set(trace)
        try:
            try:
                if getattr(self, "_needs_probe", False):
                    self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
                    self._needs_probe = False
                outcome, line, point = self._execute_command(env, cmd, batch)
            except ex.UnreliableJacobian as exc:
                self.state = exc.state
                self._needs_probe = True
                for phase in trace["phases"]:
                    if "final" not in phase:
                        # Log the measured endpoint, never describe a rejected
                        # mapping as valid or use the old J to compute its rank.
                        locks = phase.get("locks")
                        vis = self.state.tcp_visibility(locked_modes=locks)
                        tcp = self.state.tcp_pixels(locked_modes=locks)
                        err = tcp - np.array(phase["target"], dtype=float)
                        views = int((vis.reshape(2,2) > .2).any(axis=1).sum())
                        phase.update(exit_reason="jacobian_unreliable", converged=False, final=dict(
                            tcp=ex.vector(tcp), anchor=ex.modes(self.state, locks),
                            visibility=ex.vector(vis), views=views, rank=None,
                            pixel_errors=ex.vector(np.linalg.norm(err.reshape(2,2), axis=1)),
                            weighted_rms=ex.vector([self.servo.weighted_rms_error(err, vis)])[0]))
                        trace["single_view"] |= phase["single_view"] or views < 2
                outcome = ServoOutcome(
                    converged=False, contact_triggered=False, steps_taken=0,
                    final_pixel_error=float("inf"), reprobe_count=0,
                    exit_reason="jacobian_unreliable",
                    message="Alignment unverified: tracking failed after micro-probe.")
                line = point = None
            if outcome.epipolar_rejected:
                outcome.exit_reason = "epipolar_rejected"
            phases = trace["phases"]
            if phases:
                outcome.iterations = sum(p["iterations"] for p in phases) + trace.get("axis_moves", 0)
                outcome.steps_taken = sum(p["moves"] for p in phases) + trace.get("axis_moves", 0)
            elif "axis_moves" in trace:
                outcome.iterations = trace["axis_moves"]
            outcome.reprobe_count = trace.get("reprobes", outcome.reprobe_count)
            trace.update(exit_reason=outcome.exit_reason, moves=outcome.steps_taken,
                         converged=bool(outcome.converged),
                         iterations=outcome.iterations, reprobes=outcome.reprobe_count,
                         end_tcp=ex.vector(self.state.tcp_pixels()))
            if not trace["detailed"]:
                trace.pop("before_reanchor", None)
            outcome.diagnostics = trace
            return outcome, line, point
        finally:
            ex.current.reset(token)

    def _execute_command(
        self,
        env,
        cmd: GUICommand,
        batch: CameraBatch,
    ) -> tuple[ServoOutcome, Optional[tuple[tuple[int, int], tuple[int, int]]], Optional[np.ndarray]]:
        """Execute a single 2D GUICommand with optional clean bbox_2d grounding, SVD epipolar check, and servoing."""
        assert self.J is not None and self.state is not None

        if cmd.action == "gripper":
            assert cmd.gripper_state is not None
            self._emit_target(f"GRIPPER {cmd.gripper_state.upper()}", None, None)
            self._gripper_cmd_state = cmd.gripper_state
            fb = env.set_gripper(cmd.gripper_state)
            if hasattr(self.tracker, "set_action_hint"):
                self.tracker.set_action_hint(J=self.J, gripper_width_m=fb.gripper_width_m)
            self.state = self.tracker.update(env.read_cameras())
            if cmd.gripper_state == "open":
                self._held_height_m = 0.0
                self._held_diam_m = 0.0
                self._held_target_desc = None
                self._held_span_px = 0.0
                # Moving clear requires a separate planner action.
            else:
                holding_ok = self._is_holding_object(env)
                self._held_height_m = self._last_pinch_height_m if holding_ok else 0.0
                self._held_diam_m = self._last_pinch_diam_m if holding_ok else 0.0
                self._held_target_desc = self._last_pinch_desc if holding_ok else None
                self._held_span_px = self._last_pinch_span_px if holding_ok else 0.0
            gap_str = ""
            if fb.gripper_width_m is not None:
                gap_cm = fb.gripper_width_m * 100.0
                if cmd.gripper_state == "close":
                    if gap_cm < 0.35:
                        gap_str = (
                            f" (finger gap = {gap_cm:.2f} cm -> EMPTY GRASP: fingers closed on air; "
                            "nothing is held! Open gripper first, re-align position/orientation directly onto "
                            "a graspable surface or slightly lower with a small negative z_offset_cm, then close again)"
                        )
                    else:
                        gap_str = f" (finger gap = {gap_cm:.2f} cm -> OBJECT GRASPED!)"
                else:
                    gap_str = f" (finger gap = {gap_cm:.2f} cm, open)"
            return (
                ServoOutcome(
                    converged=True,
                    contact_triggered=fb.contact_triggered,
                    steps_taken=1,
                    final_pixel_error=0.0,
                    reprobe_count=0,
                    message=f"Gripper set to {cmd.gripper_state}{gap_str}.",
                ),
                None,
                None,
            )

        z_off_m = float(np.clip(cmd.z_offset_cm, -12.0, 25.0)) / 100.0
        J_tcp = extract_tcp_jacobian_4x3(self.J)

        def _json_safe_ground(g: dict) -> dict:
            return {
                k: v for k, v in g.items()
                if not isinstance(v, np.ndarray)
            }

        if cmd.action == "click":
            if self.config.pure_air_avoidance:
                # Strictly disable all rule-based hover arches and manual z_offset_cm;
                # obstacle avoidance is performed purely via learned free-space air waypoints.
                cmd.approach = "direct"
                cmd.z_offset_cm = 0.0
                z_off_m = 0.0
            # Proactive tracker recovery BEFORE moving: hold-safe wiggle if holding, or open-jaw fingertip re-lock if open!
            if self.config.enable_self_discovery:
                if self._is_holding_object(env) and float(np.sum(self.state.tcp_visibility())) < 0.1:
                    try:
                        self._reanchor_while_holding(env)
                        J_tcp = extract_tcp_jacobian_4x3(self.J)
                    except ex.UnreliableJacobian:
                        raise
                    except Exception:
                        pass
                elif (not self._is_holding_object(env)) and self._gripper_cmd_state == "open" and self._fingertips_lost():
                    try:
                        if self._reanchor_open_fingertips(env):
                            J_tcp = extract_tcp_jacobian_4x3(self.J)
                    except ex.UnreliableJacobian:
                        raise
                    except Exception:
                        pass
            grounded_note = ""
            skip_epi = False
            epi_res_val = 0.0
            dest_height_m = 0.0
            if cmd.target is not None:
                tgt_l = cmd.target.strip().lower()
                if tgt_l in ("current", "current_tcp", "here", "self"):
                    u_target_raw = self.state.tcp_pixels().copy()
                    cmd.view1 = [round(float(v), 1) for v in pixels_to_norm1000(u_target_raw[0:2], batch.shape1)]
                    cmd.view2 = [round(float(v), 1) for v in pixels_to_norm1000(u_target_raw[2:4], batch.shape2)]
                    cmd.grounding_info = {"mode": "current_tcp", "query": cmd.target}
                    skip_epi = True
                else:
                    if not hasattr(self.vlm, "ground_target_dual_view"):
                        raise ValueError("VLM backend does not implement ground_target_dual_view for semantic target.")
                    if cmd.grounder_mode is not None:
                        try:
                            g = self.vlm.ground_target_dual_view(
                                cmd.target,
                                batch,
                                self.state,
                                self.J,
                                tau_epi=self.config.tau_epi,
                                grounder_format_override=cmd.grounder_mode,
                            )
                        except TypeError:
                            if cmd.grounder_mode in ("air", "object"):
                                raise
                            g = self.vlm.ground_target_dual_view(
                                cmd.target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                            )
                    else:
                        g = self.vlm.ground_target_dual_view(
                            cmd.target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                        )
                    u1, u2 = g["center_v1_px"], g["center_v2_px"]
                    u_target_raw = np.concatenate([u1, u2])
                    dest_height_m = self._estimate_bbox_height_m(
                        g.get("bbox_v1"), g.get("bbox_v2"), batch.shape1, batch.shape2, J_tcp
                    )
                    # Record pre-grasp target geometry on open-gripper semantic click too (not only pinch),
                    # so any subsequent grasp still gets full _safe_hover_z clearance & Option A held-object context!
                    if not self._is_holding_object(env):
                        self._last_pinch_height_m = dest_height_m
                        self._last_pinch_diam_m = self._estimate_bbox_diam_m(
                            g.get("bbox_v1"), g.get("bbox_v2"), batch.shape1, batch.shape2, J_tcp
                        )
                        self._last_pinch_desc = cmd.target
                        b1_c = g.get("bbox_v1")
                        if b1_c is not None and len(b1_c) == 4:
                            self._last_pinch_span_px = float(max(
                                abs(float(b1_c[2]) - float(b1_c[0])) * (batch.shape1[1] - 1) / 1000.0,
                                abs(float(b1_c[3]) - float(b1_c[1])) * (batch.shape1[0] - 1) / 1000.0,
                            ))
                        else:
                            self._last_pinch_span_px = 0.0
                    cmd.view1 = [round(float(v), 1) for v in pixels_to_norm1000(u_target_raw[0:2], batch.shape1)]
                    cmd.view2 = [round(float(v), 1) for v in pixels_to_norm1000(u_target_raw[2:4], batch.shape2)]
                    cmd.grounding_info = {
                        "mode": "dual_view_point" if g.get("grounder_format") == "point_2d" else "dual_view_bbox",
                        **_json_safe_ground(g),
                    }
                    epi_res_val = float(g["epipolar_residual"])
                    # Single-completion pairs must pass the executor's check before any motion.
                    skip_epi = cmd.grounder_mode not in ("air", "object")
                    grounded_note = (
                        f" [grounded '{cmd.target}' -> v1={cmd.view1}, v2={cmd.view2}, "
                        f"epi={epi_res_val:.2f}{', epipolar-disambiguated' if g['epipolar_disambiguated'] else ''}]"
                    )
            else:
                assert cmd.view1 is not None and cmd.view2 is not None
                u1 = norm1000_to_pixels(cmd.view1, batch.shape1)
                u2 = norm1000_to_pixels(cmd.view2, batch.shape2)
                u_target_raw = np.concatenate([u1, u2])

            ex.record(raw_target=ex.vector(u_target_raw))
            if self.config.enable_epipolar_check and not skip_epi:
                epi = epipolar_consistency_check(
                    self.J, u_target_raw - self.state.tcp_pixels(), tau_epi=self.config.tau_epi
                )
                epi_res_val = float(epi.residual)
                if not epi.is_consistent:
                    line_v2 = compute_epipolar_line_view2(
                        self.state.tcp_pixels(), u_target_raw[0:2], epi.null_vector, batch.shape2
                    )
                    return (
                        ServoOutcome(
                            converged=False,
                            contact_triggered=False,
                            steps_taken=0,
                            final_pixel_error=float(np.linalg.norm(u_target_raw - self.state.tcp_pixels())),
                            reprobe_count=0,
                            epipolar_rejected=True,
                            epipolar_residual=epi.residual,
                            message=(
                                f"Epipolar check rejected cross-view click (residual={epi.residual:.2f} > "
                                f"{self.config.tau_epi:.2f}). Re-click View 2 along the red epipolar line."
                            ),
                        ),
                        line_v2,
                        u_target_raw[0:2],
                    )

            total_steps = 0
            total_reprobes = 0
            is_cur_tgt = (cmd.target or "").strip().lower() in ("current", "current_tcp", "here", "self")
            from .vlm import is_air_space_query
            # Both semantic modes point directly at the compensated fingertip midpoint.
            is_air_waypoint = cmd.grounder_mode in ("point_2d", "air", "object") or is_air_space_query(cmd.target)
            ex.record(target_kind="air" if is_air_waypoint and cmd.grounder_mode != "object" else "solid")
            did_hover = False
            moved_to_target = False
            outcome: Optional[ServoOutcome] = None

            w_curr = self._current_wrist_axis_3d(J_tcp)
            tilted_mode = (float(w_curr[2]) < 0.70) and (not is_cur_tgt)

            # In pure_air_avoidance mode (z_offset_cm=0), apply the generic robot finger-pad
            # center-to-tip offset (-1.2 cm) on flat/thin solid objects (bbox height < 6 cm) when
            # approaching top-down with open jaws so the finger pads wrap cleanly around flat boxes/rims.
            if (
                self.config.pure_air_avoidance
                and (not self._is_holding_object(env))
                and (not is_air_waypoint)
                and (not is_cur_tgt)
                and (float(w_curr[2]) >= 0.70)
                and (0.0 < dest_height_m < 0.06)
            ):
                z_off_m = -float(self.config.pinch_pad_depth_m)

            u_target_tcp = u_target_raw + z_off_m * J_tcp[:, 2]
            u_hover = u_target_tcp.copy()

            if tilted_mode and cmd.approach == "top" and self.config.hover_meters > 0.0:
                # Universal 6-DoF pre-approach along the live wrist axis +w_curr (generalizes top-down +z!):
                pre_m = self.config.hover_meters
                u_pre = u_target_raw + pre_m * (J_tcp @ w_curr) + z_off_m * J_tcp[:, 2]
                self._emit_target("CLICK WRIST-AXIS PRE-APPROACH", u_pre, cmd.grounding_info)
                self.J, self.state, hover_out = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_pre, tcp_only=True, stop_on_contact=True
                )
                total_steps += hover_out.steps_taken
                total_reprobes += hover_out.reprobe_count
                self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
                J_tcp = extract_tcp_jacobian_4x3(self.J)
                did_hover = True

                # Stage 2: Slide straight in along -w_curr onto the target (1.2 cm pad insert when jaw is open)
                insert_m = (
                    self.config.pinch_pad_depth_m
                    if (not self._is_holding_object(env) and self._gripper_cmd_state == "open")
                    else 0.0
                )
                tcp_vis_now = self.state.tcp_visibility()
                both_vis = (float(tcp_vis_now[0]) > 0.2) and (float(tcp_vis_now[2]) > 0.2)
                if both_vis:
                    u_target_tcp = u_target_raw - insert_m * (J_tcp @ w_curr) + z_off_m * J_tcp[:, 2]
                    self._emit_target("CLICK WRIST-AXIS INSERT", u_target_tcp, cmd.grounding_info)
                    self.J, self.state, outcome = self.servo.servo_to_target(
                        env, self.tracker, self.J, u_target_tcp, tcp_only=True, stop_on_contact=True
                    )
                else:
                    # One camera self-occluded behind tilted wrist: slide linearly along -w_curr from pre-approach
                    self._emit_target("CLICK WRIST-AXIS INSERT (AXIS)", u_target_raw, cmd.grounding_info)
                    rem = pre_m + insert_m
                    step_sz = self.config.servo.max_step_trans
                    steps_in = 0
                    hit_contact = False
                    while rem > 1e-3:
                        s_cur = min(step_sz, rem)
                        d_in = -s_cur * w_curr
                        fb_in = env.move_delta(d_in)
                        if hasattr(self.tracker, "set_action_hint"):
                            self.tracker.set_action_hint(
                                J=self.J,
                                delta_x=(fb_in.applied_delta if fb_in.applied_delta is not None else d_in),
                            )
                        self.state = self.tracker.update(env.read_cameras())
                        steps_in += 1
                        rem -= s_cur
                        if fb_in.contact_triggered:
                            hit_contact = True
                            break
                    err_in = float(np.linalg.norm(self.state.tcp_pixels() - u_target_raw))
                    axis_reason = "contact_triggered" if hit_contact else "axis_insert"
                    ex.axis_end(self.state, u_target_raw, steps_in, axis_reason, self.J, self.servo)
                    outcome = ServoOutcome(
                        exit_reason=axis_reason,
                        converged=(not hit_contact),
                        contact_triggered=hit_contact,
                        steps_taken=steps_in,
                        final_pixel_error=err_in,
                        reprobe_count=0,
                        message=(
                            f"Wrist-axis approach slid {((pre_m + insert_m - rem) * 100):.1f}cm along -W "
                            f"in {steps_in} steps (contact={hit_contact}). Check image — if aligned, close gripper."
                        ),
                    )
                moved_to_target = True
            elif cmd.approach == "top" and self.config.hover_meters > 0.0 and not is_cur_tgt:
                hover_z = self._safe_hover_z(env, J_tcp, u_target_raw, z_off_m, dest_height_m=dest_height_m)
                is_holding_now = self._is_holding_object(env)
                already_over_dest = False
                if is_holding_now:
                    u_curr4 = self.state.tcp_pixels()
                    d_curr = np.linalg.lstsq(J_tcp, u_curr4 - u_target_raw, rcond=None)[0]
                    # If already positioned horizontally over destination (<= 4.5 cm) and above it,
                    # skip redundant lift-away/re-hover so vertical placement adjustments don't bounce!
                    already_over_dest = (float(np.linalg.norm(d_curr[:2])) < 0.045) and (float(d_curr[2]) >= -0.02)
                    if not already_over_dest:
                        dz_need = self._clamp_vertical_lift(
                            u_curr4, J_tcp[:, 2], hover_z - float(d_curr[2]), batch.shape1, batch.shape2
                        )
                        if dz_need > 0.02:
                            u_lift = u_curr4 + dz_need * J_tcp[:, 2]
                            self._emit_target("CLICK CARRY LIFT", u_lift, cmd.grounding_info)
                            self.J, self.state, lift_out = self.servo.servo_to_target(
                                env, self.tracker, self.J, u_lift, tcp_only=True, holding_object=True
                            )
                            total_steps += lift_out.steps_taken
                            total_reprobes += lift_out.reprobe_count
                            J_tcp = extract_tcp_jacobian_4x3(self.J)
                            if not self._is_holding_object(env):
                                lift_out.steps_taken = total_steps
                                lift_out.reprobe_count = total_reprobes
                                lift_out.epipolar_residual = epi_res_val
                                lift_out.converged = False
                                lift_out.message = (
                                    "Held object slipped out during carry lift (gripper is now CLOSED — EMPTY). "
                                    "Open gripper and re-grasp the object." + grounded_note
                                )
                                return lift_out, None, None
                # Stage 2: Transit laterally above target at hover_z (clamped in-frame)
                if not already_over_dest:
                    hover_z_vis = self._clamp_vertical_lift(
                        u_target_raw, J_tcp[:, 2], hover_z, batch.shape1, batch.shape2
                    )
                    if z_off_m < hover_z_vis - 0.02:
                        u_hover = u_target_raw + hover_z_vis * J_tcp[:, 2]
                        self._emit_target("CLICK HOVER ALIGN", u_hover, cmd.grounding_info)
                        self.J, self.state, hover_out = self.servo.servo_to_target(
                            env, self.tracker, self.J, u_hover, tcp_only=True, holding_object=is_holding_now
                        )
                        total_steps += hover_out.steps_taken
                        total_reprobes += hover_out.reprobe_count
                        J_tcp = extract_tcp_jacobian_4x3(self.J)
                        did_hover = True
                        if is_holding_now and not self._is_holding_object(env):
                            hover_out.steps_taken = total_steps
                            hover_out.reprobe_count = total_reprobes
                            hover_out.epipolar_residual = epi_res_val
                            hover_out.converged = False
                            hover_out.message = (
                                "Held object slipped out during lateral transit (gripper is now CLOSED — EMPTY). "
                                "Open gripper and re-grasp the object." + grounded_note
                            )
                            return hover_out, None, None
                        if is_holding_now and hover_out.contact_triggered:
                            hover_out.steps_taken = total_steps
                            hover_out.reprobe_count = total_reprobes
                            hover_out.epipolar_residual = epi_res_val
                            hover_out.message = (
                                hover_out.message
                                + " HOLDING OBJECT contacted an obstacle during hover transit — check image "
                                "(lift higher or re-align before lowering/releasing)."
                                + grounded_note
                            )
                            return hover_out, None, None
                    elif is_holding_now and cmd.target is not None:
                        # Target itself is already at/above hover_z -> move above target first before visual held-obj check
                        u_target_tcp = u_target_raw + z_off_m * J_tcp[:, 2]
                        self._emit_target("CLICK MOVE ALIGN", u_target_tcp, cmd.grounding_info)
                        self.J, self.state, outcome = self.servo.servo_to_target(
                            env, self.tracker, self.J, u_target_tcp, tcp_only=True, holding_object=True
                        )
                        total_steps += outcome.steps_taken
                        total_reprobes += outcome.reprobe_count
                        J_tcp = extract_tcp_jacobian_4x3(self.J)
                        moved_to_target = True

            # Stage 3 (Option A): Pure 2D visual closed-loop alignment of the HELD OBJECT itself over destination
            if (
                self._is_holding_object(env)
                and cmd.target is not None
                and not is_cur_tgt
                and not is_air_waypoint
                and hasattr(self.vlm, "ground_target_dual_view")
            ):
                # If J_tcp drifted (e.g., after a large 90-deg pinch yaw rotation -> destination epi > tau_epi),
                # run a safe 0.3s translation-only micro-reprobe in free air BEFORE visual held-object alignment!
                in_free_air = did_hover or moved_to_target or z_off_m >= self.config.probe.delta_trans
                reprobed_j_tcp = False
                if in_free_air and epi_res_val > self.config.tau_epi:
                    self._emit_target("CLICK REPROBE J_TCP", None, cmd.grounding_info)
                    self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
                    J_tcp = extract_tcp_jacobian_4x3(self.J)
                    total_reprobes += 1
                    reprobed_j_tcp = True

                batch_live = env.read_cameras() if (did_hover or moved_to_target or total_steps > 0 or reprobed_j_tcp) else batch
                d_held_3d, g_held = self._measure_held_object_offset(batch_live, J_tcp)
                # If Option A itself hits epipolar rejection and we haven't refreshed J_tcp yet,
                # do one safe translation-only micro-reprobe in free air and re-check immediately!
                if (
                    in_free_air
                    and not reprobed_j_tcp
                    and g_held is not None
                    and not g_held.get("epipolar_consistent", True)
                ):
                    self._emit_target("CLICK REPROBE J_TCP", None, cmd.grounding_info)
                    self.J, self.state = self.prober.probe_translation(env, self.tracker, self.J)
                    J_tcp = extract_tcp_jacobian_4x3(self.J)
                    total_reprobes += 1
                    batch_live = env.read_cameras()
                    d_held_3d, g_held = self._measure_held_object_offset(batch_live, J_tcp)

                d_held_xy = d_held_3d[:2]
                # Exact 3D held-object centroid placement: when the held object center hangs below TCP
                # (`d_held_z < 0`), lift TCP by `-d_held_z` (already naturally bounded by circumradius 0.5*D!).
                dz_hang = 0.0
                if (
                    g_held is not None
                    and g_held.get("accepted", False)
                    and not moved_to_target
                    and float(d_held_3d[2]) < 0.0
                ):
                    dz_hang = -float(d_held_3d[2])
                    g_held["dz_hang_comp_cm"] = round(dz_hang * 100.0, 2)

                if isinstance(cmd.grounding_info, dict) and g_held is not None:
                    cmd.grounding_info["held_object_align"] = _json_safe_ground(g_held)

                u_shift_xy = np.zeros(4, dtype=np.float64)
                if float(np.linalg.norm(d_held_xy)) > 0.010:
                    u_shift_xy = -(J_tcp[:, 0:2] @ d_held_xy)
                    grounded_note += (
                        f" [visual held-obj align: dxy=({d_held_xy[0]*100:+.1f},{d_held_xy[1]*100:+.1f})cm"
                        + (f", dz_comp=+{dz_hang*100:.1f}cm" if dz_hang > 0.010 else "")
                        + "]"
                    )
                    if moved_to_target:
                        u_aligned = u_target_tcp + u_shift_xy
                        self._emit_target("CLICK OBJECT ALIGN", u_aligned, cmd.grounding_info)
                        self.J, self.state, outcome = self.servo.servo_to_target(
                            env, self.tracker, self.J, u_aligned, tcp_only=True, holding_object=True
                        )
                        J_tcp = extract_tcp_jacobian_4x3(self.J)
                    else:
                        if did_hover:
                            u_hover_aligned = u_hover + u_shift_xy
                            self._emit_target("CLICK OBJECT ALIGN", u_hover_aligned, cmd.grounding_info)
                            self.J, self.state, align_out = self.servo.servo_to_target(
                                env, self.tracker, self.J, u_hover_aligned, tcp_only=True, holding_object=True
                            )
                            total_steps += align_out.steps_taken
                            total_reprobes += align_out.reprobe_count
                            J_tcp = extract_tcp_jacobian_4x3(self.J)
                        u_target_tcp = u_target_raw + (z_off_m + dz_hang) * J_tcp[:, 2] + u_shift_xy
                elif dz_hang > 0.010 and not moved_to_target:
                    grounded_note += f" [visual held-obj z-comp: +{dz_hang*100:.1f}cm]"
                    u_target_tcp = u_target_raw + (z_off_m + dz_hang) * J_tcp[:, 2]

            if not moved_to_target:
                self._emit_target("CLICK MOVE ALIGN", u_target_tcp, cmd.grounding_info)
                self.J, self.state, outcome = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_target_tcp, tcp_only=True, holding_object=self._is_holding_object(env)
                )
            assert outcome is not None
            outcome.steps_taken += total_steps
            outcome.reprobe_count += total_reprobes
            outcome.epipolar_residual = epi_res_val
            if outcome.contact_triggered:
                if self._is_holding_object(env):
                    if float(outcome.final_pixel_error) > 12.0:
                        lift_hint = (
                            "lift higher via click(air_target='empty air well above the obstacle/destination') "
                            if self.config.pure_air_avoidance
                            else "lift higher (click target='current' z_offset_cm=+8) "
                        )
                        outcome.message += (
                            f" HOLDING OBJECT contacted an obstacle/rim BEFORE reaching the target "
                            f"(err={outcome.final_pixel_error:.1f}px) — DO NOT open gripper yet unless "
                            "VIEW 1 & VIEW 2 clearly show the held object centered inside/on the destination; "
                            + lift_hint
                            + "or re-align over the center first!"
                        )
                    else:
                        outcome.message += (
                            " HOLDING OBJECT contacted surface near target — inspect VIEW 1 & VIEW 2 to confirm "
                            "the held object itself is squarely centered on/inside the destination before calling gripper 'open'."
                        )
                else:
                    outcome.message += " If aligned with the target, call gripper 'close'."
            if grounded_note:
                outcome.message = outcome.message + grounded_note
            return outcome, None, None

        if cmd.action == "rotate":
            tilt = cmd.wrist_tilt()
            if tilt is not None:
                out_tilt = self._execute_wrist_tilt_inplace(env, cmd, batch, J_tcp, tilt=tilt)
                return out_tilt, None, None

            if self.config.dof < 4:
                raise ValueError("rotate requires dof >= 4.")
            yaw_rad = 0.0
            rot_mode = "angle_deg"
            rot_meta: dict[str, object] = {}

            def _current_finger_axis_xy() -> np.ndarray:
                assert self.state is not None
                m_s = self.state.pixels.shape[0]
                if m_s < 8:
                    raise ValueError("rotate with direction_v1/target requires tracked L/R fingertips (m >= 8).")
                v2_o = 4 if m_s == 8 else 6
                du_lr = np.concatenate([
                    self.state.pixels[2:4] - self.state.pixels[0:2],
                    self.state.pixels[v2_o + 2:v2_o + 4] - self.state.pixels[v2_o:v2_o + 2],
                ])
                vis_lr = np.concatenate([
                    np.minimum(self.state.visibility[0:2], self.state.visibility[2:4]),
                    np.minimum(self.state.visibility[v2_o:v2_o + 2], self.state.visibility[v2_o + 2:v2_o + 4]),
                ])
                w_lr = np.sqrt(np.clip(vis_lr, 0.0, 1.0))
                if float(np.sum(w_lr > 0.2)) < 2:
                    raise ValueError("Fingertips L/R not sufficiently visible to measure current yaw axis.")
                f_3d = np.linalg.lstsq(J_tcp * w_lr[:, None], du_lr * w_lr, rcond=None)[0]
                fn = float(np.linalg.norm(f_3d[:2]))
                if fn < 1e-5:
                    raise ValueError("Degenerate fingertip axis during rotate.")
                return f_3d[:2] / fn

            def _dir_v1_to_world_xy(v_2d: np.ndarray) -> np.ndarray:
                J_xy = J_tcp[0:2, 0:2]
                s_xy = np.linalg.svd(J_xy, compute_uv=False)
                s_max = float(s_xy[0]) if s_xy.size >= 1 else 0.0
                s_min = float(s_xy[-1]) if s_xy.size >= 2 else 0.0
                if s_max > 1e-3 and s_min >= 0.08 * s_max:
                    d_xy = np.linalg.lstsq(J_xy, v_2d, rcond=None)[0]
                elif s_max > 1e-3:
                    reg = (0.08 * s_max) ** 2 * np.eye(2, dtype=np.float64)
                    d_xy = np.linalg.solve(J_xy.T @ J_xy + reg, J_xy.T @ v_2d)
                else:
                    raise ValueError("Degenerate View-1 J_xy during rotate.")
                dn = float(np.linalg.norm(d_xy))
                if dn < 1e-6:
                    raise ValueError("Zero target direction during rotate.")
                return d_xy / dn

            if cmd.angle_deg is not None:
                rot_mode = "angle_deg"
                yaw_rad = float(np.deg2rad(np.clip(float(cmd.angle_deg), -180.0, 180.0)))
            else:
                if cmd.direction_v1 is not None:
                    rot_mode = "direction_v1"
                    v_dir = np.asarray(cmd.direction_v1, dtype=np.float64).ravel()[:2]
                    if float(np.linalg.norm(v_dir)) < 1e-6:
                        raise ValueError("rotate direction_v1 cannot be zero.")
                elif cmd.target is not None:
                    rot_mode = "target_yaw_only"
                    if not hasattr(self.vlm, "ground_target_dual_view") or not hasattr(self.vlm, "ground_pinch_contacts_closeup"):
                        raise ValueError("VLM backend lacks target grounding for rotate(target=...).")
                    g = self.vlm.ground_target_dual_view(
                        cmd.target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                    )
                    jaw_w_m = self._open_jaw_width_m(env, J_tcp)
                    p_info = self.vlm.ground_pinch_contacts_closeup(
                        cmd.target,
                        g.get("bbox_v1"),
                        batch,
                        self.state,
                        self.J,
                        gripper_width_m=jaw_w_m,
                        center_v1_px=g.get("center_v1_px"),
                    )
                    v_dir = np.asarray(p_info["pt2_v1_px"] - p_info["pt1_v1_px"], dtype=np.float64).ravel()[:2]
                    if float(np.linalg.norm(v_dir)) < 1e-3:
                        v_dir = np.array([1.0, 0.0], dtype=np.float64)
                    rot_meta = {**_json_safe_ground(g), **_json_safe_ground(p_info)}
                else:
                    raise ValueError("rotate requires angle_deg, direction_v1, or target.")

                f_xy = _current_finger_axis_xy()
                t_xy = _dir_v1_to_world_xy(v_dir)
                # 180-deg parallel-jaw symmetry: always take the shortest rotation in [-90, +90] deg!
                if float(np.dot(f_xy, t_xy)) < 0.0:
                    t_xy = -t_xy
                cross_z = float(f_xy[0] * t_xy[1] - f_xy[1] * t_xy[0])
                dot_xy = float(np.clip(np.dot(f_xy, t_xy), -1.0, 1.0))
                yaw_rad = float(np.arctan2(cross_z, dot_xy))

            self._emit_target("ROTATE WRIST YAW", None, cmd.grounding_info)
            steps_taken = 0
            hit_contact = False
            applied_rad = 0.0
            if abs(yaw_rad) > np.deg2rad(1.0):
                w_curr = self._current_wrist_axis_3d(J_tcp)
                n_sub = max(1, int(np.ceil(abs(yaw_rad) / max(self.config.servo.max_step_rot, 1e-3))))
                step_rad = yaw_rad / float(n_sub)
                use_6dof_axis = (abs(float(w_curr[2])) <= 0.98) or (self.config.dof >= 6)
                if use_6dof_axis:
                    rv_step = step_rad * w_curr
                    inc = np.array([0.0, 0.0, 0.0, rv_step[0], rv_step[1], rv_step[2]], dtype=np.float64)
                else:
                    inc = np.array([0.0, 0.0, 0.0, step_rad], dtype=np.float64)
                for _ in range(n_sub):
                    fb_r = env.move_delta(inc)
                    steps_taken += 1
                    dx_r = fb_r.applied_delta if fb_r.applied_delta is not None else inc
                    if len(dx_r) == 4:
                        applied_rad += float(dx_r[3])
                    elif len(dx_r) >= 6:
                        applied_rad += float(np.dot(dx_r[3:6], w_curr))
                    if hasattr(self.tracker, "set_action_hint"):
                        self.tracker.set_action_hint(J=self.J, delta_x=dx_r)
                    self.state = self.tracker.update(env.read_cameras())
                    if fb_r.contact_triggered:
                        hit_contact = True
                        break

            if (
                self._gripper_cmd_state == "open"
                and (not self._is_holding_object(env))
                and self._fingertips_lost()
            ):
                try:
                    self._reanchor_open_fingertips(env)
                except ex.UnreliableJacobian:
                    raise
                except Exception:
                    pass

            yaw_deg_cmd = float(np.rad2deg(yaw_rad))
            yaw_deg_app = float(np.rad2deg(applied_rad))
            cmd.grounding_info = {
                "mode": f"in_place_yaw_{rot_mode}",
                "yaw_cmd_deg": round(yaw_deg_cmd, 2),
                "yaw_applied_deg": round(yaw_deg_app, 2),
                **rot_meta,
            }
            grip_note = "HOLDING OBJECT" if self._is_holding_object(env) else self._gripper_cmd_state.upper()
            return (
                ServoOutcome(
                    converged=(not hit_contact),
                    contact_triggered=hit_contact,
                    steps_taken=steps_taken,
                    final_pixel_error=0.0,
                    reprobe_count=0,
                    message=(
                        f"Rotated wrist yaw in-place by {yaw_deg_app:+.1f} deg in {steps_taken} steps "
                        f"(TCP position held fixed; gripper unchanged — {grip_note}). "
                        f"Check WRIST VIEW to verify alignment."
                    ),
                ),
                None,
                None,
            )

        if cmd.action == "pinch":
            grounded_note = ""
            epi_res_val = 0.0
            pad_depth_m = 0.0
            if cmd.target is not None:
                if not hasattr(self.vlm, "ground_target_dual_view") or not hasattr(self.vlm, "ground_pinch_contacts_closeup"):
                    raise ValueError("VLM backend does not implement dual-view & close-up pinch grounding.")
                g = self.vlm.ground_target_dual_view(
                    cmd.target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                )
                self._last_pinch_height_m = self._estimate_bbox_height_m(
                    g.get("bbox_v1"), g.get("bbox_v2"), batch.shape1, batch.shape2, J_tcp
                )
                self._last_pinch_diam_m = self._estimate_bbox_diam_m(
                    g.get("bbox_v1"), g.get("bbox_v2"), batch.shape1, batch.shape2, J_tcp
                )
                self._last_pinch_desc = cmd.target
                b1_g = g.get("bbox_v1") or [0.0, 0.0, 0.0, 0.0]
                self._last_pinch_span_px = float(max(
                    abs(float(b1_g[2]) - float(b1_g[0])) * (batch.shape1[1] - 1) / 1000.0,
                    abs(float(b1_g[3]) - float(b1_g[1])) * (batch.shape1[0] - 1) / 1000.0,
                ))
                jaw_w_m = self._open_jaw_width_m(env, J_tcp)
                p_info = self.vlm.ground_pinch_contacts_closeup(
                    cmd.target, g["bbox_v1"], batch, self.state, self.J, gripper_width_m=jaw_w_m
                )
                epi_res_val = float(g["epipolar_residual"])
                c1_src, c2_src = g["center_v1_px"], g["center_v2_px"]
                p1_v1, p2_v1 = p_info["pt1_v1_px"], p_info["pt2_v1_px"]
                g_center_v1 = 0.5 * (p1_v1 + p2_v1)

                # Pure 6-line zero-magic differential geometry directly from VLM's free (pt1, pt2), proprioception & J_tcp!
                L_f, _ = estimate_hand_lever_arms(J_tcp, self.state, gripper_width_m=jaw_w_m)
                J_xy = J_tcp[0:2, 0:2]
                bx1 = float(g["bbox_v1"][0]) * (batch.shape1[1] - 1) / 1000.0
                by1 = float(g["bbox_v1"][1]) * (batch.shape1[0] - 1) / 1000.0
                bx2 = float(g["bbox_v1"][2]) * (batch.shape1[1] - 1) / 1000.0
                by2 = float(g["bbox_v1"][3]) * (batch.shape1[0] - 1) / 1000.0
                g_center_v1 = np.array([
                    float(np.clip(0.5 * (p1_v1[0] + p2_v1[0]), bx1, bx2)),
                    float(np.clip(0.5 * (p1_v1[1] + p2_v1[1]), by1, by2)),
                ], dtype=np.float64)

                v_pinch_v1 = p2_v1 - p1_v1
                if float(np.linalg.norm(v_pinch_v1)) < 1e-3:
                    v_pinch_v1 = np.array([1.0, 0.0], dtype=np.float64)
                s_xy = np.linalg.svd(J_xy, compute_uv=False)
                s_max_xy = float(s_xy[0]) if s_xy.size >= 1 else 0.0
                s_min_xy = float(s_xy[-1]) if s_xy.size >= 2 else 0.0
                if s_max_xy > 1e-3 and s_min_xy >= 0.08 * s_max_xy:
                    dxy_unit = np.linalg.lstsq(J_xy, v_pinch_v1, rcond=None)[0]
                    dxy_shift = np.linalg.lstsq(J_xy, g_center_v1 - c1_src, rcond=None)[0]
                elif s_max_xy > 1e-3:
                    # Damped Tikhonov solve when J_xy is near-singular (prevents 100x+ shift blow-up)
                    reg = (0.08 * s_max_xy) ** 2 * np.eye(2, dtype=np.float64)
                    dxy_unit = np.linalg.solve(J_xy.T @ J_xy + reg, J_xy.T @ v_pinch_v1)
                    dxy_shift = np.linalg.solve(J_xy.T @ J_xy + reg, J_xy.T @ (g_center_v1 - c1_src))
                else:
                    dxy_unit = np.array([1.0, 0.0], dtype=np.float64)
                    dxy_shift = np.zeros(2, dtype=np.float64)
                dxy_unit = dxy_unit / (float(np.linalg.norm(dxy_unit)) + 1e-9)

                # Exact zero-magic rigid-body circumradius bound: g_center_v1 is inside bbox_v1 around c1_src,
                # so its physical shift cannot exceed 0.5 * target 3D bbox diameter.
                if self._last_pinch_diam_m > 1e-3:
                    r_shift_max = 0.5 * self._last_pinch_diam_m
                    sh_norm = float(np.linalg.norm(dxy_shift))
                    if sh_norm > r_shift_max:
                        dxy_shift = dxy_shift * (r_shift_max / sh_norm)

                g_center_v2 = c2_src + J_tcp[2:4, 0:2] @ dxy_shift
                # Exact projective containment invariant: a contact point inside bbox_v1 also lies inside bbox_v2.
                b2_g = g.get("bbox_v2")
                if b2_g is not None and len(b2_g) == 4:
                    bx1_2 = min(float(b2_g[0]), float(b2_g[2])) * (batch.shape2[1] - 1) / 1000.0
                    bx2_2 = max(float(b2_g[0]), float(b2_g[2])) * (batch.shape2[1] - 1) / 1000.0
                    by1_2 = min(float(b2_g[1]), float(b2_g[3])) * (batch.shape2[0] - 1) / 1000.0
                    by2_2 = max(float(b2_g[1]), float(b2_g[3])) * (batch.shape2[0] - 1) / 1000.0
                    g_center_v2 = np.array([
                        float(np.clip(g_center_v2[0], bx1_2, bx2_2)),
                        float(np.clip(g_center_v2[1], by1_2, by2_2)),
                    ], dtype=np.float64)
                u_grasp_c4 = np.concatenate([g_center_v1, g_center_v2])

                pad_depth_m = self.config.pinch_pad_depth_m
                m_state = self.state.pixels.shape[0]
                if m_state == 8:
                    span_4 = J_tcp @ np.array([dxy_unit[0] * L_f, dxy_unit[1] * L_f, 0.0], dtype=np.float64)
                    u_target_full_raw = np.concatenate([
                        u_grasp_c4[0:2] - span_4[0:2],
                        u_grasp_c4[0:2] + span_4[0:2],
                        u_grasp_c4[2:4] - span_4[2:4],
                        u_grasp_c4[2:4] + span_4[2:4],
                    ])
                elif m_state == 12:
                    span_4 = J_tcp @ np.array([dxy_unit[0] * L_f, dxy_unit[1] * L_f, 0.0], dtype=np.float64)
                    u_tcp_now = self.state.tcp_pixels()
                    w_off1 = self.state.pixels[4:6] - u_tcp_now[0:2]
                    w_off2 = self.state.pixels[10:12] - u_tcp_now[2:4]
                    u_target_full_raw = np.concatenate([
                        u_grasp_c4[0:2] - span_4[0:2],
                        u_grasp_c4[0:2] + span_4[0:2],
                        u_grasp_c4[0:2] + w_off1,
                        u_grasp_c4[2:4] - span_4[2:4],
                        u_grasp_c4[2:4] + span_4[2:4],
                        u_grasp_c4[2:4] + w_off2,
                    ])
                else:
                    u_target_full_raw = u_grasp_c4.copy()

                cmd.grounding_info = {
                    "mode": "dual_view_bbox_plus_closeup_pinch",
                    **_json_safe_ground(g),
                    **_json_safe_ground(p_info),
                    "pinch_center_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(g_center_v1, batch.shape1)],
                    "pinch_center_v2_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(g_center_v2, batch.shape2)],
                    "pinch_shift_cm": round(float(np.linalg.norm(dxy_shift)) * 100.0, 2),
                }
                grounded_note = (
                    f" [grounded '{cmd.target}' (shift={np.linalg.norm(dxy_shift)*100:.1f}cm, "
                    f"epi={epi_res_val:.2f}{', epipolar-disambiguated' if g['epipolar_disambiguated'] else ''})]"
                )
            else:
                assert cmd.pinch_view1 is not None and cmd.pinch_view2 is not None
                pts1 = [norm1000_to_pixels(pt, batch.shape1) for pt in cmd.pinch_view1]
                pts2 = [norm1000_to_pixels(pt, batch.shape2) for pt in cmd.pinch_view2]
                u_target_tcp_raw = np.concatenate([
                    0.5 * (pts1[0] + pts1[1]),
                    0.5 * (pts2[0] + pts2[1]),
                ])

                # Check epipolar consistency of pinch center BEFORE moving
                if self.config.enable_epipolar_check:
                    epi = epipolar_consistency_check(
                        self.J, u_target_tcp_raw - self.state.tcp_pixels(), tau_epi=self.config.tau_epi
                    )
                    epi_res_val = float(epi.residual)
                    if not epi.is_consistent:
                        line_v2 = compute_epipolar_line_view2(
                            self.state.tcp_pixels(), u_target_tcp_raw[0:2], epi.null_vector, batch.shape2
                        )
                        return (
                            ServoOutcome(
                                converged=False,
                                contact_triggered=False,
                                steps_taken=0,
                                final_pixel_error=float(np.linalg.norm(u_target_tcp_raw - self.state.tcp_pixels())),
                                reprobe_count=0,
                                epipolar_rejected=True,
                                epipolar_residual=epi.residual,
                                message=(
                                    f"Epipolar check rejected cross-view pinch (residual={epi.residual:.2f} > "
                                    f"{self.config.tau_epi:.2f}). Re-click View 2 along the red epipolar line."
                                ),
                            ),
                            line_v2,
                            u_target_tcp_raw[0:2],
                        )

                # Enforce physical rigid finger span if explicit span is incompatible with open jaw width
                if self.state.pixels.shape[0] == 8 and len(pts1) == 2 and len(pts2) == 2:
                    jaw_w_m = self._open_jaw_width_m(env, J_tcp)
                    L_f, _ = estimate_hand_lever_arms(J_tcp, self.state, gripper_width_m=jaw_w_m)
                    d_px = np.concatenate([pts1[1] - pts1[0], pts2[1] - pts2[0]])
                    d_3d = np.linalg.lstsq(J_tcp, d_px, rcond=None)[0]
                    half_span_3d = 0.5 * float(np.linalg.norm(d_3d[:2]))
                    if half_span_3d > 1e-4 and (half_span_3d < 0.65 * L_f or half_span_3d > 1.45 * L_f):
                        dxy_unit = d_3d[:2] / (float(np.linalg.norm(d_3d[:2])) + 1e-9)
                        span_4 = J_tcp @ np.array([dxy_unit[0] * L_f, dxy_unit[1] * L_f, 0.0], dtype=np.float64)
                        u_target_full_raw = np.concatenate([
                            u_target_tcp_raw[0:2] - span_4[0:2],
                            u_target_tcp_raw[0:2] + span_4[0:2],
                            u_target_tcp_raw[2:4] - span_4[2:4],
                            u_target_tcp_raw[2:4] + span_4[2:4],
                        ])
                    else:
                        u_target_full_raw = np.concatenate([*pts1, *pts2])
                else:
                    u_target_full_raw = np.concatenate([*pts1, *pts2])

            u_target_full = u_target_full_raw + (z_off_m - pad_depth_m) * self.J[:, 2]
            u_target_full = resolve_pinch_symmetry(self.state.pixels, u_target_full)
            m_pinch = self.state.pixels.shape[0]
            if m_pinch in (8, 12) and cmd.target is not None:
                v2_o = 4 if m_pinch == 8 else 6
                cmd.pinch_view1 = [
                    [round(float(v), 1) for v in pixels_to_norm1000(u_target_full[0:2], batch.shape1)],
                    [round(float(v), 1) for v in pixels_to_norm1000(u_target_full[2:4], batch.shape1)],
                ]
                cmd.pinch_view2 = [
                    [round(float(v), 1) for v in pixels_to_norm1000(u_target_full[v2_o:v2_o + 2], batch.shape2)],
                    [round(float(v), 1) for v in pixels_to_norm1000(u_target_full[v2_o + 2:v2_o + 4], batch.shape2)],
                ]
                if isinstance(cmd.grounding_info, dict):
                    cmd.grounding_info["target_lr_v1_norm1000"] = cmd.pinch_view1
                    cmd.grounding_info["target_lr_v2_norm1000"] = cmd.pinch_view2

            total_steps = 0
            total_reprobes = 0
            if u_target_full_raw.shape[0] == 12:
                u_tgt_tcp_raw = np.concatenate([
                    0.5 * (u_target_full_raw[0:2] + u_target_full_raw[2:4]),
                    0.5 * (u_target_full_raw[6:8] + u_target_full_raw[8:10]),
                ])
            elif u_target_full_raw.shape[0] == 8:
                u_tgt_tcp_raw = np.concatenate([
                    0.5 * (u_target_full_raw[0:2] + u_target_full_raw[2:4]),
                    0.5 * (u_target_full_raw[4:6] + u_target_full_raw[6:8]),
                ])
            else:
                u_tgt_tcp_raw = u_target_full_raw[0:4]
            if cmd.approach == "top" and self.config.hover_meters > 0.0:
                hover_z = self._safe_hover_z(env, J_tcp, u_tgt_tcp_raw, z_off_m)
                if z_off_m < hover_z - 0.02:
                    u_hover = resolve_pinch_symmetry(self.state.pixels, u_target_full_raw + hover_z * self.J[:, 2])
                    self._emit_target("PINCH HOVER ALIGN", u_hover, cmd.grounding_info)
                    self.J, self.state, hover_out = self.servo.servo_to_target(
                        env, self.tracker, self.J, u_hover, tcp_only=(self.state.pixels.shape[0] == 4)
                    )
                    total_steps += hover_out.steps_taken
                    total_reprobes += hover_out.reprobe_count
                    u_target_full = resolve_pinch_symmetry(self.state.pixels, u_target_full)

            self._emit_target("PINCH DESCEND ALIGN", u_target_full, cmd.grounding_info)
            self.J, self.state, final_out = self.servo.servo_to_target(
                env, self.tracker, self.J, u_target_full, tcp_only=(self.state.pixels.shape[0] == 4)
            )
            final_out.steps_taken += total_steps
            final_out.reprobe_count += total_reprobes
            final_out.epipolar_residual = epi_res_val
            if final_out.contact_triggered:
                if self._is_holding_object(env):
                    if float(final_out.final_pixel_error) > 12.0:
                        final_out.message += (
                            f" HOLDING OBJECT contacted an obstacle/rim BEFORE reaching the target "
                            f"(err={final_out.final_pixel_error:.1f}px) — verify alignment in VIEW 1 & VIEW 2 "
                            "and lift/re-align before releasing."
                        )
                    else:
                        final_out.message += (
                            " HOLDING OBJECT contacted surface near target — confirm the held object is squarely "
                            "centered on/inside the destination before opening gripper."
                        )
                else:
                    final_out.message += " If aligned with the object, call gripper 'close'."
            if grounded_note:
                final_out.message = final_out.message + grounded_note
            return final_out, None, None

        if cmd.action == "drag":
            # === Legacy compatibility: 2D drag of yellow wrist handle `W` routes to shared in-place wrist tilt ===
            s_clean = (cmd.start_target or "").strip().lower()
            if s_clean in ("w", "wrist", "wrist_handle", "yellow w", "wrist handle"):
                out_w = self._execute_wrist_tilt_inplace(env, cmd, batch, J_tcp)
                return out_w, None, None

            # === Scheme A Mode 2: Strictly atomic contact-tolerant linear TCP drag (ZERO auto-tilt/close/open!) ===
            g_drag: dict = {}
            skip_epi_start = False
            skip_epi_end = False
            is_start_curr = False
            if cmd.start_target is not None:
                if s_clean in ("current", "current_tcp", "here", "self"):
                    u_start_raw = self.state.tcp_pixels().copy()
                    s1, s2 = u_start_raw[0:2], u_start_raw[2:4]
                    skip_epi_start = True
                    is_start_curr = True
                else:
                    gs = self.vlm.ground_target_dual_view(
                        cmd.start_target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                    )
                    s1, s2 = gs["center_v1_px"], gs["center_v2_px"]
                    u_start_raw = np.concatenate([s1, s2])
                    cmd.start_view1, cmd.start_view2 = gs["center_v1_norm1000"], gs["center_v2_norm1000"]
                    g_drag["start"] = _json_safe_ground(gs)
                    skip_epi_start = True
            else:
                assert cmd.start_view1 is not None and cmd.start_view2 is not None
                s1 = norm1000_to_pixels(cmd.start_view1, batch.shape1)
                s2 = norm1000_to_pixels(cmd.start_view2, batch.shape2)
                u_start_raw = np.concatenate([s1, s2])

            p_hat: Optional[np.ndarray] = None
            dist_m = float(np.clip(cmd.distance_cm / 100.0, 0.05, 0.35))
            if cmd.direction_v1 is not None:
                d_v1 = np.asarray(cmd.direction_v1, dtype=np.float64).ravel()[:2]
                d_xy = np.linalg.lstsq(J_tcp[0:2, 0:2], d_v1, rcond=1e-3)[0]
                d_xy_n = float(np.linalg.norm(d_xy))
                p_hat = (
                    np.array([d_xy[0] / d_xy_n, d_xy[1] / d_xy_n, 0.0], dtype=np.float64)
                    if d_xy_n > 1e-6
                    else np.array([0.0, 1.0, 0.0], dtype=np.float64)
                )
                u_end_raw = u_start_raw + dist_m * (J_tcp @ p_hat)
                e1, e2 = u_end_raw[0:2], u_end_raw[2:4]
                cmd.end_view1 = [round(float(v), 1) for v in pixels_to_norm1000(e1, batch.shape1)]
                cmd.end_view2 = [round(float(v), 1) for v in pixels_to_norm1000(e2, batch.shape2)]
                skip_epi_end = True
            elif cmd.end_target is not None:
                ge = self.vlm.ground_target_dual_view(
                    cmd.end_target, batch, self.state, self.J, tau_epi=self.config.tau_epi
                )
                e1, e2 = ge["center_v1_px"], ge["center_v2_px"]
                u_end_raw = np.concatenate([e1, e2])
                cmd.end_view1, cmd.end_view2 = ge["center_v1_norm1000"], ge["center_v2_norm1000"]
                g_drag["end"] = _json_safe_ground(ge)
                skip_epi_end = True
            else:
                assert cmd.end_view1 is not None and cmd.end_view2 is not None
                e1 = norm1000_to_pixels(cmd.end_view1, batch.shape1)
                e2 = norm1000_to_pixels(cmd.end_view2, batch.shape2)
                u_end_raw = np.concatenate([e1, e2])

            ex.record(raw_start=ex.vector(u_start_raw), raw_target=ex.vector(u_end_raw),
                      target_kind="direction" if p_hat is not None else "unknown")
            if self.config.enable_epipolar_check:
                checks = []
                if not skip_epi_start:
                    checks.append(("drag start", u_start_raw, s1))
                if not skip_epi_end:
                    checks.append(("drag end", u_end_raw, e1))
                for label, u_pt, u1_pt in checks:
                    epi = epipolar_consistency_check(
                        self.J, u_pt - self.state.tcp_pixels(), tau_epi=self.config.tau_epi
                    )
                    if not epi.is_consistent:
                        line_v2 = compute_epipolar_line_view2(
                            self.state.tcp_pixels(), u1_pt, epi.null_vector, batch.shape2
                        )
                        return (
                            ServoOutcome(
                                converged=False,
                                contact_triggered=False,
                                steps_taken=0,
                                final_pixel_error=float(np.linalg.norm(u_pt - self.state.tcp_pixels())),
                                reprobe_count=0,
                                epipolar_rejected=True,
                                epipolar_residual=epi.residual,
                                message=(
                                    f"Epipolar check rejected cross-view {label} (residual={epi.residual:.2f} > "
                                    f"{self.config.tau_epi:.2f}). Re-click View 2 along the red epipolar line."
                                ),
                            ),
                            line_v2,
                            u1_pt,
                        )

            if p_hat is None:
                d_vec = np.linalg.lstsq(J_tcp, u_end_raw - u_start_raw, rcond=None)[0]
                dn = float(np.linalg.norm(d_vec))
                if dn > 1e-3:
                    p_hat = d_vec / dn
                    dist_m = float(np.clip(dn, 0.05, 0.35))

            if p_hat is not None:
                g_drag["drag_axis_3d"] = [round(float(v), 3) for v in p_hat]
                g_drag["drag_dist_cm"] = round(dist_m * 100.0, 1)
            cmd.grounding_info = {"mode": "linear_contact_drag", **g_drag}

            total_steps = 0
            total_reprobes = 0
            legacy_extra = 0
            if not is_start_curr:
                u_start = u_start_raw + z_off_m * J_tcp[:, 2]
                self._emit_target("DRAG START ALIGN", u_start, cmd.grounding_info)
                self.J, self.state, out1 = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_start, tcp_only=True, stop_on_contact=True
                )
                total_steps += out1.steps_taken
                # The old axis-drag string included the configured budget
                # when a previous phase stopped on zero command.
                if self.servo.legacy_feedback and out1.exit_reason in ("zero_command", "tracking_lost"):
                    legacy_extra = self.servo.config.max_servo_steps - out1.steps_taken
                total_reprobes += out1.reprobe_count

            tcp_vis_d = self.state.tcp_visibility()
            both_vis_d = (float(tcp_vis_d[0]) > 0.2) and (float(tcp_vis_d[2]) > 0.2)
            u_end = (
                self.state.tcp_pixels() + dist_m * (J_tcp @ p_hat)
                if (is_start_curr and p_hat is not None)
                else (u_end_raw + z_off_m * J_tcp[:, 2])
            )
            if both_vis_d:
                self._emit_target("DRAG LINEAR SWEEP", u_end, cmd.grounding_info)
                self.J, self.state, out2 = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_end, tcp_only=True, stop_on_contact=False
                )
                out2.steps_taken += total_steps
                out2.reprobe_count += total_reprobes
                return out2, None, None
            elif p_hat is not None:
                # Occlusion-safe straight linear drag along p_hat (keeps prismatic motion dead-straight!)
                self._emit_target("DRAG LINEAR SWEEP (AXIS)", u_end, cmd.grounding_info)
                rem = dist_m
                step_sz = self.config.servo.max_step_trans
                travel_m = 0.0
                axis_moves = 0
                stall_cnt = 0
                while rem > 1e-3:
                    s_cur = min(step_sz, rem)
                    d_sw = s_cur * p_hat
                    fb_d = env.move_delta(d_sw)
                    axis_moves += 1
                    if hasattr(self.tracker, "set_action_hint"):
                        self.tracker.set_action_hint(
                            J=self.J,
                            delta_x=(fb_d.applied_delta if fb_d.applied_delta is not None else d_sw),
                        )
                    self.state = self.tracker.update(env.read_cameras())
                    total_steps += 1
                    act_mv = float(np.dot(fb_d.applied_delta[:3], p_hat)) if fb_d.applied_delta is not None else s_cur
                    travel_m += max(0.0, act_mv)
                    rem -= s_cur
                    if self.config.early_stop_on_success and hasattr(env, "is_success") and env.is_success():
                        break
                    if act_mv < 0.0015:
                        stall_cnt += 1
                        if stall_cnt >= 4:
                            break
                    else:
                        stall_cnt = 0
                reason = "drag_stall" if stall_cnt >= 4 else ("axis_success" if rem > 1e-3 else "axis_sweep")
                ex.axis_end(self.state, u_end, axis_moves, reason, self.J, self.servo)
                return (
                    ServoOutcome(
                        exit_reason=reason,
                        converged=True,
                        contact_triggered=False,
                        steps_taken=total_steps,
                        final_pixel_error=0.0,
                        reprobe_count=total_reprobes,
                        message=f"Linear drag swept {travel_m*100:.1f}cm in {total_steps + legacy_extra} steps.",
                    ),
                    None,
                    None,
                )
            self._emit_target("DRAG LINEAR SWEEP", u_end, cmd.grounding_info)
            self.J, self.state, out2 = self.servo.servo_to_target(
                env, self.tracker, self.J, u_end, tcp_only=True, stop_on_contact=False
            )
            out2.steps_taken += total_steps
            out2.reprobe_count += total_reprobes
            return out2, None, None

        return (
            ServoOutcome(converged=True, contact_triggered=False, steps_taken=0, final_pixel_error=0.0, reprobe_count=0),
            None,
            None,
        )

    @staticmethod
    def format_action_summary(cmd: GUICommand) -> str:
        """Render the concise single-line action summary used in Execution history (shared by eval & RL)."""
        act_summary = f"{cmd.action}"
        if cmd.action == "click":
            if cmd.target:
                if cmd.grounder_mode in ("air", "object"):
                    act_summary += f"({cmd.grounder_mode}, target={cmd.target!r})"
                elif cmd.grounder_mode == "point_2d":
                    act_summary += f"(air_target='{cmd.target}')"
                elif abs(float(cmd.z_offset_cm)) < 1e-3:
                    act_summary += f"(target='{cmd.target}')"
                else:
                    act_summary += f"(target='{cmd.target}', z={cmd.z_offset_cm:+.0f}cm)"
            else:
                if abs(float(cmd.z_offset_cm)) < 1e-3:
                    act_summary += f"(v1={cmd.view1}, v2={cmd.view2})"
                else:
                    act_summary += f"(v1={cmd.view1}, v2={cmd.view2}, z={cmd.z_offset_cm:+.0f}cm)"
        elif cmd.action == "rotate":
            if cmd.wrist_direction_v1 is not None:
                act_summary += f"(wrist_dir_v1={cmd.wrist_direction_v1})"
            elif cmd.wrist_direction_v2 is not None:
                act_summary += f"(wrist_dir_v2={cmd.wrist_direction_v2})"
            elif cmd.angle_deg is not None:
                act_summary += f"(angle={cmd.angle_deg:+.0f}deg)"
            elif cmd.direction_v1 is not None:
                act_summary += f"(finger_dir_v1={cmd.direction_v1})"
            elif cmd.target:
                act_summary += f"(target='{cmd.target}')"
        elif cmd.action == "pinch":
            if cmd.target:
                act_summary += f"(target='{cmd.target}', z={cmd.z_offset_cm:+.0f}cm)"
            else:
                act_summary += f"(v1={cmd.pinch_view1}, v2={cmd.pinch_view2}, z={cmd.z_offset_cm:+.0f}cm)"
        elif cmd.action == "drag":
            if cmd.direction_v1 is not None:
                act_summary += f"('{cmd.start_target}', dir_v1={cmd.direction_v1}, dist={cmd.distance_cm:.0f}cm, hold={cmd.hold})"
            elif cmd.start_target or cmd.end_target:
                act_summary += f"('{cmd.start_target}'->'{cmd.end_target}', hold={cmd.hold}, z={cmd.z_offset_cm:+.0f}cm)"
            else:
                act_summary += f"(s1={cmd.start_view1}->e1={cmd.end_view1}, hold={cmd.hold}, z={cmd.z_offset_cm:+.0f}cm)"
        elif cmd.action == "gripper":
            act_summary += f"({cmd.gripper_state})"
        return act_summary

    def format_cursor_and_gripper_text(
        self,
        env,
        batch: CameraBatch,
        state: Optional[TrackingState] = None,
        prompt_mode: str = "pure",
    ) -> str:
        """Render the exact [0..1000] cursor + yellow handle W + proprioceptive gripper status text block."""
        st = state if state is not None else self.state
        lines: list[str] = []
        if st is not None:
            tcp4 = st.tcp_pixels()
            c1 = pixels_to_norm1000(tcp4[0:2], batch.shape1)
            c2 = pixels_to_norm1000(tcp4[2:4], batch.shape2)
            lines.append(
                f"Current gripper TCP cursor: VIEW 1 = [{int(round(c1[0]))}, {int(round(c1[1]))}], "
                f"VIEW 2 = [{int(round(c2[0]))}, {int(round(c2[1]))}] (in [0..1000])."
            )
            if st.pixels.shape[0] == 12:
                w1 = pixels_to_norm1000(st.pixels[4:6], batch.shape1)
                w2 = pixels_to_norm1000(st.pixels[10:12], batch.shape2)
                w_hint = (
                    "(use rotate with wrist_direction_v1 or wrist_direction_v2, one view per turn)."
                    if prompt_mode == "pure"
                    else "(drag start_target='W' to tilt/re-orient the gripper in 6-DoF around TCP)."
                )
                lines.append(
                    f"Current yellow wrist handle W: VIEW 1 = [{int(round(w1[0]))}, {int(round(w1[1]))}], "
                    f"VIEW 2 = [{int(round(w2[0]))}, {int(round(w2[1]))}] {w_hint}"
                )
        lines.append(f"Current gripper state: {self._gripper_status_str(env)}")
        return "\n".join(lines)

    def step_turn(
        self,
        env,
        cmd: GUICommand,
        batch: CameraBatch,
        turn_idx: int = 0,
        max_turns: Optional[int] = None,
    ) -> tuple[
        ServoOutcome,
        Optional[tuple[tuple[int, int], tuple[int, int]]],
        Optional[np.ndarray],
        bool,
        Optional[str],
    ]:
        """Execute one full multi-turn CUA step (shared by external RL loops such as PEAR StatefulEnv).

        Returns:
            (outcome, epipolar_line_v2, last_click_v1, episode_done, slip_alert)
        """
        assert self.state is not None
        max_t = int(max_turns if max_turns is not None else self.config.max_vlm_turns)

        if self.prober is self.tracker:
            self.state = self.tracker.sync_for_action()
        cur_holding_before = self._is_holding_object(env)
        slip_alert: Optional[str] = None
        if self._was_holding and not cur_holding_before and self._gripper_cmd_state == "close":
            slip_alert = (
                "PROPRIOCEPTIVE ALERT: Finger gap dropped to empty — the held object SLIPPED OUT during movement! "
                "You are NO LONGER holding it. Open the gripper and re-grasp the target object."
            )
        self._was_holding = cur_holding_before

        if cmd.action == "done":
            if (
                cur_holding_before
                and (not self._done_holding_guard_used)
                and (turn_idx < max_t - 1)
            ):
                self._done_holding_guard_used = True
                return (
                    ServoOutcome(
                        converged=False,
                        contact_triggered=False,
                        steps_taken=0,
                        final_pixel_error=0.0,
                        reprobe_count=0,
                        message=(
                            "DONE rejected: gripper proprioception shows you are STILL HOLDING an object! "
                            "If the task requires placing/releasing the object, call gripper 'open' first, "
                            "verify placement, then call 'done' (or emit 'done' again if holding is intended)."
                        ),
                    ),
                    None,
                    None,
                    False,
                    slip_alert,
                )
            return (
                ServoOutcome(
                    converged=True,
                    contact_triggered=False,
                    steps_taken=0,
                    final_pixel_error=0.0,
                    reprobe_count=0,
                    message="Agent signaled DONE.",
                ),
                None,
                None,
                True,
                slip_alert,
            )

        try:
            outcome, epipolar_line_v2, last_click_v1 = self.execute_command(env, cmd, batch)
        except ConnectionError:
            # Propagate unreachable Grounder transport failures so RL engine can cleanly restart episode
            raise
        except Exception as exc:
            outcome = ServoOutcome(
                converged=False,
                contact_triggered=False,
                steps_taken=0,
                final_pixel_error=0.0,
                reprobe_count=0,
                message=f"Execution/grounding error: {exc}. Rephrase the target using visible landmarks.",
            )
            epipolar_line_v2, last_click_v1 = None, None

        if (
            not np.isfinite(outcome.final_pixel_error) and outcome.exit_reason not in ("low_confidence", "jacobian_unreliable")
            and self.config.mode == "hand_keypoints"
            and self.config.enable_self_discovery
        ):
            if not self._is_holding_object(env):
                try:
                    lift_d = np.zeros(self.config.dof, dtype=np.float64)
                    lift_d[2] = 0.06
                    env.move_delta(lift_d)
                    self.initialize(env)
                    outcome.message += " [Tracker lost visibility -> auto re-anchored hand keypoints!]"
                except Exception:
                    pass
            else:
                try:
                    if self._reanchor_while_holding(env):
                        outcome.message += " [Tracker lost held hand -> hold-safe translation-wiggle re-anchored!]"
                except Exception:
                    pass

        self._was_holding = self._is_holding_object(env)
        if self._gripper_cmd_state == "close" and cur_holding_before and (not self._was_holding) and slip_alert is None:
            slip_alert = (
                "PROPRIOCEPTIVE ALERT: Finger gap dropped to empty — the held object SLIPPED OUT during movement! "
                "You are NO LONGER holding it. Open the gripper and re-grasp the target object."
            )

        is_ok = bool(env.is_success()) if hasattr(env, "is_success") else False
        episode_done = bool(self.config.early_stop_on_success and is_ok) or ((turn_idx + 1) >= max_t)
        return outcome, epipolar_line_v2, last_click_v1, episode_done, slip_alert

    def run_episode(
        self,
        env,
        instruction: str,
        init_kpts: Optional[tuple[np.ndarray, np.ndarray]] = None,
        on_turn_callback: Optional[Callable[[TurnTrace, np.ndarray], None]] = None,
        on_servo_target_callback: Optional[Callable[[str, Optional[np.ndarray], Optional[dict]], None]] = None,
    ) -> EpisodeLog:
        """Execute a complete multi-turn task episode from raw uncalibrated cameras."""
        log = EpisodeLog(instruction=instruction)
        self._was_holding = False
        self._target_cb = on_servo_target_callback
        J0, _ = self.initialize(env, init_kpts=init_kpts)
        log.initial_jacobian = J0.copy()

        epipolar_line_v2 = None
        last_click_v1 = None
        done_holding_guard_used = False
        target_adapter = getattr(env, "adapter", env)

        def _cursor_norm(batch_cur: CameraBatch, st_cur: TrackingState) -> dict:
            tcp4 = st_cur.tcp_pixels()
            c1 = pixels_to_norm1000(tcp4[0:2], batch_cur.shape1)
            c2 = pixels_to_norm1000(tcp4[2:4], batch_cur.shape2)
            return {
                "view1": [round(float(c1[0]), 1), round(float(c1[1]), 1)],
                "view2": [round(float(c2[0]), 1), round(float(c2[1]), 1)],
            }

        for turn in range(self.config.max_vlm_turns):
            batch = env.read_cameras()
            assert self.state is not None
            self.state = self.tracker.update(batch)
            cursor_before = _cursor_norm(batch, self.state)
            cur_holding = self._is_holding_object(env)
            if self._was_holding and not cur_holding and self._gripper_cmd_state == "close":
                log.history.append(
                    "PROPRIOCEPTIVE ALERT: Finger gap dropped to empty — the held object SLIPPED OUT during movement! "
                    "You are NO LONGER holding it. Open the gripper and re-grasp the target object."
                )
            self._was_holding = cur_holding
            grip_status = self._gripper_status_str(env)
            prompt_img = render_cursor_overlay(
                batch,
                self.state,
                epipolar_line_v2=epipolar_line_v2,
                last_click_v1=last_click_v1,
                draw_grid=self.config.draw_coord_grid,
            )

            try:
                cmd = self.vlm.predict(
                    prompt_img,
                    instruction,
                    log.history,
                    batch=batch,
                    state=self.state,
                    gripper_status=grip_status,
                )
            except Exception as exc:
                log.turns = turn + 1
                err_msg = f"Format error: {exc}. Output ONLY one valid JSON action object."
                log.history.append(f"Turn {turn + 1} [PARSE_ERROR]: {err_msg}")
                trace = TurnTrace(
                    turn=turn + 1,
                    prompt_text=str(getattr(self.vlm, "last_prompt_text", "")),
                    raw_reasoning=str(getattr(self.vlm, "last_raw_reasoning", "")),
                    raw_content=str(getattr(self.vlm, "last_raw_content", "")),
                    action="parse_error",
                    gripper_status_before=grip_status,
                    cursor_before_norm1000=cursor_before,
                    cursor_after_norm1000=cursor_before,
                    outcome_message=err_msg,
                    vlm_time_s=round(float(getattr(self.vlm, "last_vlm_time_s", 0.0)), 2),
                    sim_steps_after=int(getattr(target_adapter, "sim_steps", 0)),
                    is_success_after=bool(env.is_success()) if hasattr(env, "is_success") else False,
                    parse_error=str(exc),
                )
                log.traces.append(trace)
                if on_turn_callback is not None:
                    on_turn_callback(trace, prompt_img)
                continue

            log.commands.append(cmd)
            log.turns = turn + 1

            if cmd.action == "done":
                cmd_dict = {
                    k: v
                    for k, v in asdict(cmd).items()
                    if k not in ("raw_text", "raw_reasoning", "grounding_info") and v is not None
                }
                # Proprioceptive safety guard (max 1 bounce-back): prevent premature DONE while still holding an object!
                if (
                    self._is_holding_object(env)
                    and (not done_holding_guard_used)
                    and (turn < self.config.max_vlm_turns - 1)
                ):
                    done_holding_guard_used = True
                    guard_msg = (
                        "DONE rejected: gripper proprioception shows you are STILL HOLDING an object! "
                        "If the task requires placing/releasing the object, call gripper 'open' first, "
                        "verify placement, then call 'done' (or emit 'done' again if holding is intended)."
                    )
                    log.history.append(f"Turn {turn + 1} [DONE]: {guard_msg}")
                    trace = TurnTrace(
                        turn=turn + 1,
                        prompt_text=str(getattr(self.vlm, "last_prompt_text", "")),
                        raw_reasoning=cmd.raw_reasoning,
                        raw_content=cmd.raw_text,
                        thought=cmd.thought,
                        action="done",
                        command=cmd_dict,
                        gripper_status_before=grip_status,
                        cursor_before_norm1000=cursor_before,
                        cursor_after_norm1000=cursor_before,
                        outcome_message=guard_msg,
                        converged=False,
                        vlm_time_s=round(float(getattr(self.vlm, "last_vlm_time_s", 0.0)), 2),
                        sim_steps_after=int(getattr(target_adapter, "sim_steps", 0)),
                        is_success_after=bool(env.is_success()) if hasattr(env, "is_success") else False,
                    )
                    log.traces.append(trace)
                    if on_turn_callback is not None:
                        on_turn_callback(trace, prompt_img)
                    continue

                log.history.append("Agent signaled DONE.")
                done_ok = bool(env.is_success()) if hasattr(env, "is_success") else False
                trace = TurnTrace(
                    turn=turn + 1,
                    prompt_text=str(getattr(self.vlm, "last_prompt_text", "")),
                    raw_reasoning=cmd.raw_reasoning,
                    raw_content=cmd.raw_text,
                    thought=cmd.thought,
                    action="done",
                    command=cmd_dict,
                    gripper_status_before=grip_status,
                    cursor_before_norm1000=cursor_before,
                    cursor_after_norm1000=cursor_before,
                    outcome_message="Agent signaled DONE.",
                    converged=True,
                    vlm_time_s=round(float(getattr(self.vlm, "last_vlm_time_s", 0.0)), 2),
                    sim_steps_after=int(getattr(target_adapter, "sim_steps", 0)),
                    is_success_after=done_ok,
                )
                log.traces.append(trace)
                if on_turn_callback is not None:
                    on_turn_callback(trace, prompt_img)
                break

            try:
                outcome, epipolar_line_v2, last_click_v1 = self.execute_command(env, cmd, batch)
            except Exception as exc:
                outcome = ServoOutcome(
                    converged=False,
                    contact_triggered=False,
                    steps_taken=0,
                    final_pixel_error=0.0,
                    reprobe_count=0,
                    message=f"Execution/grounding error: {exc}. Rephrase the target using visible landmarks.",
                )
                epipolar_line_v2, last_click_v1 = None, None

            if (
                not np.isfinite(outcome.final_pixel_error) and outcome.exit_reason not in ("low_confidence", "jacobian_unreliable")
                and self.config.mode == "hand_keypoints"
                and self.config.enable_self_discovery
            ):
                if not self._is_holding_object(env):
                    # Open gripper lost visibility -> lift slightly and run full self-discovery!
                    try:
                        lift_d = np.zeros(self.config.dof, dtype=np.float64)
                        lift_d[2] = 0.06
                        env.move_delta(lift_d)
                        self.initialize(env)
                        outcome.message += " [Tracker lost visibility -> auto re-anchored hand keypoints!]"
                    except Exception:
                        pass
                else:
                    # Holding object lost closed-fingertip visibility -> hold-safe translation-wiggle re-anchor!
                    try:
                        if self._reanchor_while_holding(env):
                            outcome.message += " [Tracker lost held hand -> hold-safe translation-wiggle re-anchored!]"
                    except Exception:
                        pass

            log.outcomes.append(outcome)
            log.total_servo_steps += outcome.steps_taken
            log.total_reprobes += outcome.reprobe_count
            if outcome.epipolar_rejected:
                log.epipolar_rejections += 1

            batch_after = env.read_cameras()
            cursor_after = _cursor_norm(batch_after, self.state)
            is_ok = bool(env.is_success()) if hasattr(env, "is_success") else False
            self._was_holding = self._is_holding_object(env)

            cmd_dict = {
                k: v
                for k, v in asdict(cmd).items()
                if k not in ("raw_text", "raw_reasoning", "grounding_info") and v is not None
            }

            act_summary = self.format_action_summary(cmd)
            log.history.append(f"Turn {turn + 1} [{act_summary}]: {outcome.message}")

            g_info = cmd.grounding_info
            g_time = 0.0
            if isinstance(g_info, dict):
                g_time += float(g_info.get("ground_time_s", 0.0) or 0.0)
                g_time += float(g_info.get("closeup_time_s", 0.0) or 0.0)
                for sub_k in ("start", "end", "held_object_align"):
                    sub = g_info.get(sub_k)
                    if isinstance(sub, dict):
                        g_time += float(sub.get("ground_time_s", 0.0) or 0.0)

            trace = TurnTrace(
                turn=turn + 1,
                prompt_text=str(getattr(self.vlm, "last_prompt_text", "")),
                raw_reasoning=cmd.raw_reasoning,
                raw_content=cmd.raw_text,
                thought=cmd.thought,
                action=cmd.action,
                command=cmd_dict,
                grounding_info=g_info,
                gripper_status_before=grip_status,
                cursor_before_norm1000=cursor_before,
                cursor_after_norm1000=cursor_after,
                outcome_message=outcome.message,
                converged=outcome.converged,
                contact_triggered=outcome.contact_triggered,
                epipolar_rejected=outcome.epipolar_rejected,
                epipolar_residual=round(outcome.epipolar_residual, 4),
                servo_steps=outcome.steps_taken,
                servo_iterations=outcome.iterations,
                exit_reason=outcome.exit_reason,
                executor=outcome.diagnostics if os.getenv("WIGGLE_EXECUTOR_LOG") != "off" else {},
                final_pixel_error=round(outcome.final_pixel_error, 2),
                reprobe_count=outcome.reprobe_count,
                vlm_time_s=round(float(getattr(self.vlm, "last_vlm_time_s", 0.0)) + g_time, 2),
                sim_steps_after=int(getattr(target_adapter, "sim_steps", 0)),
                is_success_after=is_ok,
            )
            log.traces.append(trace)
            if on_turn_callback is not None:
                on_turn_callback(trace, prompt_img)

            if self.config.early_stop_on_success and is_ok:
                break

        log.final_jacobian = None if self.J is None else self.J.copy()
        return log
