"""Active Jacobian probing, zero-calibration SVD epipolar verification, and GUI-to-pixel geometry."""

from __future__ import annotations

from dataclasses import dataclass
import os
from wiggle2click import execution as ex
from typing import Literal, Optional, Sequence
import numpy as np

from wiggle2click.types import TrackingState


@dataclass
class ProbeConfig:
    """Configuration for active micro-probing (Theorem 1 trade-off)."""

    delta_trans: float = 0.015       # meters (optimal ~1.5 cm under typical pixel noise & perspective)
    delta_rot: float = np.deg2rad(10.0)  # radians (~10 deg for yaw / 6-DoF orientation)
    method: Literal["central", "forward"] = "central"
    settle_steps: int = 1            # extra camera frames to flush after each micro-wiggle


@dataclass
class EpipolarCheckResult:
    """Result of zero-calibration SVD local epipolar consistency check (Proposition 3)."""

    is_consistent: bool
    residual: float                  # |n^T e| / ||e|| in [0, 1]
    null_vector: np.ndarray          # (4,) unit left singular vector n with n^T J_tcp = 0
    singular_values: np.ndarray      # (3,) or (4,) singular values of J_tcp


def norm1000_to_pixels(uv_norm: Sequence[float], img_shape: tuple[int, int]) -> np.ndarray:
    """Convert normalized [0, 1000] x [0, 1000] GUI coords to raw image pixels (u, v)."""
    h, w = img_shape
    u = float(uv_norm[0]) * (w - 1) / 1000.0
    v = float(uv_norm[1]) * (h - 1) / 1000.0
    return np.array([u, v], dtype=np.float64)


def pixels_to_norm1000(uv_pix: Sequence[float], img_shape: tuple[int, int]) -> np.ndarray:
    """Convert raw pixel coordinates (u, v) to [0, 1000] x [0, 1000] GUI coords."""
    h, w = img_shape
    u = np.clip(float(uv_pix[0]) * 1000.0 / max(w - 1, 1), 0.0, 1000.0)
    v = np.clip(float(uv_pix[1]) * 1000.0 / max(h - 1, 1), 0.0, 1000.0)
    return np.array([u, v], dtype=np.float64)


def extract_tcp_jacobian_4x3(J: np.ndarray) -> np.ndarray:
    """Extract the 4x3 TCP translation Jacobian from any 3-DoF (4x3), 4-DoF (8x4), or 6-DoF (12x6) J.

    Because the TCP center is the midpoint of left & right fingertips:
      u_tcp^(c) = 0.5 * (u_L^(c) + u_R^(c)),
    its Jacobian with respect to translation (x, y, z) is the exact average of the two fingertip blocks.
    """
    m, d = J.shape
    if d < 3:
        raise ValueError(f"Expected at least 3 control DoF, got J shape {J.shape}.")
    J_trans = J[:, :3]
    if m == 4:
        return J_trans.copy()
    if m == 8:
        j_v1 = 0.5 * (J_trans[0:2, :] + J_trans[2:4, :])
        j_v2 = 0.5 * (J_trans[4:6, :] + J_trans[6:8, :])
        return np.vstack([j_v1, j_v2])
    if m == 12:
        j_v1 = 0.5 * (J_trans[0:2, :] + J_trans[2:4, :])
        j_v2 = 0.5 * (J_trans[6:8, :] + J_trans[8:10, :])
        return np.vstack([j_v1, j_v2])
    raise ValueError(f"Unsupported visual dim m={m}; expected 4, 8, or 12.")


def epipolar_consistency_check(
    J: np.ndarray,
    e_tcp: np.ndarray,
    tau_epi: float = 0.28,
    min_disp_pixels: float = 8.0,
    min_abs_epi_px: float = 18.0,
) -> EpipolarCheckResult:
    """Zero-calibration local epipolar verification via SVD left nullspace of J_tcp (Section 2.4).

    For a full-rank dual-view Jacobian J_tcp in R^{4 x 3}, its unique unit left singular vector
    n in R^4 corresponding to the zero singular value spans Col(J_tcp)^perp, which is the exact
    first-order local epipolar constraint between the two uncalibrated cameras.

    Rejects a click only when BOTH the normalized residual |n^T e| / ||e|| > tau_epi AND the
    absolute orthogonal epipolar error |n^T e| > min_abs_epi_px (preventing false rejections on
    short fine-adjustment clicks near the current cursor).
    """
    J_tcp = extract_tcp_jacobian_4x3(J)
    U, s, _ = np.linalg.svd(J_tcp, full_matrices=True)
    # U has shape (4, 4); last column U[:, 3] spans Col(J_tcp)^perp (unique left nullvector)
    n = U[:, 3].astype(np.float64)
    n = n / (np.linalg.norm(n) + 1e-12)

    e_vec = np.asarray(e_tcp, dtype=np.float64).reshape(4)
    e_norm = float(np.linalg.norm(e_vec))
    if e_norm < min_disp_pixels:
        return EpipolarCheckResult(
            is_consistent=True,
            residual=0.0,
            null_vector=n,
            singular_values=s,
        )

    abs_epi = float(abs(np.dot(n, e_vec)))
    residual = abs_epi / e_norm
    is_consistent = (residual <= tau_epi) or (abs_epi <= min_abs_epi_px)
    return EpipolarCheckResult(
        is_consistent=is_consistent,
        residual=residual,
        null_vector=n,
        singular_values=s,
    )


def compute_epipolar_line_view2(
    u0_tcp: np.ndarray,
    u1_target: np.ndarray,
    null_vector: np.ndarray,
    img2_shape: tuple[int, int],
) -> Optional[tuple[tuple[int, int], tuple[int, int]]]:
    """Compute clipped View-2 pixel segment of the local epipolar line consistent with View-1 click.

    Solves: n1^T (u1_target - u1_0) + n2^T (u2 - u2_0) = 0
    for u2 = (x, y) inside [0, W2-1] x [0, H2-1].
    """
    n1 = null_vector[0:2]
    n2 = null_vector[2:4]
    if np.linalg.norm(n2) < 1e-8:
        return None

    u1_0 = u0_tcp[0:2]
    u2_0 = u0_tcp[2:4]
    # Line equation: a*x + b*y + c = 0
    a, b = float(n2[0]), float(n2[1])
    c = float(np.dot(n1, u1_target - u1_0) - np.dot(n2, u2_0))

    h, w = img2_shape
    candidates: list[tuple[float, float]] = []
    # Intersect with x = 0 and x = w - 1
    if abs(b) > 1e-8:
        for x in (0.0, float(w - 1)):
            y = -(a * x + c) / b
            if 0.0 <= y <= h - 1:
                candidates.append((x, y))
    # Intersect with y = 0 and y = h - 1
    if abs(a) > 1e-8:
        for y in (0.0, float(h - 1)):
            x = -(b * y + c) / a
            if 0.0 <= x <= w - 1:
                candidates.append((x, y))

    # Deduplicate corners
    unique: list[tuple[float, float]] = []
    for pt in candidates:
        if all(np.hypot(pt[0] - q[0], pt[1] - q[1]) > 1.0 for q in unique):
            unique.append(pt)
    if len(unique) < 2:
        return None
    p0 = (int(round(unique[0][0])), int(round(unique[0][1])))
    p1 = (int(round(unique[1][0])), int(round(unique[1][1])))
    return p0, p1


def resolve_pinch_symmetry(u_curr: np.ndarray, u_target: np.ndarray) -> np.ndarray:
    """Eliminate unnecessary 180-deg wrist rotation for symmetric parallel-jaw grippers.

    For 4-DoF 2-fingertip targets u = [pL1, pR1, pL2, pR2] (m=8), compares identity pairing
    vs swapped pairing [pR1, pL1, pR2, pL2] and returns the permutation with smaller fingertip travel.
    """
    m = u_target.shape[0]
    if m == 8:
        swapped = np.concatenate([
            u_target[2:4], u_target[0:2],
            u_target[6:8], u_target[4:6],
        ])
        d_id = float(np.linalg.norm(u_target - u_curr))
        d_sw = float(np.linalg.norm(swapped - u_curr))
        return swapped if d_sw < d_id else u_target.copy()
    if m == 12:
        # 6-DoF: [pL1, pR1, pW1, pL2, pR2, pW2] -> swap L & R, keep wrist W fixed
        swapped = np.concatenate([
            u_target[2:4], u_target[0:2], u_target[4:6],
            u_target[8:10], u_target[6:8], u_target[10:12],
        ])
        d_id = float(np.linalg.norm(u_target - u_curr))
        d_sw = float(np.linalg.norm(swapped - u_curr))
        return swapped if d_sw < d_id else u_target.copy()
    return u_target.copy()


def compute_hover_target(
    u_target: np.ndarray,
    J: np.ndarray,
    hover_meters: float = 0.08,
) -> np.ndarray:
    """Compute camera-agnostic pre-grasp hover pixel target using z-column j_z = J[:, 2].

    Works even if cameras are mounted sideways or upside-down, because J[:, 2] directly encodes
    the exact pixel displacement induced by moving along robot world +z (upward).
    """
    j_z = J[:, 2]
    return u_target + hover_meters * j_z


def estimate_hand_lever_arms(
    J_tcp: np.ndarray,
    state: TrackingState,
    default_finger_half: float = 0.036,
    default_wrist_len: float = 0.090,
    gripper_width_m: Optional[float] = None,
) -> tuple[float, float]:
    """Zero-calibration rigid hand lever-arm calibration (embodiment-agnostic).

    When proprioceptive finger opening `gripper_width_m` is available (> 1 cm), uses the exact
    physical parallel-jaw half-span `0.5 * gripper_width_m` (immune to fingertip occlusion or
    outer-blade silhouette inflation, working identically on Franka 8 cm, Robotiq 14 cm, WidowX 6 cm, etc.).
    Otherwise falls back to measuring `L_f` (and `L_w`) directly from the probed Jacobian `J_tcp`.
    """
    m = state.pixels.shape[0]
    if m < 8:
        L_f_fb = (
            0.5 * float(gripper_width_m)
            if (gripper_width_m is not None and float(gripper_width_m) > 0.01)
            else default_finger_half
        )
        return L_f_fb, default_wrist_len
    v2_off = 4 if m == 8 else 6
    u_L0 = np.concatenate([state.pixels[0:2], state.pixels[v2_off:v2_off + 2]])
    u_R0 = np.concatenate([state.pixels[2:4], state.pixels[v2_off + 2:v2_off + 4]])
    u_mid0 = 0.5 * (u_L0 + u_R0)

    if gripper_width_m is not None and float(gripper_width_m) > 0.01:
        L_f = 0.5 * float(gripper_width_m)
    else:
        r_lr = np.linalg.lstsq(J_tcp, u_R0 - u_L0, rcond=None)[0]
        L_f = float(np.clip(0.5 * float(np.linalg.norm(r_lr)), 0.005, 0.25))

    L_w = default_wrist_len
    if m == 12:
        u_W0 = np.concatenate([state.pixels[4:6], state.pixels[10:12]])
        r_W = np.linalg.lstsq(J_tcp, u_W0 - u_mid0, rcond=None)[0]
        L_w = float(np.clip(float(np.linalg.norm(r_W)), 0.020, 0.35))
    return L_f, L_w


def _orthonormal_hand_frame(v_finger: np.ndarray, v_wrist: np.ndarray) -> np.ndarray:
    """Build right-handed SO(3) hand basis E = [e1, e2, e3] from finger half-axis and wrist axis."""
    e1 = v_finger / (float(np.linalg.norm(v_finger)) + 1e-12)
    w_orth = v_wrist - float(np.dot(v_wrist, e1)) * e1
    if float(np.linalg.norm(w_orth)) < 1e-6:
        # Degenerate fallback: pick an orthogonal axis
        fallback = np.array([1.0, 0.0, 0.0]) if abs(e1[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        w_orth = fallback - float(np.dot(fallback, e1)) * e1
    e2 = w_orth / (float(np.linalg.norm(w_orth)) + 1e-12)
    e3 = np.cross(e1, e2)
    return np.column_stack([e1, e2, e3])


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """SO(3) exponential map exp([axis]_x * angle)."""
    c, s = float(np.cos(angle)), float(np.sin(angle))
    k = axis / (float(np.linalg.norm(axis)) + 1e-12)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)


def plan_geodesic_6dof_stages(
    J_tcp: np.ndarray,
    state: TrackingState,
    u_target_12: np.ndarray,
    max_stage_rot_deg: float = 45.0,
    allow_pinch_symmetry: bool = True,
) -> tuple[list[np.ndarray], float, bool]:
    """Universal zero-calibration SO(3) geodesic waypoint staging for large 6-DoF rotations.

    Purely from the current 3 keypoints `state.pixels`, target 3 keypoints `u_target_12`, and
    probed translation Jacobian `J_tcp (4x3)` (ZERO camera calibration, ZERO URDF, ZERO task hacks!):
      1. Lifts current & target 3-keypoint constellations into local 3D hand frames via `lstsq(J_tcp, du)`.
      2. If `allow_pinch_symmetry=True`, checks both `(p0*, p1*)` and `(p1*, p0*)` parallel-jaw finger
         assignments and picks whichever yields the strictly shorter SO(3) geodesic rotation angle `theta`
         (camera-orientation invariant, works even under mirrored or upside-down cameras!).
      3. If `theta > max_stage_rot_deg`, inserts intermediate geodesic 3-point 2D targets so each
         closed-loop servo stage stays strictly inside the local Jacobian's linear convergence basin.

    Returns:
        (stage_targets, total_rot_deg, swapped_lr) where `stage_targets[-1]` is the symmetry-resolved target.
    """
    if state.pixels.shape[0] != 12 or u_target_12.shape[0] != 12:
        return [u_target_12.copy()], 0.0, False

    def _split3(u12: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0 = np.concatenate([u12[0:2], u12[6:8]])
        p1 = np.concatenate([u12[2:4], u12[8:10]])
        pW = np.concatenate([u12[4:6], u12[10:12]])
        return p0, p1, pW

    c0, c1, cW = _split3(state.pixels)
    t0, t1, tW = _split3(u_target_12)
    u_mid_cur = 0.5 * (c0 + c1)
    u_mid_tgt = 0.5 * (t0 + t1)

    v_f_cur = np.linalg.lstsq(J_tcp, 0.5 * (c0 - c1), rcond=None)[0]
    v_w_cur = np.linalg.lstsq(J_tcp, cW - u_mid_cur, rcond=None)[0]
    v_f_tgt = np.linalg.lstsq(J_tcp, 0.5 * (t0 - t1), rcond=None)[0]
    v_w_tgt = np.linalg.lstsq(J_tcp, tW - u_mid_tgt, rcond=None)[0]

    E_cur = _orthonormal_hand_frame(v_f_cur, v_w_cur)
    E_tgt = _orthonormal_hand_frame(v_f_tgt, v_w_tgt)
    R_rel = E_tgt @ E_cur.T
    theta = float(np.arccos(float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))))

    swapped_lr = False
    u_final = u_target_12.copy()
    if allow_pinch_symmetry:
        E_tgt_sw = _orthonormal_hand_frame(-v_f_tgt, v_w_tgt)
        R_rel_sw = E_tgt_sw @ E_cur.T
        theta_sw = float(np.arccos(float(np.clip(0.5 * (np.trace(R_rel_sw) - 1.0), -1.0, 1.0))))
        if theta_sw + 1e-3 < theta:
            swapped_lr = True
            v_f_tgt = -v_f_tgt
            R_rel = R_rel_sw
            theta = theta_sw
            u_final = np.concatenate([
                u_target_12[2:4], u_target_12[0:2], u_target_12[4:6],
                u_target_12[8:10], u_target_12[6:8], u_target_12[10:12],
            ])

    theta_deg = float(np.rad2deg(theta))
    if theta_deg <= max_stage_rot_deg or theta < 1e-4:
        return [u_final], theta_deg, swapped_lr

    # Extract rotation axis of R_rel (handle theta ~ pi safely via symmetric eigenvectors)
    sin_th = float(np.sin(theta))
    if abs(sin_th) > 1e-4:
        axis = np.array([
            R_rel[2, 1] - R_rel[1, 2],
            R_rel[0, 2] - R_rel[2, 0],
            R_rel[1, 0] - R_rel[0, 1],
        ], dtype=np.float64) / (2.0 * sin_th)
    else:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (R_rel + R_rel.T))
        axis = eigvecs[:, int(np.argmax(eigvals))]
    axis = axis / (float(np.linalg.norm(axis)) + 1e-12)

    n_stages = min(3, max(2, int(np.ceil(theta_deg / max_stage_rot_deg))))
    lf_cur, lf_tgt = float(np.linalg.norm(v_f_cur)), float(np.linalg.norm(v_f_tgt))
    lw_cur, lw_tgt = float(np.linalg.norm(v_w_cur)), float(np.linalg.norm(v_w_tgt))
    f_unit_cur = v_f_cur / (lf_cur + 1e-12)
    w_unit_cur = v_w_cur / (lw_cur + 1e-12)

    stages: list[np.ndarray] = []
    for k in range(1, n_stages):
        s = float(k) / float(n_stages)
        R_s = _rodrigues(axis, s * theta)
        lf_s = (1.0 - s) * lf_cur + s * lf_tgt
        lw_s = (1.0 - s) * lw_cur + s * lw_tgt
        u_tcp_s = (1.0 - s) * u_mid_cur + s * u_mid_tgt
        p0_s = u_tcp_s + J_tcp @ (lf_s * (R_s @ f_unit_cur))
        p1_s = u_tcp_s - J_tcp @ (lf_s * (R_s @ f_unit_cur))
        pW_s = u_tcp_s + J_tcp @ (lw_s * (R_s @ w_unit_cur))
        stages.append(np.concatenate([p0_s[0:2], p1_s[0:2], pW_s[0:2], p0_s[2:4], p1_s[2:4], pW_s[2:4]]))
    stages.append(u_final)
    return stages, theta_deg, swapped_lr


class ActiveJacobianProber:
    """Estimates the local image Jacobian J = du/dx online via orthogonal micro-wiggles."""

    def __init__(self, dof: int = 4, config: Optional[ProbeConfig] = None):
        if dof not in (3, 4, 6):
            raise ValueError(f"Supported DoF are 3, 4, or 6; got {dof}.")
        self.dof = dof
        self.config = config or ProbeConfig()

    def probe_step_vector(self) -> np.ndarray:
        """Per-axis perturbation magnitudes [dx, dy, dz, (dyaw), (drx, dry)]."""
        steps = [self.config.delta_trans] * 3
        if self.dof == 4:
            steps.append(self.config.delta_rot)
        elif self.dof == 6:
            steps.extend([self.config.delta_rot] * 3)
        return np.array(steps, dtype=np.float64)

    def _refresh(self, env, tracker, previous, translation, delta=None):
        trace = ex.current.get()
        mode = os.getenv("WIGGLE_VALIDATE_JACOBIAN", "0")
        validate = mode in ("1", "shadow") and previous is not None
        for attempt in range(2):
            returns = [] if validate else None
            if trace is not None:
                trace["reprobes"] = trace.get("reprobes", 0) + 1
            if translation or attempt:
                J, state = self._translation(env, tracker, previous, delta, returns)
            else:
                J, state = self._full(env, tracker, previous, returns)
            if not validate:
                return J, state
            check = ex.check_translation(J, state, returns)
            if trace is not None:
                check.update(attempt=attempt, enforced=mode == "1")
                if trace["detailed"]:
                    check["candidate"] = [ex.vector(row) for row in J]
                trace["probes"].append(check)
            if mode == "shadow" or not check["would_reject"]:
                if (translation or attempt) and hasattr(tracker, "sync_kinematics"):
                    tracker.sync_kinematics(J)
                return J, state
            # A failed reanchor changes the frame. Never steer with a stale
            # matrix. Spend at most one extra translation probe per action.
            if attempt or (trace is not None and trace.get("retry_used")):
                raise ex.UnreliableJacobian(state)
            if trace is not None:
                trace["retry_used"] = True
        raise AssertionError("unreachable")

    def probe(self, env, tracker, J_prev: Optional[np.ndarray] = None) -> tuple[np.ndarray, TrackingState]:
        if J_prev is None:
            return self._full(env, tracker, None, None)
        return self._refresh(env, tracker, J_prev, False)

    def probe_translation(self, env, tracker, J_prev, delta_trans=None):
        return self._refresh(env, tracker, J_prev, True, delta_trans)

    def _full(self, env, tracker, J_prev, returns):
        """Run orthogonal micro-wiggles in free space and estimate J_0 in R^{m x d}.

        Uses central difference by default (+delta/2, -delta, +delta/2 -> returns exactly to start
        with zero net drift and cancels first-order perspective curvature bias).
        When `J_prev` is provided (mid-episode re-probe), passes action hints to `tracker` and
        preserves/fills occluded landmark rows instead of zeroing them out.
        """
        deltas = self.probe_step_vector()
        state0 = tracker.update(env.read_cameras())
        m = state0.pixels.shape[0]
        J = J_prev.copy() if (J_prev is not None and J_prev.shape == (m, self.dof)) else np.zeros((m, self.dof), dtype=np.float64)
        has_prev = J_prev is not None and J_prev.shape == (m, self.dof)

        def _hint(dx_cmd: np.ndarray, fb) -> None:
            if has_prev and hasattr(tracker, "set_action_hint"):
                dx_eff = fb.applied_delta if (fb is not None and fb.applied_delta is not None) else dx_cmd
                tracker.set_action_hint(J=J, delta_x=dx_eff)

        def _fill_occluded_trans(col_idx: int, vis_ok: np.ndarray) -> None:
            if col_idx >= 3 or m not in (8, 12):
                return
            v2_off = 4 if m == 8 else 6
            n_pts = 2 if m == 8 else 3
            for v_off in (0, v2_off):
                good_vals = [J[v_off + 2 * i:v_off + 2 * i + 2, col_idx] for i in range(n_pts) if vis_ok[v_off + 2 * i]]
                if good_vals:
                    mean_v = np.mean(np.asarray(good_vals), axis=0)
                    for i in range(n_pts):
                        if not vis_ok[v_off + 2 * i]:
                            J[v_off + 2 * i:v_off + 2 * i + 2, col_idx] = mean_v

        for axis in range(self.dof):
            step_mag = deltas[axis]
            e_axis = np.zeros(self.dof, dtype=np.float64)
            e_axis[axis] = 1.0

            if self.config.method == "central":
                half = 0.5 * step_mag
                fb_pos = env.move_delta(half * e_axis)
                _hint(half * e_axis, fb_pos)
                s_pos = self._read_settled(env, tracker)
                fb_neg = env.move_delta(-step_mag * e_axis)
                _hint(-step_mag * e_axis, fb_neg)
                s_neg = self._read_settled(env, tracker)
                # Return exactly to origin
                fb_ret = env.move_delta(half * e_axis)
                _hint(half * e_axis, fb_ret)
                state_last = self._read_settled(env, tracker)

                # Use actual applied delta if available (handles clipped/compliant motion)
                if fb_pos.applied_delta is not None and fb_neg.applied_delta is not None:
                    actual_span = float(fb_pos.applied_delta[axis] - (fb_pos.applied_delta[axis] + fb_neg.applied_delta[axis]))
                    denom = actual_span if abs(actual_span) > 1e-6 else step_mag
                else:
                    denom = step_mag
                col = (s_pos.pixels - s_neg.pixels) / denom
                vis_ok = np.minimum(s_pos.visibility, s_neg.visibility) > 0.2
                if has_prev:
                    J[vis_ok, axis] = col[vis_ok]
                else:
                    J[:, axis] = col
                _fill_occluded_trans(axis, vis_ok)
                if returns is not None and axis < 3:
                    returns.append((s_neg, state_last, half * e_axis, vis_ok))
                state0 = state_last
            else:
                # Forward difference (+delta then return -delta)
                s_base = tracker.update(env.read_cameras())
                fb_pos = env.move_delta(step_mag * e_axis)
                _hint(step_mag * e_axis, fb_pos)
                s_pos = self._read_settled(env, tracker)
                fb_ret = env.move_delta(-step_mag * e_axis)
                _hint(-step_mag * e_axis, fb_ret)
                state0 = self._read_settled(env, tracker)

                denom = (
                    float(fb_pos.applied_delta[axis])
                    if (fb_pos.applied_delta is not None and abs(fb_pos.applied_delta[axis]) > 1e-6)
                    else step_mag
                )
                col = (s_pos.pixels - s_base.pixels) / denom
                vis_ok = np.minimum(s_pos.visibility, s_base.visibility) > 0.2
                if has_prev:
                    J[vis_ok, axis] = col[vis_ok]
                else:
                    J[:, axis] = col
                _fill_occluded_trans(axis, vis_ok)
                if returns is not None and axis < 3:
                    returns.append((s_pos, state0, -step_mag * e_axis, vis_ok))

        return J, state0

    def _translation(self, env, tracker, J_prev, delta_trans, returns):
        """Safe 3-axis translation-only micro-reprobe (~0.3s, zero wrist rotation).

        Refreshes the translation columns J[:, 0:3] without twisting the wrist (safe even while
        carrying a rim-grasped object!). Uses central difference on x, y and upward-only (+delta, -delta)
        on z so the robot never dips below its current height.
        """
        step_mag = float(delta_trans if delta_trans is not None else self.config.delta_trans)
        J = J_prev.copy()
        state0 = tracker.update(env.read_cameras())

        for axis in range(3):
            e_axis = np.zeros(self.dof, dtype=np.float64)
            e_axis[axis] = 1.0
            if axis < 2:
                half = 0.5 * step_mag
                d_pos = half * e_axis
                fb_pos = env.move_delta(d_pos)
                if hasattr(tracker, "set_action_hint"):
                    tracker.set_action_hint(J=J, delta_x=(fb_pos.applied_delta if fb_pos.applied_delta is not None else d_pos))
                s_pos = self._read_settled(env, tracker)
                d_neg = -step_mag * e_axis
                fb_neg = env.move_delta(d_neg)
                if hasattr(tracker, "set_action_hint"):
                    tracker.set_action_hint(J=J, delta_x=(fb_neg.applied_delta if fb_neg.applied_delta is not None else d_neg))
                s_neg = self._read_settled(env, tracker)
                fb_ret = env.move_delta(d_pos)
                if hasattr(tracker, "set_action_hint"):
                    tracker.set_action_hint(J=J, delta_x=(fb_ret.applied_delta if fb_ret.applied_delta is not None else d_pos))
                state0 = self._read_settled(env, tracker)
                if fb_pos.applied_delta is not None and fb_neg.applied_delta is not None:
                    actual_span = float(-fb_neg.applied_delta[axis])
                    denom = actual_span if abs(actual_span) > 1e-6 else step_mag
                else:
                    denom = step_mag
                col = (s_pos.pixels - s_neg.pixels) / denom
                vis_ok = np.minimum(s_pos.visibility, s_neg.visibility) > 0.2
                J[vis_ok, axis] = col[vis_ok]
                if returns is not None:
                    returns.append((s_neg, state0, d_pos, vis_ok))
            else:
                # Upward-only z micro-wiggle (+step, -step) so a carried object never bumps the table
                s_base = state0
                d_up = step_mag * e_axis
                fb_pos = env.move_delta(d_up)
                if hasattr(tracker, "set_action_hint"):
                    tracker.set_action_hint(J=J, delta_x=(fb_pos.applied_delta if fb_pos.applied_delta is not None else d_up))
                s_pos = self._read_settled(env, tracker)
                fb_dn = env.move_delta(-d_up)
                if hasattr(tracker, "set_action_hint"):
                    tracker.set_action_hint(J=J, delta_x=(fb_dn.applied_delta if fb_dn.applied_delta is not None else -d_up))
                state0 = self._read_settled(env, tracker)
                denom = (
                    float(fb_pos.applied_delta[axis])
                    if (fb_pos.applied_delta is not None and abs(fb_pos.applied_delta[axis]) > 1e-6)
                    else step_mag
                )
                col = (s_pos.pixels - s_base.pixels) / denom
                vis_ok = np.minimum(s_pos.visibility, s_base.visibility) > 0.2
                J[vis_ok, axis] = col[vis_ok]

                if returns is not None:
                    returns.append((s_pos, state0, -d_up, vis_ok))

        if returns is None and hasattr(tracker, "sync_kinematics"):
            tracker.sync_kinematics(J)
        return J, state0

    def _read_settled(self, env, tracker) -> TrackingState:
        state = tracker.update(env.read_cameras())
        for _ in range(max(0, self.config.settle_steps - 1)):
            state = tracker.update(env.read_cameras())
        return state
