"""Weighted Levenberg-Marquardt IBVS + Safeguarded Broyden Rank-1 Update + Auto Re-Probing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from wiggle2click import execution as ex
from wiggle2click.geometry import ActiveJacobianProber
from wiggle2click.types import ServoOutcome, TrackingState


@dataclass
class BroydenServoConfig:
    """Hyperparameters for closed-loop visual servoing (Section 2.5)."""

    alpha: float = 0.55                 # proportional visual-servoing gain
    lam0: float = 1e-2                  # base LM damping (for sub-millimeter precision near target)
    lam_gamma: float = 1e-3             # error-proportional LM damping (smooth motion when far)
    max_step_trans: float = 0.022       # max 2.2 cm translation per servo tick (safe & tracker-friendly)
    max_step_rot: float = np.deg2rad(12.0)  # max 12 deg rotation per servo tick
    pixel_tol: float = 1.6              # convergence threshold (weighted RMS pixel error)
    max_servo_steps: int = 45           # max closed-loop iterations per GUI primitive
    broyden_beta: float = 0.55          # damped Broyden step size in (0, 1]
    broyden_eps: float = 1e-6           # numerical stability denominator
    delta_min_trans: float = 0.002      # dead-zone (2 mm) to avoid dividing by tracker noise
    delta_min_rot: float = np.deg2rad(1.0)
    reprobe_residual_thresh: float = 0.48   # normalized residual rho_k threshold (camera kick!)
    reprobe_streak_thresh: int = 2      # consecutive high-residual free-space steps before re-probe
    reprobe_eta: float = 2.0            # pixel denominator floor in residual rho_k
    max_reprobes_per_cmd: int = 2       # safety cap per single GUI command
    refresh_rot_rad: float = 0.0        # optional (>0) SO(3) auto template refresh (off by default to avoid drift bake-in)
    plateau_window: int = 8             # early-stop when damped-LM stays truly flat at stationary minimum (0 disables)
    plateau_min_improve_px: float = 0.25  # minimum RMS pixel drop over plateau_window steps to keep servoing


class WeightedBroydenServo:
    """Closed-loop visibility-weighted damped least-squares servo with online Broyden updates."""

    def __init__(
        self,
        dof: int = 4,
        prober: Optional[ActiveJacobianProber] = None,
        config: Optional[BroydenServoConfig] = None,
    ):
        self.dof = dof
        self.prober = prober or ActiveJacobianProber(dof=dof)
        self.config = config or BroydenServoConfig()
        self.legacy_feedback = False

    def clip_delta(self, dx: np.ndarray) -> np.ndarray:
        """Separately clip translation norm and rotation norm for safe compliant control."""
        out = dx.copy()
        trans_norm = float(np.linalg.norm(out[:3]))
        if trans_norm > self.config.max_step_trans:
            out[:3] *= self.config.max_step_trans / trans_norm
        if self.dof > 3:
            rot_norm = float(np.linalg.norm(out[3:]))
            if rot_norm > self.config.max_step_rot:
                out[3:] *= self.config.max_step_rot / rot_norm
        return out

    def _metric_scales(self, d: int) -> np.ndarray:
        """Characteristic lever-arm scaling balancing meters (translation) vs radians (rotation)."""
        s = np.ones(d, dtype=np.float64)
        if d > 3:
            s[3:] = 0.08  # ~8 cm characteristic fingertip/wrist lever arm (1 rad ~ 0.08 m tip arc)
        return s

    def compute_control_step(
        self,
        J: np.ndarray,
        error: np.ndarray,
        visibility: np.ndarray,
        active_dof: Optional[int] = None,
    ) -> np.ndarray:
        """Compute one Weighted LM-IBVS step:
            dx = -alpha * (J^T W J + lam * D_metric)^{-1} J^T W e.
        """
        d = active_dof or self.dof
        J_sub = J[:, :d]
        w = np.clip(np.asarray(visibility, dtype=np.float64), 0.0, 1.0)
        if np.sum(w) < 1e-6:
            return np.zeros(self.dof, dtype=np.float64)

        W = np.diag(w)
        e_norm = float(np.linalg.norm(error * np.sqrt(w)))
        lam = self.config.lam0 + self.config.lam_gamma * e_norm

        s = self._metric_scales(d)
        JtW = J_sub.T @ W
        A = JtW @ J_sub + lam * np.diag(s ** 2)
        b = JtW @ error
        dx_sub = -self.config.alpha * np.linalg.solve(A, b)

        dx = np.zeros(self.dof, dtype=np.float64)
        dx[:d] = dx_sub
        return self.clip_delta(dx)

    def broyden_update(
        self,
        J: np.ndarray,
        dx: np.ndarray,
        du: np.ndarray,
        visibility: np.ndarray,
    ) -> np.ndarray:
        """Safeguarded damped Broyden rank-1 update with metric scaling between meters and radians."""
        trans_ok = float(np.linalg.norm(dx[:3])) > self.config.delta_min_trans
        rot_ok = self.dof > 3 and float(np.linalg.norm(dx[3:])) > self.config.delta_min_rot
        if not (trans_ok or rot_ok):
            return J

        s = self._metric_scales(len(dx))
        dx_scaled = dx * s
        denom = float(np.dot(dx_scaled, dx_scaled)) + self.config.broyden_eps
        innovation = du - J @ dx
        vis_mask = (visibility > 0.2).astype(np.float64)
        innovation = innovation * vis_mask
        return J + self.config.broyden_beta * np.outer(innovation, dx_scaled * s) / denom

    def normalized_residual(
        self,
        J: np.ndarray,
        dx: np.ndarray,
        du: np.ndarray,
        visibility: np.ndarray,
    ) -> float:
        """Compute visibility-masked normalized prediction residual rho_k for camera-kick detection."""
        vis_mask = (visibility > 0.2).astype(np.float64)
        if np.sum(vis_mask) < 2:
            return 0.0
        pred = (J @ dx) * vis_mask
        obs = du * vis_mask
        pred_norm = float(np.linalg.norm(pred))
        if pred_norm < 2.5:
            # Too small expected pixel motion to judge model mismatch reliably
            return 0.0
        return float(np.linalg.norm(obs - pred) / (pred_norm + self.config.reprobe_eta))

    def weighted_rms_error(self, error: np.ndarray, visibility: np.ndarray) -> float:
        """Weighted RMS pixel error across visible coordinates."""
        w = np.clip(visibility, 0.0, 1.0)
        denom = float(np.sum(w))
        if denom < 1e-6:
            return float("inf")
        # Pairwise (u,v) Euclidean error weighted by visibility
        return float(np.sqrt(2.0 * np.sum(w * (error ** 2)) / denom))

    def servo_to_target(
        self,
        env,
        tracker,
        J: np.ndarray,
        u_target: np.ndarray,
        tcp_only: bool = False,
        stop_on_contact: bool = True,
        holding_object: bool = False,
    ) -> tuple[np.ndarray, TrackingState, ServoOutcome]:
        """Run closed-loop visual servoing to pixel target `u_target`.

        Args:
            env: RobotEnv implementing `read_cameras()` and `move_delta(dx)`.
            tracker: Point tracker returning `TrackingState`.
            J: Current Jacobian (m x dof). Updated in-place / returned refreshed.
            u_target: Target pixel vector. Either shape (m,) for full DoF or (4,) if `tcp_only=True`.
            tcp_only: If True, servos the 4D TCP center using only translation (x, y, z) while
                      holding orientation fixed (used for `click` and `drag` on a 4-DoF/6-DoF robot).
            stop_on_contact: If True (default), halt on physical contact feedback; if False,
                             continue exerting contact force during sustained pushes/pulls (`drag`).
            holding_object: If True during `tcp_only` translation, avoids yaw-twisting 4-DoF reprobes
                            (uses translation-only micro-reprobe at most once) to keep carry smooth and grip secure.
        """
        J_curr = J.copy()
        state = tracker.update(env.read_cameras())
        reprobe_streak = 0
        reprobe_count = 0
        steps_since_reprobe = 0
        contact_stall_streak = 0
        cum_rot_rad = 0.0
        traj_errors: list[float] = []
        # For locked-orientation 6-DoF translation (tcp_only=True) WITHOUT rigid consensus TCP:
        # lock to raw W if both fingertips are occluded at step 0. When rigid_tcp_pixels is active (v9.8),
        # `state.tcp_pixels()` already smoothly anchors fingertips via `W - J_tcp @ r_W` with zero jump!
        locked_modes: Optional[tuple[Optional[str], Optional[str]]] = None
        if tcp_only and state.pixels.shape[0] == 12 and state.rigid_tcp_pixels is None:
            m0 = state.tcp_anchor_modes()
            if "W" in m0:
                locked_modes = ("W" if m0[0] == "W" else None, "W" if m0[1] == "W" else None)

        trace = ex.current.get() if tcp_only else None
        verify = tcp_only and ex.enabled("VERIFY_CONVERGENCE")
        phase = None
        if trace is not None:
            phase = dict(target=ex.vector(u_target), initial=ex.endpoint(
                state, u_target, locked_modes, self._tcp_rows(J_curr, state.visibility, locked_modes),
                self.weighted_rms_error), single_view=False)
            trace["phases"].append(phase)
        moves = iterations = 0
        reason = "max_steps"

        def finish(reason, error, message, *, converged=False, contact=False, legacy=None):
            nonlocal state
            if verify and converged:
                def observe():
                    return ex.endpoint(state, u_target, locked_modes,
                                       self._tcp_rows(J_curr, state.visibility, locked_modes),
                                       self.weighted_rms_error)

                evidence = observe()
                if evidence["rank"] < 3:
                    if phase is not None:
                        phase.update(before_verification=evidence, original_exit=reason)
                    # At most one stationary frame per command; never move to
                    # disambiguate an occlusion or implicitly open the fingers.
                    if trace is None or not trace["retracks"]:
                        if trace is not None:
                            trace["retracks"] += 1
                        state = tracker.update(env.read_cameras())
                        evidence = observe()
                        error = evidence["weighted_rms"]
                        error = error if error is not None else float("inf")
                        traj_errors.append(error)
                    if evidence["rank"] < 3 or error > self.config.pixel_tol:
                        converged, reason = False, "low_confidence"
                        legacy = legacy or message
                        message = f"Alignment unverified after {moves} steps; check tracking."
            if trace is not None:
                final = ex.endpoint(state, u_target, locked_modes,
                                    self._tcp_rows(J_curr, state.visibility, locked_modes),
                                    self.weighted_rms_error)
                phase.update(final=final, converged=bool(converged), moves=moves, iterations=iterations, exit_reason=reason,
                             reprobes=reprobe_count, single_view=phase["single_view"] or final["views"] < 2)
                trace["single_view"] |= phase["single_view"]
            return J_curr, state, ServoOutcome(
                converged=converged, contact_triggered=contact, steps_taken=moves,
                final_pixel_error=error, reprobe_count=reprobe_count,
                message=legacy if legacy is not None and self.legacy_feedback else message,
                trajectory_errors=traj_errors, exit_reason=reason, iterations=iterations,
                legacy_message=legacy, diagnostics=phase or {},
            )

        for step in range(self.config.max_servo_steps):
            iterations += 1
            if tcp_only:
                u_curr = state.tcp_pixels(locked_modes=locked_modes)
                vis = state.tcp_visibility(locked_modes=locked_modes)
                e = u_curr - u_target
                # Collapse J rows to TCP midpoint (visibility-matched, including rigid palm `W` fallback!)
                J_eff = self._tcp_rows(J_curr, state.visibility, locked_modes=locked_modes)
                active_dof = 3
            else:
                u_curr = state.pixels
                vis = state.visibility.copy()
                # For 4-DoF pinch on m=12 (L, R, W): prevent healthy W from diluting/zeroing err_rms when
                # L & R are visible, while letting W drive translation to u_target[W] if L & R are occluded!
                if self.dof == 4 and u_curr.shape[0] == 12:
                    for off in (0, 6):
                        if float(vis[off]) > 0.2 or float(vis[off + 2]) > 0.2:
                            vis[off + 4:off + 6] = 0.0
                e = self._pinch_error(u_curr, u_target, vis)
                J_eff = J_curr
                active_dof = self.dof

            err_rms = self.weighted_rms_error(e, vis)
            traj_errors.append(err_rms)
            if phase is not None and (vis[0] <= 0.2 or vis[2] <= 0.2):
                phase["single_view"] = True
            if err_rms <= self.config.pixel_tol:
                return finish("converged", err_rms,
                              f"Converged in {moves} steps (err={err_rms:.2f}px).", converged=True)
            if (
                self.config.plateau_window > 0
                and steps_since_reprobe >= self.config.plateau_window
                and len(traj_errors) > self.config.plateau_window
                and reprobe_streak == 0
                and np.isfinite(err_rms)
                and err_rms < 12.0
            ):
                win = traj_errors[-self.config.plateau_window - 1:]
                if (win[0] - win[-1]) < self.config.plateau_min_improve_px and (max(win) - min(win)) < 0.8:
                    return finish("plateau", err_rms,
                                  f"Converged at plateau in {moves} steps (err={err_rms:.2f}px).",
                                  converged=True)

            dx = self.compute_control_step(J_eff, e, vis, active_dof=active_dof)
            if float(np.linalg.norm(dx)) < 1e-6:
                reason = "tracking_lost" if np.sum(np.clip(vis, 0, 1)) < 1e-6 else "zero_command"
                break

            u_full_before = state.pixels.copy()
            vis_before = state.visibility.copy()
            u_tcp_before = state.tcp_pixels(locked_modes=locked_modes) if tcp_only else None
            vis_tcp_before = state.tcp_visibility(locked_modes=locked_modes) if tcp_only else None

            if phase is not None and trace["detailed"]:
                phase.setdefault("commands", []).append(dict(
                    dx=ex.vector(dx), tcp=ex.vector(u_curr), visibility=ex.vector(vis),
                    J=[ex.vector(row) for row in J_eff], keypoints=ex.vector(state.pixels)))
            fb = env.move_delta(dx)
            moves += 1
            dx_actual = fb.applied_delta if fb.applied_delta is not None else dx
            if hasattr(tracker, "set_action_hint"):
                tracker.set_action_hint(J=J_curr, delta_x=dx_actual)
            state = tracker.update(env.read_cameras())
            du_full = state.pixels - u_full_before
            vis_joint = np.minimum(vis_before, state.visibility)

            if fb.contact_triggered:
                if stop_on_contact:
                    err_after = self.weighted_rms_error(
                        (state.tcp_pixels(locked_modes=locked_modes) - u_target)
                        if tcp_only
                        else self._pinch_error(state.pixels, u_target, state.visibility),
                        state.tcp_visibility(locked_modes=locked_modes) if tcp_only else state.visibility,
                    )
                    traj_errors.append(err_after)
                    return finish(
                        "contact_triggered", err_after,
                        f"Stopped on physical contact at step {moves} (err={err_after:.1f}px"
                        + (f", F={fb.contact_force_norm:.1f}N" if fb.contact_force_norm > 0.0 else "")
                        + "). Check image to verify alignment.", contact=True,
                    )
                # Contact-tolerant sweep (drag): allow sustained force, stop only if hard-stalled at mechanical limit
                if float(np.linalg.norm(du_full * (vis_joint > 0.2))) < 0.8:
                    contact_stall_streak += 1
                    if contact_stall_streak >= 6:
                        err_after = self.weighted_rms_error(
                            (state.tcp_pixels(locked_modes=locked_modes) - u_target)
                            if tcp_only
                            else self._pinch_error(state.pixels, u_target, state.visibility),
                            state.tcp_visibility(locked_modes=locked_modes) if tcp_only else state.visibility,
                        )
                        traj_errors.append(err_after)
                        return finish(
                            "drag_stall", err_after,
                            f"Drag sweep reached physical stop at step {moves} (err={err_after:.1f}px).",
                            contact=True,
                        )
                else:
                    contact_stall_streak = 0
            else:
                contact_stall_streak = 0

            # Residual-based OR SO(3) large-rotation automatic refresh (template + local Jacobian)
            if (not tcp_only) and self.dof > 3 and len(dx_actual) > 3:
                cum_rot_rad += float(np.linalg.norm(dx_actual[3:]))
            if (
                tcp_only
                and state.rigid_tcp_pixels is not None
                and u_tcp_before is not None
                and vis_tcp_before is not None
            ):
                # During pure translation (`click` carry) with rigid consensus TCP, evaluate residual ONLY on
                # healthy 4D consensus TCP motion so occluded/noisy fingertip jitter never triggers spurious reprobes!
                du_tcp = state.tcp_pixels(locked_modes=locked_modes) - u_tcp_before
                vis_tcp_j = np.minimum(vis_tcp_before, state.tcp_visibility(locked_modes=locked_modes))
                rho = self.normalized_residual(J_eff[:, :3], dx_actual[:3], du_tcp, vis_tcp_j)
            else:
                rho = self.normalized_residual(J_curr, dx_actual, du_full, vis_joint)
            if rho > self.config.reprobe_residual_thresh:
                reprobe_streak += 1
            else:
                reprobe_streak = 0

            need_rot_refresh = (
                (not tcp_only)
                and self.dof > 3
                and self.config.refresh_rot_rad > 0.0
                and cum_rot_rad >= self.config.refresh_rot_rad
            )
            # Do NOT run a re-probe during contact-tolerant drag or locked-orientation 6-DoF drag (`tcp_only=True`),
            # since wiggling/twisting while clamped to a rigid handle would break grip.
            allow_reprobe = stop_on_contact and not (tcp_only and self.dof == 6)
            eff_max_reprobes = (
                min(1, self.config.max_reprobes_per_cmd)
                if (tcp_only and holding_object and state.rigid_tcp_pixels is not None)
                else self.config.max_reprobes_per_cmd
            )
            if (
                allow_reprobe
                and (reprobe_streak >= self.config.reprobe_streak_thresh or need_rot_refresh)
                and reprobe_count < eff_max_reprobes
            ):
                if need_rot_refresh and hasattr(tracker, "refresh_reference"):
                    tracker.refresh_reference(env.read_cameras())
                if phase is not None:
                    phase.update(moves=moves, iterations=iterations, reprobes=reprobe_count)
                    if ex.enabled("VALIDATE_JACOBIAN"):
                        phase["locks"] = locked_modes
                if tcp_only and holding_object and hasattr(self.prober, "probe_translation"):
                    # Safe 3-axis translation-only micro-reprobe while carrying (never twists yaw +/-12 deg!)
                    J_curr, state = self.prober.probe_translation(env, tracker, J_curr)
                else:
                    J_curr, state = self.prober.probe(env, tracker, J_prev=J_curr)
                if hasattr(tracker, "sync_kinematics"):
                    tracker.sync_kinematics(J_curr)
                reprobe_streak = 0
                steps_since_reprobe = 0
                cum_rot_rad = 0.0
                reprobe_count += 1
            else:
                J_curr = self.broyden_update(J_curr, dx_actual, du_full, vis_joint)
                steps_since_reprobe += 1

        final_err = self.weighted_rms_error(
            (state.tcp_pixels(locked_modes=locked_modes) - u_target)
            if tcp_only
            else self._pinch_error(state.pixels, u_target, state.visibility),
            state.tcp_visibility(locked_modes=locked_modes) if tcp_only else state.visibility,
        )
        traj_errors.append(final_err)
        suffix = f" (err={final_err:.2f}px, reprobes={reprobe_count})."
        original = f"Finished {self.config.max_servo_steps} steps" + suffix
        return finish(
            reason, final_err, original if reason == "max_steps" else
            f"Stopped ({reason}) after {moves} steps" + suffix,
            converged=final_err <= self.config.pixel_tol,
            legacy=original if reason != "max_steps" else None,
        )

    def _pinch_error(
        self,
        u_curr: np.ndarray,
        u_target: np.ndarray,
        visibility: np.ndarray,
    ) -> np.ndarray:
        """Span-scale-invariant 4-DoF pinch error decomposition (zero magic constants).

        For 4-DoF dual-fingertip targets (m=8), decomposes residual into TCP midpoint error `c_err`
        (drives x, y, z) and pure perpendicular orientation error `s_err` (drives yaw only),
        orthogonally projecting out the parallel radial span-length component along `(R - L)` so
        perspective/Jacobian span-scale mismatch can NEVER leak into `+z` lift-off or stall convergence.
        """
        if self.dof != 4 or u_curr.shape[0] not in (8, 12) or u_target.shape[0] != u_curr.shape[0]:
            return u_curr - u_target

        m = u_curr.shape[0]
        e = np.zeros(m, dtype=np.float64)
        offs = (0, 4) if m == 8 else (0, 6)
        for off in offs:
            if float(visibility[off]) > 0.2 and float(visibility[off + 2]) > 0.2:
                c_curr = 0.5 * (u_curr[off:off + 2] + u_curr[off + 2:off + 4])
                c_tgt = 0.5 * (u_target[off:off + 2] + u_target[off + 2:off + 4])
                c_err = c_curr - c_tgt

                s_curr = 0.5 * (u_curr[off + 2:off + 4] - u_curr[off:off + 2])
                s_tgt = 0.5 * (u_target[off + 2:off + 4] - u_target[off:off + 2])
                n_c = float(np.linalg.norm(s_curr))
                n_t = float(np.linalg.norm(s_tgt))
                if n_c > 1.0 and n_t > 1.0:
                    s_hat = s_curr / n_c
                    s_tgt_matched = s_tgt * (n_c / n_t)
                    s_err_raw = s_curr - s_tgt_matched
                    s_err = s_err_raw - float(np.dot(s_err_raw, s_hat)) * s_hat
                else:
                    s_err = np.zeros(2, dtype=np.float64)

                e[off:off + 2] = c_err - s_err
                e[off + 2:off + 4] = c_err + s_err
            else:
                e[off:off + 4] = u_curr[off:off + 4] - u_target[off:off + 4]
            if m == 12:
                e[off + 4:off + 6] = u_curr[off + 4:off + 6] - u_target[off + 4:off + 6]
        return e

    @staticmethod
    def _tcp_rows(
        J: np.ndarray,
        visibility: Optional[np.ndarray] = None,
        locked_modes: Optional[tuple[Optional[str], Optional[str]]] = None,
    ) -> np.ndarray:
        m = J.shape[0]
        if m == 4:
            return J
        if m in (8, 12):
            has_w = (m == 12)
            v2_off = 4 if m == 8 else 6
            rows = []
            for v_idx, off in enumerate((0, v2_off)):
                forced = locked_modes[v_idx] if (locked_modes is not None and locked_modes[v_idx] is not None) else None
                if forced == "W" and has_w:
                    rows.append(J[off + 4:off + 6, :])
                elif forced == "R":
                    rows.append(J[off + 2:off + 4, :])
                elif forced == "L":
                    rows.append(J[off:off + 2, :])
                elif visibility is not None:
                    wL, wR = float(visibility[off]), float(visibility[off + 2])
                    if wL <= 0.05 and wR >= 0.20:
                        rows.append(J[off + 2:off + 4, :])
                    elif wR <= 0.05 and wL >= 0.20:
                        rows.append(J[off:off + 2, :])
                    elif has_w and wL <= 0.05 and wR <= 0.05 and float(visibility[off + 4]) >= 0.20:
                        rows.append(J[off + 4:off + 6, :])
                    else:
                        rows.append(0.5 * (J[off:off + 2, :] + J[off + 2:off + 4, :]))
                else:
                    rows.append(0.5 * (J[off:off + 2, :] + J[off + 2:off + 4, :]))
            return np.vstack(rows)
        raise ValueError(f"Unsupported J rows m={m}.")
