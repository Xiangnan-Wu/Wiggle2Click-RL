"""End-to-end Wiggle-to-Click Agent orchestrating self-discovery, probing, epipolar checks, and servoing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from wiggle2click.discovery import (
    DiscoveryConfig,
    self_discover_fingertips,
    self_discover_tcp,
    self_discover_tool_tip,
)
from wiggle2click.geometry import (
    ActiveJacobianProber,
    ProbeConfig,
    compute_epipolar_line_view2,
    compute_hover_target,
    epipolar_consistency_check,
    extract_tcp_jacobian_4x3,
    norm1000_to_pixels,
    resolve_pinch_symmetry,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import BaseMultiViewTracker, LucasKanadeTracker, RigidHandFlowTracker
from wiggle2click.types import CameraBatch, GUICommand, ServoOutcome, TrackingState
from wiggle2click.vlm import BaseGUIAgent, render_cursor_overlay


@dataclass
class WiggleToClickConfig:
    """Top-level agent configuration."""

    dof: int = 4                           # 3 (TCP / tool tip), 4 (x, y, z, yaw), or 6 (full 6-DoF)
    mode: str = "fingertips"               # "fingertips" (bare gripper) or "tool_tip" (taped unknown tool)
    max_vlm_turns: int = 12
    tau_epi: float = 0.28                  # zero-calib SVD epipolar hallucination threshold
    hover_meters: float = 0.08             # camera-agnostic vertical pre-grasp offset via J[:, 2]
    enable_epipolar_check: bool = True
    enable_self_discovery: bool = True
    draw_coord_grid: bool = False
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    servo: BroydenServoConfig = field(default_factory=BroydenServoConfig)
    discovery: DiscoveryConfig = field(default_factory=DiscoveryConfig)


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
        self.prober = ActiveJacobianProber(dof=self.config.dof, config=self.config.probe)
        self.servo = WeightedBroydenServo(
            dof=self.config.dof,
            prober=self.prober,
            config=self.config.servo,
        )
        self.J: Optional[np.ndarray] = None
        self.state: Optional[TrackingState] = None

    def initialize(
        self,
        env,
        init_kpts: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> tuple[np.ndarray, TrackingState]:
        """Step 1: Self-Discover gripper/tool tips (0.2s) + Active Micro-Probe initial Jacobian (0.4s)."""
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
            else:
                kpts1, kpts2, init_batch = self_discover_fingertips(
                    env, config=self.config.discovery
                )
        else:
            init_batch = env.read_cameras()
            kpts1, kpts2 = np.zeros((1, 2)), np.zeros((1, 2))

        self.tracker.initialize(init_batch, kpts1, kpts2)
        # Wire substep frame streaming into LiberoEnvAdapter / WildCamWrapper if present
        target_adapter = getattr(env, "adapter", env)
        if hasattr(target_adapter, "on_substep_callback") and isinstance(self.tracker, RigidHandFlowTracker):
            target_adapter.on_substep_callback = self.tracker.update
        self.J, self.state = self.prober.probe(env, self.tracker)
        return self.J, self.state

    def execute_command(
        self,
        env,
        cmd: GUICommand,
        batch: CameraBatch,
    ) -> tuple[ServoOutcome, Optional[tuple[tuple[int, int], tuple[int, int]]], Optional[np.ndarray]]:
        """Execute a single 2D GUICommand with SVD epipolar verification and Broyden servoing."""
        assert self.J is not None and self.state is not None

        if cmd.action == "gripper":
            assert cmd.gripper_state is not None
            fb = env.set_gripper(cmd.gripper_state)
            self.state = self.tracker.update(env.read_cameras())
            return (
                ServoOutcome(
                    converged=True,
                    contact_triggered=fb.contact_triggered,
                    steps_taken=1,
                    final_pixel_error=0.0,
                    reprobe_count=0,
                    message=f"Gripper set to {cmd.gripper_state}.",
                ),
                None,
                None,
            )

        if cmd.action == "click":
            assert cmd.view1 is not None and cmd.view2 is not None
            u1 = norm1000_to_pixels(cmd.view1, batch.shape1)
            u2 = norm1000_to_pixels(cmd.view2, batch.shape2)
            u_target_tcp = np.concatenate([u1, u2])

            if self.config.enable_epipolar_check:
                epi = epipolar_consistency_check(
                    self.J, u_target_tcp - self.state.tcp_pixels(), tau_epi=self.config.tau_epi
                )
                if not epi.is_consistent:
                    line_v2 = compute_epipolar_line_view2(
                        self.state.tcp_pixels(), u1, epi.null_vector, batch.shape2
                    )
                    return (
                        ServoOutcome(
                            converged=False,
                            contact_triggered=False,
                            steps_taken=0,
                            final_pixel_error=float(np.linalg.norm(u_target_tcp - self.state.tcp_pixels())),
                            reprobe_count=0,
                            epipolar_rejected=True,
                            epipolar_residual=epi.residual,
                            message=(
                                f"Epipolar check rejected cross-view click (residual={epi.residual:.2f} > "
                                f"{self.config.tau_epi:.2f}). Re-click View 2 along the red epipolar line."
                            ),
                        ),
                        line_v2,
                        u1,
                    )

            total_steps = 0
            total_reprobes = 0
            if cmd.approach == "top" and self.config.hover_meters > 0.0:
                J_tcp = extract_tcp_jacobian_4x3(self.J)
                u_hover = compute_hover_target(u_target_tcp, J_tcp, hover_meters=self.config.hover_meters)
                self.J, self.state, hover_out = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_hover, tcp_only=True
                )
                total_steps += hover_out.steps_taken
                total_reprobes += hover_out.reprobe_count

            self.J, self.state, outcome = self.servo.servo_to_target(
                env, self.tracker, self.J, u_target_tcp, tcp_only=True
            )
            outcome.steps_taken += total_steps
            outcome.reprobe_count += total_reprobes
            return outcome, None, None

        if cmd.action == "pinch":
            assert cmd.pinch_view1 is not None and cmd.pinch_view2 is not None
            pts1 = [norm1000_to_pixels(pt, batch.shape1) for pt in cmd.pinch_view1]
            pts2 = [norm1000_to_pixels(pt, batch.shape2) for pt in cmd.pinch_view2]
            u_target_full = np.concatenate([*pts1, *pts2])
            u_target_full = resolve_pinch_symmetry(self.state.pixels, u_target_full)

            # Check epipolar consistency of pinch center BEFORE moving
            u_target_tcp = np.concatenate([
                0.5 * (pts1[0] + pts1[1]),
                0.5 * (pts2[0] + pts2[1]),
            ])
            if self.config.enable_epipolar_check:
                epi = epipolar_consistency_check(
                    self.J, u_target_tcp - self.state.tcp_pixels(), tau_epi=self.config.tau_epi
                )
                if not epi.is_consistent:
                    line_v2 = compute_epipolar_line_view2(
                        self.state.tcp_pixels(), u_target_tcp[0:2], epi.null_vector, batch.shape2
                    )
                    return (
                        ServoOutcome(
                            converged=False,
                            contact_triggered=False,
                            steps_taken=0,
                            final_pixel_error=float(np.linalg.norm(u_target_tcp - self.state.tcp_pixels())),
                            reprobe_count=0,
                            epipolar_rejected=True,
                            epipolar_residual=epi.residual,
                            message=f"Epipolar check rejected cross-view pinch (residual={epi.residual:.2f}).",
                        ),
                        line_v2,
                        u_target_tcp[0:2],
                    )

            total_steps = 0
            total_reprobes = 0
            if cmd.approach == "top" and self.config.hover_meters > 0.0:
                u_hover = compute_hover_target(u_target_full, self.J, hover_meters=self.config.hover_meters)
                self.J, self.state, hover_out = self.servo.servo_to_target(
                    env, self.tracker, self.J, u_hover, tcp_only=(self.state.pixels.shape[0] == 4)
                )
                total_steps += hover_out.steps_taken
                total_reprobes += hover_out.reprobe_count
                # Re-resolve symmetry after hover alignment
                u_target_full = resolve_pinch_symmetry(self.state.pixels, u_target_full)

            self.J, self.state, final_out = self.servo.servo_to_target(
                env, self.tracker, self.J, u_target_full, tcp_only=(self.state.pixels.shape[0] == 4)
            )
            final_out.steps_taken += total_steps
            final_out.reprobe_count += total_reprobes
            return final_out, None, None

        if cmd.action == "drag":
            assert (
                cmd.start_view1 is not None and cmd.start_view2 is not None
                and cmd.end_view1 is not None and cmd.end_view2 is not None
            )
            u_start = np.concatenate([
                norm1000_to_pixels(cmd.start_view1, batch.shape1),
                norm1000_to_pixels(cmd.start_view2, batch.shape2),
            ])
            u_end = np.concatenate([
                norm1000_to_pixels(cmd.end_view1, batch.shape1),
                norm1000_to_pixels(cmd.end_view2, batch.shape2),
            ])
            self.J, self.state, out1 = self.servo.servo_to_target(
                env, self.tracker, self.J, u_start, tcp_only=True
            )
            self.J, self.state, out2 = self.servo.servo_to_target(
                env, self.tracker, self.J, u_end, tcp_only=True
            )
            out2.steps_taken += out1.steps_taken
            out2.reprobe_count += out1.reprobe_count
            return out2, None, None

        return (
            ServoOutcome(converged=True, contact_triggered=False, steps_taken=0, final_pixel_error=0.0, reprobe_count=0),
            None,
            None,
        )

    def run_episode(
        self,
        env,
        instruction: str,
        init_kpts: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> EpisodeLog:
        """Execute a complete multi-turn task episode from raw uncalibrated cameras."""
        log = EpisodeLog(instruction=instruction)
        J0, _ = self.initialize(env, init_kpts=init_kpts)
        log.initial_jacobian = J0.copy()

        epipolar_line_v2 = None
        last_click_v1 = None

        for turn in range(self.config.max_vlm_turns):
            batch = env.read_cameras()
            assert self.state is not None
            self.state = self.tracker.update(batch)
            prompt_img = render_cursor_overlay(
                batch,
                self.state,
                epipolar_line_v2=epipolar_line_v2,
                last_click_v1=last_click_v1,
                draw_grid=self.config.draw_coord_grid,
            )

            cmd = self.vlm.predict(
                prompt_img, instruction, log.history, batch=batch, state=self.state
            )
            log.commands.append(cmd)
            log.turns = turn + 1

            if cmd.action == "done":
                log.history.append("Agent signaled DONE.")
                break

            outcome, epipolar_line_v2, last_click_v1 = self.execute_command(env, cmd, batch)
            log.outcomes.append(outcome)
            log.total_servo_steps += outcome.steps_taken
            log.total_reprobes += outcome.reprobe_count
            if outcome.epipolar_rejected:
                log.epipolar_rejections += 1
            log.history.append(f"Turn {turn + 1} [{cmd.action}]: {outcome.message}")

        log.final_jacobian = None if self.J is None else self.J.copy()
        return log
