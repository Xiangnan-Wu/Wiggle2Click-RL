"""Core data structures for Wiggle-to-Click."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional
import numpy as np


ActionType = Literal["click", "rotate", "pinch", "drag", "gripper", "done"]
ApproachMode = Literal["top", "direct"]
GripperState = Literal["open", "close"]
CameraLayout = Literal["dual_fixed", "fixed_wrist"]


@dataclass
class CameraBatch:
    """Uncalibrated multi-view RGB observation (no intrinsics, extrinsics, or depth)."""

    view1: np.ndarray  # (H, W, 3) uint8 RGB
    view2: np.ndarray  # (H, W, 3) uint8 RGB
    layout: CameraLayout = "dual_fixed"
    wrist: Optional[np.ndarray] = None  # Optional 3rd eye-in-hand close-up RGB view for VLM verification only

    @property
    def shape1(self) -> tuple[int, int]:
        return int(self.view1.shape[0]), int(self.view1.shape[1])

    @property
    def shape2(self) -> tuple[int, int]:
        return int(self.view2.shape[0]), int(self.view2.shape[1])


@dataclass
class TrackingState:
    """2D tracked visual state stacked across both views.

    Conventions:
    - 3-DoF (1 keypoint per view, e.g., TCP or tool tip):
        pixels: shape (4,) -> [u1, v1, u2, v2]
        visibility: shape (4,) -> [w1, w1, w2, w2] in [0, 1]
    - 4-DoF (2 fingertips per view: left & right):
        pixels: shape (8,) -> [uL1, vL1, uR1, vR1, uL2, vL2, uR2, vR2]
        visibility: shape (8,) -> repeated per (u, v) pair
    - 6-DoF (3 non-collinear points per view: left, right, wrist):
        pixels: shape (12,)
        visibility: shape (12,)
    """

    pixels: np.ndarray      # (m,) float64 in image pixel coordinates
    visibility: np.ndarray  # (m,) float64 in [0, 1]
    # Optional rigid-hand consensus TCP [u1, v1, u2, v2] computed via lever-arm projection
    # `u_i - J_tcp @ r_i` across all healthy visible landmarks (keeps TCP anchored at the true
    # fingertips even when L/R are self-occluded behind the palm W!).
    rigid_tcp_pixels: Optional[np.ndarray] = None
    rigid_tcp_visibility: Optional[np.ndarray] = None

    def _view_anchor_mode(self, off: int, has_wrist: bool) -> str:
        wL, wR = float(self.visibility[off]), float(self.visibility[off + 2])
        if wL <= 0.05 and wR >= 0.20:
            return "R"
        if wR <= 0.05 and wL >= 0.20:
            return "L"
        if has_wrist and wL <= 0.05 and wR <= 0.05 and float(self.visibility[off + 4]) >= 0.20:
            return "W"
        return "mid"

    def tcp_anchor_modes(self) -> tuple[str, str]:
        """Return per-view active rigid-hand anchor ('mid', 'L', 'R', or 'W' palm fallback for 6-DoF)."""
        m = self.pixels.shape[0]
        if m == 4:
            return ("tcp", "tcp")
        if m in (8, 12):
            has_w = (m == 12)
            v2_off = 4 if m == 8 else 6
            return (self._view_anchor_mode(0, has_w), self._view_anchor_mode(v2_off, has_w))
        raise ValueError(f"Unsupported tracked state dim m={m}; expected 4, 8, or 12.")

    def tcp_pixels(self, locked_modes: Optional[tuple[Optional[str], Optional[str]]] = None) -> np.ndarray:
        """Return 4D [u1, v1, u2, v2] center point across the two views.

        Visibility-aware rigid-body fallback:
        - If one fingertip is occluded (vis <= 0.05) while its sibling is visible (>= 0.20),
          falls back to the visible fingertip;
        - In 6-DoF (m=12), if BOTH fingertips are occluded behind the palm during locked-orientation
          translation while the rigid palm `W` is clearly visible (>= 0.20), falls back to `W` so
          dual-view stereo depth remains active (all points on a translating rigid body share dx!).
        """
        m = self.pixels.shape[0]
        if m == 4:
            return self.pixels.copy()
        if m in (8, 12):
            has_w = (m == 12)
            v2_off = 4 if m == 8 else 6
            out = []
            for v_idx, off in enumerate((0, v2_off)):
                forced = locked_modes[v_idx] if (locked_modes is not None and locked_modes[v_idx] is not None) else None
                if forced is None and self.rigid_tcp_pixels is not None and self.rigid_tcp_visibility is not None:
                    if float(self.rigid_tcp_visibility[2 * v_idx]) > 0.05:
                        out.append(self.rigid_tcp_pixels[2 * v_idx:2 * v_idx + 2].copy())
                        continue
                mode = forced if forced is not None else self._view_anchor_mode(off, has_w)
                if mode == "R":
                    out.append(self.pixels[off + 2:off + 4].copy())
                elif mode == "L":
                    out.append(self.pixels[off:off + 2].copy())
                elif mode == "W" and has_w:
                    out.append(self.pixels[off + 4:off + 6].copy())
                else:
                    out.append(0.5 * (self.pixels[off:off + 2] + self.pixels[off + 2:off + 4]))
            return np.concatenate(out)
        raise ValueError(f"Unsupported tracked state dim m={m}; expected 4, 8, or 12.")

    def tcp_visibility(self, locked_modes: Optional[tuple[Optional[str], Optional[str]]] = None) -> np.ndarray:
        """Return 4D visibility matching tcp_pixels()."""
        m = self.visibility.shape[0]
        if m == 4:
            return self.visibility.copy()
        if m in (8, 12):
            has_w = (m == 12)
            v2_off = 4 if m == 8 else 6
            ws = []
            for v_idx, off in enumerate((0, v2_off)):
                forced = locked_modes[v_idx] if (locked_modes is not None and locked_modes[v_idx] is not None) else None
                if forced is None and self.rigid_tcp_pixels is not None and self.rigid_tcp_visibility is not None:
                    w_rig = float(self.rigid_tcp_visibility[2 * v_idx])
                    if w_rig > 0.05:
                        ws.extend([w_rig, w_rig])
                        continue
                mode = forced if forced is not None else self._view_anchor_mode(off, has_w)
                if mode == "R":
                    w = float(self.visibility[off + 2])
                elif mode == "L":
                    w = float(self.visibility[off])
                elif mode == "W" and has_w:
                    w = float(self.visibility[off + 4])
                else:
                    w = min(float(self.visibility[off]), float(self.visibility[off + 2]))
                ws.extend([w, w])
            return np.array(ws, dtype=np.float64)
        raise ValueError(f"Unsupported tracked visibility dim m={m}.")


@dataclass
class GUICommand:
    """2D Computer-Use GUI primitive emitted by any CUA / VLM.

    All coordinates are normalized in [0, 1000] x [0, 1000] (matching Qwen-VL,
    UI-TARS, and Claude Computer-Use native conventions) and converted to raw
    image pixels by `to_pixel_target(...)`.
    """

    action: ActionType
    # For `click`: [u, v] in [0, 1000]
    view1: Optional[list[float]] = None
    view2: Optional[list[float]] = None
    # For `pinch`: [[uL, vL], [uR, vR]] in [0, 1000] (or 3 pts for 6-DoF)
    pinch_view1: Optional[list[list[float]]] = None
    pinch_view2: Optional[list[list[float]]] = None
    # For `drag`: start and end [u, v] in [0, 1000], or relative 2D View-1 direction + distance
    start_view1: Optional[list[float]] = None
    start_view2: Optional[list[float]] = None
    end_view1: Optional[list[float]] = None
    end_view2: Optional[list[float]] = None
    direction_v1: Optional[list[float]] = None
    wrist_direction_v1: Optional[list[float]] = None
    wrist_direction_v2: Optional[list[float]] = None
    angle_deg: Optional[float] = None
    distance_cm: float = 22.0
    hold: bool = True
    # Optional semantic target descriptions (resolved via dual-view visual grounding)
    target: Optional[str] = None
    start_target: Optional[str] = None
    end_target: Optional[str] = None
    # Optional per-command grounder format override ('bbox_2d' for solid entities, 'point_2d' for free-space air points)
    grounder_mode: Optional[str] = None
    grounding_info: Optional[dict] = None
    approach: ApproachMode = "direct"
    z_offset_cm: float = 0.0
    gripper_state: Optional[GripperState] = None
    thought: str = ""
    raw_reasoning: str = ""
    raw_text: str = ""

    def wrist_tilt(self) -> Optional[tuple[int, list[float]]]:
        """Validate single-view tilt even for commands created without the JSON parser."""
        if self.end_view1 is not None or self.end_view2 is not None:
            raise ValueError("rotate takes a single wrist direction, not endpoint coordinates")
        if self.wrist_direction_v1 is None and self.wrist_direction_v2 is None:
            return None
        if ((self.wrist_direction_v1 is not None and self.wrist_direction_v2 is not None)
                or self.angle_deg is not None or self.direction_v1 is not None or self.target is not None):
            raise ValueError("Use one wrist direction or yaw per rotate command")
        if self.wrist_direction_v1 is not None:
            return 1, self.wrist_direction_v1
        assert self.wrist_direction_v2 is not None
        return 2, self.wrist_direction_v2


@dataclass
class StepFeedback:
    """Low-level execution feedback from a single physical delta command."""

    contact_triggered: bool = False
    contact_force_norm: float = 0.0
    applied_delta: Optional[np.ndarray] = None
    gripper_width_m: Optional[float] = None
    info: dict = field(default_factory=dict)


@dataclass
class ServoOutcome:
    """Outcome summary returned after executing one GUI primitive."""

    converged: bool
    contact_triggered: bool
    steps_taken: int
    final_pixel_error: float
    reprobe_count: int
    epipolar_rejected: bool = False
    epipolar_residual: float = 0.0
    message: str = ""
    trajectory_errors: list[float] = field(default_factory=list)
    exit_reason: str = "not_servo"
    iterations: int = 0
    legacy_message: Optional[str] = None
    diagnostics: dict = field(default_factory=dict)
