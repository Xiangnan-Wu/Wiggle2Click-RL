"""Wiggle-to-Click: Collapsing Robot-Use into Computer-Use via Active Jacobian Probing."""

from wiggle2click.agent import WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.geometry import (
    ActiveJacobianProber,
    EpipolarCheckResult,
    compute_epipolar_line_view2,
    compute_hover_target,
    epipolar_consistency_check,
    resolve_pinch_symmetry,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.types import (
    CameraBatch,
    GUICommand,
    ServoOutcome,
    TrackingState,
)

__all__ = [
    "ActiveJacobianProber",
    "BroydenServoConfig",
    "CameraBatch",
    "EpipolarCheckResult",
    "GUICommand",
    "ServoOutcome",
    "TrackingState",
    "WeightedBroydenServo",
    "WiggleToClickAgent",
    "WiggleToClickConfig",
    "compute_epipolar_line_view2",
    "compute_hover_target",
    "epipolar_consistency_check",
    "resolve_pinch_symmetry",
]
