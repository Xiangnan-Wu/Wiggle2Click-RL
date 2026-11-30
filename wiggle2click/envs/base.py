"""Minimal RobotEnv protocol shared across simulation and real Franka hardware."""

from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np

from wiggle2click.types import CameraBatch, GripperState, StepFeedback


class RobotEnv(ABC):
    """Minimal hardware/simulator abstraction — deliberately exposes ZERO camera calibration or URDF."""

    @abstractmethod
    def read_cameras(self) -> CameraBatch:
        """Capture synchronized RGB frames from two uncalibrated cameras."""

    @abstractmethod
    def move_delta(self, delta: np.ndarray) -> StepFeedback:
        """Apply Cartesian end-effector delta [dx, dy, dz, (dyaw), (drx, dry)] in robot base frame."""

    @abstractmethod
    def set_gripper(self, state: GripperState) -> StepFeedback:
        """Open or close the parallel-jaw gripper."""

    def is_success(self) -> bool:
        """Return whether the current benchmark task succeeded (for simulation evaluation)."""
        return False

    def close(self) -> None:
        """Release hardware/simulator resources."""
