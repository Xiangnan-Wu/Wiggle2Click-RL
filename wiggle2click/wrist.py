"""Single-view TCP-to-wrist directions shared by the executor and demonstration compiler."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Unobservable wrist direction in the selected view")
    return vector / norm


@dataclass(frozen=True)
class WristPlane:
    up: np.ndarray          # image direction of world +Z
    right: np.ndarray       # horizontal in image coordinates
    horizontal: np.ndarray  # corresponding unit vector in world XY

    @classmethod
    def from_view(cls, J_tcp: np.ndarray, view: int) -> WristPlane:
        if view not in (1, 2) or J_tcp.shape != (4, 3):
            raise ValueError("Expected view 1 or 2 and a 4x3 TCP Jacobian")
        J = J_tcp[2 * (view - 1):2 * view]
        if not np.isfinite(J).all():
            raise ValueError("Invalid Jacobian for the selected view")
        up = _unit(J[:, 2])
        # Treat image-up as vertical for upright cameras even near the frame edges.
        if up[1] < -0.75:
            up = np.array([0., -1.])
        right = np.array([-up[1], up[0]])
        h = _unit(np.linalg.lstsq(J[:, :2], right, rcond=1e-3)[0])
        if right @ (J[:, :2] @ h) < 1e-8:
            raise ValueError("Unobservable horizontal axis in the selected view")
        return cls(up, right, h)

    def direction(self, wrist: np.ndarray) -> np.ndarray:
        """Encode the desired TCP-to-W inclination in this plane only."""
        return _unit(wrist[2] * self.up + (wrist[:2] @ self.horizontal) * self.right)

    def turn(self, wrist: np.ndarray, direction: list[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return the signed world rotation vector and the reachable wrist axis."""
        d = np.asarray(direction, dtype=float)
        if d.shape != (2,):
            raise ValueError("Expected a 2D wrist direction")
        d = _unit(d)
        w = _unit(wrist)
        h = self.horizontal
        normal = np.array([-h[1], h[0], 0.])
        # Only rotate around Z x h. The component along this normal must never
        # be zeroed when switching cameras, even when the 85-degree cap binds.
        lateral = w[:2] @ h
        radius = np.hypot(lateral, w[2])
        if radius < 1e-8:
            raise ValueError("Current wrist axis is normal to the selected plane")
        limit = np.arccos(min(1., np.cos(np.deg2rad(85.)) / radius))
        theta = np.clip(np.arctan2(d @ self.right, d @ self.up), -limit, limit)
        delta = theta - np.arctan2(lateral, w[2])
        target = (w @ normal) * normal
        target[:2] += radius * np.sin(theta) * h
        target[2] = radius * np.cos(theta)
        return normal * delta, target
