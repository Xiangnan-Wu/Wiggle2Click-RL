"""Physically faithful 3D pinhole perspective dual-camera tabletop simulator.

Used for fast local development, unit testing, Theorem 1 U-curve verification,
SVD epipolar hallucination tests, Mid-Episode Camera Kick auto-recovery, and
Taped-Spoon unknown tool-tip demos (zero external sim dependencies!).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np

from wiggle2click.envs.base import RobotEnv
from wiggle2click.types import CameraBatch, GripperState, StepFeedback


@dataclass
class PinholeCamera:
    """Internal pinhole camera model (STRICTLY hidden from Wiggle-to-Click!)."""

    position: np.ndarray       # (3,) camera position in world meters
    look_at: np.ndarray        # (3,) look-at target in world meters
    width: int = 320
    height: int = 240
    fov_deg: float = 52.0
    up: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def extrinsics(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (R_wc, t_wc) mapping world point X to camera coords X_c = R_wc @ X + t_wc."""
        z_cam = self.look_at - self.position
        z_cam = z_cam / (np.linalg.norm(z_cam) + 1e-12)
        x_cam = np.cross(z_cam, self.up)
        if np.linalg.norm(x_cam) < 1e-6:
            x_cam = np.cross(z_cam, np.array([0.0, 1.0, 0.0]))
        x_cam = x_cam / (np.linalg.norm(x_cam) + 1e-12)
        y_cam = np.cross(z_cam, x_cam)  # image +v points downward
        R_wc = np.vstack([x_cam, y_cam, z_cam])
        t_wc = -R_wc @ self.position
        return R_wc, t_wc

    def intrinsics(self) -> tuple[float, float, float, float]:
        fy = 0.5 * self.height / np.tan(0.5 * np.deg2rad(self.fov_deg))
        fx = fy
        cx = 0.5 * (self.width - 1)
        cy = 0.5 * (self.height - 1)
        return fx, fy, cx, cy

    def project(self, point_3d: np.ndarray) -> np.ndarray:
        """Project 3D world point to 2D pixel (u, v)."""
        R, t = self.extrinsics()
        xc = R @ np.asarray(point_3d, dtype=np.float64) + t
        fx, fy, cx, cy = self.intrinsics()
        z = max(float(xc[2]), 1e-4)
        u = fx * float(xc[0]) / z + cx
        v = fy * float(xc[1]) / z + cy
        return np.array([u, v], dtype=np.float64)

    def rotate_about_target(self, yaw_deg: float, pitch_deg: float = 0.0) -> None:
        """Rotate camera around its look-at target (simulates bumping/kicking the tripod!)."""
        rel = self.position - self.look_at
        cy, sy = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
        rel = Rz @ rel
        if abs(pitch_deg) > 1e-6:
            r_xy = np.hypot(rel[0], rel[1])
            ang = np.arctan2(rel[2], max(r_xy, 1e-6)) + np.deg2rad(pitch_deg)
            ang = np.clip(ang, np.deg2rad(10.0), np.deg2rad(80.0))
            dist = np.linalg.norm(rel)
            az = np.arctan2(rel[1], rel[0])
            rel = np.array([dist * np.cos(ang) * np.cos(az), dist * np.cos(ang) * np.sin(az), dist * np.sin(ang)])
        self.position = self.look_at + rel


@dataclass
class TabletopConfig:
    """Configuration for the 3D pinhole perspective tabletop environment."""

    width: int = 320
    height: int = 240
    finger_open_half_width: float = 0.042     # 8.4 cm open width (matches Franka Panda!)
    finger_closed_half_width: float = 0.010   # 2.0 cm closed width
    table_z: float = 0.0
    workspace_min: tuple[float, float, float] = (-0.35, -0.35, 0.005)
    workspace_max: tuple[float, float, float] = (0.35, 0.35, 0.45)
    # Optional unknown rigid tool taped onto the gripper (in EE local frame, meters!)
    tool_offset_local: Optional[tuple[float, float, float]] = None
    # Optional automatic mid-episode camera kick (step_idx, view_idx, yaw_deg, pitch_deg)
    scheduled_camera_kick: Optional[tuple[int, int, float, float]] = None
    # Optional pixel-level sensor noise on rendered RGB
    rgb_noise_std: float = 0.0
    seed: int = 0


class SyntheticTabletopEnv(RobotEnv):
    """3D perspective dual-camera tabletop simulator with pick-and-place, camera kick, and tool support."""

    def __init__(self, config: Optional[TabletopConfig] = None):
        self.config = config or TabletopConfig()
        self.rng = np.random.default_rng(self.config.seed)

        # Two uncalibrated viewpoints with ~75 deg azimuth separation (typical dual-tripod setup)
        self.cam1 = PinholeCamera(
            position=np.array([0.62, -0.45, 0.56]),
            look_at=np.array([0.0, 0.0, 0.06]),
            width=self.config.width,
            height=self.config.height,
            fov_deg=50.0,
        )
        self.cam2 = PinholeCamera(
            position=np.array([0.55, 0.52, 0.50]),
            look_at=np.array([0.0, 0.0, 0.06]),
            width=self.config.width,
            height=self.config.height,
            fov_deg=54.0,
        )

        self.ee_pos = np.array([-0.12, -0.10, 0.24], dtype=np.float64)
        self.ee_yaw = 0.0
        self.gripper_open = True
        self.step_count = 0
        self.kicked = False
        self.occluded_views: set[int] = set()

        # Scene objects (red block + blue target coaster)
        self.obj_pos = np.array([0.10, 0.08, 0.025], dtype=np.float64)
        self.obj_yaw = np.deg2rad(35.0)
        self.goal_pos = np.array([-0.14, 0.14, 0.025], dtype=np.float64)
        self.grasped = False

    def reset(
        self,
        ee_pos: Optional[np.ndarray] = None,
        ee_yaw: float = 0.0,
        obj_pos: Optional[np.ndarray] = None,
        obj_yaw: float = np.deg2rad(35.0),
        goal_pos: Optional[np.ndarray] = None,
        randomize_cameras: bool = False,
    ) -> None:
        self.ee_pos = np.array([-0.12, -0.10, 0.24] if ee_pos is None else ee_pos, dtype=np.float64)
        self.ee_yaw = float(ee_yaw)
        self.gripper_open = True
        self.step_count = 0
        self.kicked = False
        self.occluded_views.clear()
        self.obj_pos = np.array([0.10, 0.08, 0.025] if obj_pos is None else obj_pos, dtype=np.float64)
        self.obj_yaw = float(obj_yaw)
        self.goal_pos = np.array([-0.14, 0.14, 0.025] if goal_pos is None else goal_pos, dtype=np.float64)
        self.grasped = False

        if randomize_cameras:
            az1 = self.rng.uniform(-70, -15)
            az2 = az1 + self.rng.uniform(55, 115)
            for cam, az in ((self.cam1, az1), (self.cam2, az2)):
                r = self.rng.uniform(0.65, 0.90)
                el = self.rng.uniform(28, 52)
                cam.position = cam.look_at + np.array([
                    r * np.cos(np.deg2rad(el)) * np.cos(np.deg2rad(az)),
                    r * np.cos(np.deg2rad(el)) * np.sin(np.deg2rad(az)),
                    r * np.sin(np.deg2rad(el)),
                ])
                cam.fov_deg = float(self.rng.uniform(44.0, 60.0))

    # --- Kinematics helpers ---
    def _rot_z(self, yaw: float) -> np.ndarray:
        c, s = np.cos(yaw), np.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def fingertip_positions_3d(self) -> tuple[np.ndarray, np.ndarray]:
        hw = self.config.finger_open_half_width if self.gripper_open else self.config.finger_closed_half_width
        R = self._rot_z(self.ee_yaw)
        p_left = self.ee_pos + R @ np.array([0.0, -hw, 0.0])
        p_right = self.ee_pos + R @ np.array([0.0, hw, 0.0])
        return p_left, p_right

    def tool_tip_position_3d(self) -> np.ndarray:
        if self.config.tool_offset_local is None:
            return self.ee_pos.copy()
        R = self._rot_z(self.ee_yaw)
        return self.ee_pos + R @ np.asarray(self.config.tool_offset_local, dtype=np.float64)

    def object_grasp_points_3d(self, half_width: float = 0.036) -> tuple[np.ndarray, np.ndarray]:
        R = self._rot_z(self.obj_yaw)
        return (
            self.obj_pos + R @ np.array([0.0, -half_width, 0.0]),
            self.obj_pos + R @ np.array([0.0, half_width, 0.0]),
        )

    def project_point_both_views(self, point_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.cam1.project(point_3d), self.cam2.project(point_3d)

    def get_true_tracked_pixels(self, mode: str = "fingertips") -> tuple[np.ndarray, np.ndarray]:
        """Return exact 2D projections (for controlled tracker noise & Theorem 1/2/3 tests)."""
        w1 = 0.0 if 1 in self.occluded_views else 1.0
        w2 = 0.0 if 2 in self.occluded_views else 1.0

        if mode == "tool_tip":
            tip = self.tool_tip_position_3d()
            p1, p2 = self.project_point_both_views(tip)
            return np.concatenate([p1, p2]), np.array([w1, w1, w2, w2], dtype=np.float64)
        if mode == "tcp":
            p1, p2 = self.project_point_both_views(self.ee_pos)
            return np.concatenate([p1, p2]), np.array([w1, w1, w2, w2], dtype=np.float64)
        # Default: 4-DoF fingertips
        pL, pR = self.fingertip_positions_3d()
        l1, l2 = self.project_point_both_views(pL)
        r1, r2 = self.project_point_both_views(pR)
        pixels = np.concatenate([l1, r1, l2, r2])
        vis = np.array([w1, w1, w1, w1, w2, w2, w2, w2], dtype=np.float64)
        return pixels, vis

    def true_jacobian_at_current_pose(self, dof: int = 4, mode: str = "fingertips") -> np.ndarray:
        """Ultra-high-precision numerical ground-truth Jacobian J(x_0) for verifying Theorem 1."""
        eps = 1e-6
        u0, _ = self.get_true_tracked_pixels(mode=mode)
        J_true = np.zeros((u0.shape[0], dof), dtype=np.float64)
        pos_save, yaw_save = self.ee_pos.copy(), float(self.ee_yaw)
        for j in range(dof):
            if j < 3:
                self.ee_pos = pos_save.copy()
                self.ee_pos[j] += eps
                u_p, _ = self.get_true_tracked_pixels(mode=mode)
                self.ee_pos[j] = pos_save[j] - eps
                u_m, _ = self.get_true_tracked_pixels(mode=mode)
            else:
                self.ee_pos = pos_save.copy()
                self.ee_yaw = yaw_save + eps
                u_p, _ = self.get_true_tracked_pixels(mode=mode)
                self.ee_yaw = yaw_save - eps
                u_m, _ = self.get_true_tracked_pixels(mode=mode)
            J_true[:, j] = (u_p - u_m) / (2.0 * eps)
        self.ee_pos, self.ee_yaw = pos_save, yaw_save
        return J_true

    def kick_camera(self, view_idx: int, yaw_deg: float, pitch_deg: float = 0.0) -> None:
        """Perturb a camera mid-episode (simulating kicking the tripod)."""
        cam = self.cam1 if view_idx == 1 else self.cam2
        cam.rotate_about_target(yaw_deg=yaw_deg, pitch_deg=pitch_deg)

    # --- RobotEnv API ---
    def move_delta(self, delta: np.ndarray) -> StepFeedback:
        d = np.asarray(delta, dtype=np.float64)
        prev_pos = self.ee_pos.copy()
        prev_yaw = float(self.ee_yaw)

        target_pos = self.ee_pos + d[:3]
        contact = False
        force = 0.0
        if target_pos[2] < self.config.workspace_min[2]:
            target_pos[2] = self.config.workspace_min[2]
            contact = True
            force = 12.0

        lo = np.asarray(self.config.workspace_min, dtype=np.float64)
        hi = np.asarray(self.config.workspace_max, dtype=np.float64)
        self.ee_pos = np.clip(target_pos, lo, hi)
        if len(d) >= 4:
            self.ee_yaw = float(self.ee_yaw + d[3])

        if self.grasped:
            self.obj_pos = self.ee_pos.copy()
            self.obj_yaw = self.ee_yaw

        self.step_count += 1
        if (
            self.config.scheduled_camera_kick is not None
            and not self.kicked
            and self.step_count >= self.config.scheduled_camera_kick[0]
        ):
            _, view_idx, yaw_deg, pitch_deg = self.config.scheduled_camera_kick
            self.kick_camera(view_idx, yaw_deg=yaw_deg, pitch_deg=pitch_deg)
            self.kicked = True

        applied = np.zeros_like(d)
        applied[:3] = self.ee_pos - prev_pos
        if len(d) >= 4:
            applied[3] = self.ee_yaw - prev_yaw

        return StepFeedback(
            contact_triggered=contact,
            contact_force_norm=force,
            applied_delta=applied,
        )

    def set_gripper(self, state: GripperState) -> StepFeedback:
        self.gripper_open = (state == "open")
        if not self.gripper_open:
            dist = float(np.linalg.norm(self.ee_pos - self.obj_pos))
            # 180-deg symmetric yaw error check
            yaw_diff = abs(((self.ee_yaw - self.obj_yaw + np.pi / 2) % np.pi) - np.pi / 2)
            if dist < 0.030 and yaw_diff < np.deg2rad(22.0):
                self.grasped = True
        else:
            if self.grasped:
                self.grasped = False
                self.obj_pos[2] = 0.025  # drops gently onto table
        return StepFeedback(contact_triggered=self.grasped)

    def is_success(self) -> bool:
        """Pick-and-place success: object released within 3.5 cm of goal coaster."""
        return (not self.grasped) and float(np.linalg.norm(self.obj_pos[:2] - self.goal_pos[:2])) < 0.035

    def _render_view(self, cam: PinholeCamera, view_idx: int) -> np.ndarray:
        img = np.full((cam.height, cam.width, 3), (236, 238, 242), dtype=np.uint8)

        # Draw tabletop quad & subtle grid
        corners = [
            np.array([-0.32, -0.32, 0.0]),
            np.array([0.32, -0.32, 0.0]),
            np.array([0.32, 0.32, 0.0]),
            np.array([-0.32, 0.32, 0.0]),
        ]
        poly = np.array([cam.project(c) for c in corners], dtype=np.int32)
        cv2.fillConvexPoly(img, poly, (214, 206, 194))
        cv2.polylines(img, [poly], True, (150, 142, 132), 1, cv2.LINE_AA)

        # Goal coaster (blue circle)
        g_px = tuple(np.round(cam.project(self.goal_pos)).astype(int))
        cv2.circle(img, g_px, 12, (60, 125, 220), -1, cv2.LINE_AA)
        cv2.circle(img, g_px, 12, (30, 70, 150), 1, cv2.LINE_AA)

        # Red block object (oriented bar showing yaw!)
        gL, gR = self.object_grasp_points_3d(half_width=0.024)
        o1 = tuple(np.round(cam.project(gL)).astype(int))
        o2 = tuple(np.round(cam.project(gR)).astype(int))
        cv2.line(img, o1, o2, (205, 55, 55), 10, cv2.LINE_AA)
        cv2.circle(img, tuple(np.round(cam.project(self.obj_pos)).astype(int)), 5, (140, 20, 20), -1, cv2.LINE_AA)

        # Draw robot arm wrist & crossbar
        wrist = self.ee_pos + np.array([0.0, 0.0, 0.075])
        arm_upper = self.ee_pos + np.array([0.0, 0.0, 0.19])
        pL, pR = self.fingertip_positions_3d()
        pL_top = pL + np.array([0.0, 0.0, 0.055])
        pR_top = pR + np.array([0.0, 0.0, 0.055])

        def _pt(p3: np.ndarray) -> tuple[int, int]:
            return tuple(np.round(cam.project(p3)).astype(int))

        cv2.line(img, _pt(arm_upper), _pt(wrist), (95, 105, 120), 8, cv2.LINE_AA)
        cv2.line(img, _pt(pL_top), _pt(pR_top), (60, 70, 85), 6, cv2.LINE_AA)

        # High-contrast textured fingertips (realistic metallic/rubber Franka pads)
        cv2.line(img, _pt(pL_top), _pt(pL), (45, 52, 62), 5, cv2.LINE_AA)
        cv2.line(img, _pt(pR_top), _pt(pR), (45, 52, 62), 5, cv2.LINE_AA)
        cv2.circle(img, _pt(pL), 5, (25, 165, 145), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(pL), 5, (15, 25, 35), 1, cv2.LINE_AA)
        cv2.circle(img, _pt(pR), 5, (235, 145, 30), -1, cv2.LINE_AA)
        cv2.circle(img, _pt(pR), 5, (15, 25, 35), 1, cv2.LINE_AA)

        # Optional taped-on unknown rigid spoon/tool!
        if self.config.tool_offset_local is not None:
            tip = self.tool_tip_position_3d()
            cv2.line(img, _pt(self.ee_pos), _pt(tip), (180, 120, 40), 4, cv2.LINE_AA)
            cv2.circle(img, _pt(tip), 6, (215, 155, 35), -1, cv2.LINE_AA)
            cv2.circle(img, _pt(tip), 6, (40, 25, 10), 1, cv2.LINE_AA)

        # Simulate occlusion blob over gripper if view is marked occluded
        if view_idx in self.occluded_views:
            c = _pt(self.ee_pos)
            cv2.rectangle(img, (c[0] - 40, c[1] - 40), (c[0] + 40, c[1] + 40), (40, 40, 45), -1)

        if self.config.rgb_noise_std > 0.0:
            noise = self.rng.normal(0.0, self.config.rgb_noise_std, size=img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return img

    def read_cameras(self) -> CameraBatch:
        return CameraBatch(
            view1=self._render_view(self.cam1, view_idx=1),
            view2=self._render_view(self.cam2, view_idx=2),
            layout="dual_fixed",
        )
