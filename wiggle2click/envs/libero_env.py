"""LIBERO / LIBERO-Pro (MuJoCo) Adapter + WildCam Zero-Calib / Camera-Kick Stress Wrapper.

Supports:
- Config A (`dual_fixed`): `agentview` + `sideview` (orthogonal ~90 deg views, ZERO calibration!)
- Config B (`fixed_wrist`): standard `agentview` + `robot0_eye_in_hand`
- Closed-loop Cartesian inner stepping using ONLY proprioception (`robot0_eef_pos`, `robot0_eef_quat`)
  so every `move_delta(dx)` holds level orientation without OSC_POSE pitch sag.
- `WildCamWrapper`:
    1. Zero-Calib Random Viewpoint: randomizes MuJoCo camera position, orientation & FOV every episode;
    2. Mid-Episode Camera Kick: perturbs a MuJoCo camera mid-episode by `kick_deg` (15-45 deg).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Callable, Optional
import numpy as np

from wiggle2click.envs.base import RobotEnv
from wiggle2click.types import CameraBatch, CameraLayout, GripperState, StepFeedback


def _zero_reward_fn(*args, **kwargs) -> float:
    return 0.0


_ZERO_REWARD_FN = _zero_reward_fn


def _quat_xyzw_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotation_error(target_rot: np.ndarray, current_rot: np.ndarray) -> np.ndarray:
    """Axis-angle rotation error vector in world frame mapping current_rot -> target_rot."""
    R_err = target_rot @ current_rot.T
    cos_theta = float(np.clip(0.5 * (np.trace(R_err) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(cos_theta))
    if theta < 1e-6:
        return np.zeros(3, dtype=np.float64)
    axis = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64) / (2.0 * np.sin(theta))
    return theta * axis


def _rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


class LiberoEnvAdapter(RobotEnv):
    """Wraps a LIBERO / robosuite OffScreenRenderEnv into the minimalist RobotEnv API.

    Exposes ZERO camera intrinsics/extrinsics, ZERO depth, and ZERO privileged object states.
    """

    def __init__(
        self,
        libero_env,
        layout: CameraLayout = "dual_fixed",
        cam1_name: str = "agentview",
        cam2_name: Optional[str] = None,
        render_size: int = 384,
        include_wrist: bool = False,
        wrist_cam_name: str = "robot0_eye_in_hand",
        wrist_render_size: int = 256,
        max_inner_steps: int = 24,
        pos_tol_m: float = 0.0018,
        on_substep_callback: Optional[Callable[[CameraBatch], None]] = None,
    ):
        self.env = libero_env
        self.layout = layout
        self.cam1_name = cam1_name
        self.cam2_name = cam2_name or (
            "robot0_eye_in_hand" if layout == "fixed_wrist" else "sideview"
        )
        self.render_size = int(render_size)
        self.include_wrist = bool(include_wrist)
        self.wrist_cam_name = wrist_cam_name
        self.wrist_render_size = int(wrist_render_size)
        self.max_inner_steps = int(max_inner_steps)
        self.pos_tol_m = float(pos_tol_m)
        self.on_substep_callback = on_substep_callback
        self._fast_mujoco_step = os.environ.get("WIGGLE_FAST_MUJOCO_STEP", "0").strip() in ("1", "true", "True")
        self._defer_wrist = bool(self._fast_mujoco_step and self.include_wrist)

        ctrl = self.env.env.robots[0].controller
        self.delta_bound_m = float(ctrl.output_max[0])
        self.delta_bound_rad = float(ctrl.output_max[3])

        self._gripper_cmd = -1.0  # LIBERO: -1 = open, +1 = close
        self._last_obs: Optional[dict] = None
        self._rot_ref: Optional[np.ndarray] = None
        self.step_count = 0
        self.sim_steps = 0

        if os.environ.get("WIGGLE_SKIP_UNUSED_CAM_OBS", "0").strip() in ("1", "true", "True"):
            self._disable_unused_camera_obs()
        if self._fast_mujoco_step:
            self._disable_unused_non_proprio_obs()

    def _disable_unused_camera_obs(self) -> None:
        inner_env = getattr(self.env, "env", None)
        obs_map = getattr(inner_env, "_observables", None)
        if isinstance(obs_map, dict):
            for obs_name, obs_obj in obs_map.items():
                if obs_name.endswith("_image") or getattr(obs_obj, "modality", None) == "image":
                    if hasattr(obs_obj, "set_enabled"):
                        obs_obj.set_enabled(False)
                    if hasattr(obs_obj, "set_active"):
                        obs_obj.set_active(False)

    def _disable_unused_non_proprio_obs(self) -> None:
        keep = {"robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"}
        inner_env = getattr(self.env, "env", None)
        obs_map = getattr(inner_env, "_observables", None)
        if isinstance(obs_map, dict):
            for obs_name, obs_obj in obs_map.items():
                if obs_name not in keep:
                    if hasattr(obs_obj, "set_enabled"):
                        obs_obj.set_enabled(False)
                    if hasattr(obs_obj, "set_active"):
                        obs_obj.set_active(False)

    @property
    def sim(self):
        return self.env.env.sim

    def reset(self, init_state: Optional[np.ndarray] = None) -> CameraBatch:
        # Prevent robosuite from raising on episode horizon during multi-turn rollouts
        self.env.env.ignore_done = True
        self._last_obs = self.env.reset()
        if init_state is not None:
            self._last_obs = self.env.set_init_state(np.asarray(init_state, dtype=np.float64))
        if os.getenv("WIGGLE_FIX_GRIPPER_RESET") == "1":
            # robosuite 1.4: this accumulator lives outside MjData. The constructor
            # uses dof, NOT the length of the last expanded actuator command.
            from robosuite.models.grippers.panda_gripper import PandaGripper
            for robot in self.env.env.robots:
                grip = getattr(robot, "gripper", None)
                if isinstance(grip, PandaGripper):
                    grip.current_action = np.zeros(grip.dof)
        self._gripper_cmd = -1.0
        self.step_count = 0
        self.sim_steps = 0
        self._rot_ref = self._ee_rotmat()
        # Let contacts settle under level orientation hold
        for _ in range(8):
            self._inner_step(self._ee_pos(), self._rot_ref, self._gripper_cmd)
        self._rot_ref = self._ee_rotmat()
        return self.read_cameras()

    def _render_cam(self, cam_name: str, size: Optional[int] = None) -> np.ndarray:
        # MuJoCo sim.render returns upside-down OpenGL buffer -> [::-1] makes it right-side-up!
        sz = int(size or self.render_size)
        img = self.sim.render(camera_name=cam_name, width=sz, height=sz)
        return img[::-1].copy()

    def render_wrist(self) -> np.ndarray:
        return self._render_cam(self.wrist_cam_name, size=self.wrist_render_size)

    def read_cameras(self) -> CameraBatch:
        wrist_img = (
            self._render_cam(self.wrist_cam_name, size=self.wrist_render_size)
            if (self.include_wrist and not self._defer_wrist)
            else None
        )
        return CameraBatch(
            view1=self._render_cam(self.cam1_name),
            view2=self._render_cam(self.cam2_name),
            layout=self.layout,
            wrist=wrist_img,
        )

    def _ee_pos(self) -> np.ndarray:
        assert self._last_obs is not None, "Call reset() before querying proprioception."
        return np.asarray(self._last_obs["robot0_eef_pos"], dtype=np.float64)

    def _ee_rotmat(self) -> np.ndarray:
        assert self._last_obs is not None, "Call reset() before querying proprioception."
        return _quat_xyzw_to_mat(np.asarray(self._last_obs["robot0_eef_quat"], dtype=np.float64))

    def _inner_step(self, target_pos: np.ndarray, target_rot: np.ndarray, grip: float) -> None:
        dp = target_pos - self._ee_pos()
        dn = float(np.linalg.norm(dp))
        if dn > 0.012:
            dp = dp * (0.012 / dn)
        dr = _rotation_error(target_rot, self._ee_rotmat())
        rn = float(np.linalg.norm(dr))
        if rn > 0.12:
            dr = dr * (0.12 / rn)
        act = np.concatenate([
            dp / self.delta_bound_m,
            dr / self.delta_bound_rad,
            [grip],
        ])
        act_clipped = np.clip(act, -1.0, 1.0)
        if self._fast_mujoco_step:
            inner = getattr(self.env, "env", None)
            orig_reward = getattr(inner, "reward", None) if inner is not None else None
            if orig_reward is not None:
                inner.reward = _ZERO_REWARD_FN
                try:
                    self._last_obs, _, _, _ = self.env.step(act_clipped)
                finally:
                    inner.reward = orig_reward
            else:
                self._last_obs, _, _, _ = self.env.step(act_clipped)
        else:
            self._last_obs, _, _, _ = self.env.step(act_clipped)
        self.sim_steps += 1

    def gripper_opening_m(self) -> Optional[float]:
        """Proprioceptive parallel-jaw finger gap in meters (standard Franka joint sensor)."""
        if self._last_obs is None or "robot0_gripper_qpos" not in self._last_obs:
            return None
        q = np.asarray(self._last_obs["robot0_gripper_qpos"], dtype=np.float64).ravel()
        if q.size >= 2:
            return float(abs(q[0] - q[1]))
        return None

    def pinned_wrist_stepper(self) -> Callable[[np.ndarray], StepFeedback]:
        """Use one position reference for every substep of a single wrist tilt."""
        origin = self._ee_pos().copy()
        self._rot_ref = self._ee_rotmat().copy()

        def step(delta: np.ndarray) -> StepFeedback:
            corrected = delta.copy()
            corrected[:3] = origin - self._ee_pos()
            return self.move_delta(corrected)

        return step

    def move_delta(self, delta: np.ndarray) -> StepFeedback:
        """Apply accurate Cartesian delta while actively holding gripper orientation level."""
        d = np.asarray(delta, dtype=np.float64)
        pos_before = self._ee_pos().copy()
        rot_before = self._ee_rotmat().copy()
        if self._rot_ref is None:
            self._rot_ref = rot_before.copy()

        target_pos = pos_before + d[:3]
        target_rot = self._rot_ref.copy()
        if len(d) == 4 and abs(d[3]) > 1e-6:
            target_rot = _rot_z(float(d[3])) @ self._rot_ref
            self._rot_ref = target_rot.copy()
        elif len(d) >= 6 and float(np.linalg.norm(d[3:6])) > 1e-6:
            from scipy.spatial.transform import Rotation
            target_rot = Rotation.from_rotvec(d[3:6]).as_matrix() @ self._rot_ref
            self._rot_ref = target_rot.copy()

        # Closed-loop inner PD steps (gives crisp, zero-sag motion & intermediate frames for trackers!)
        stalled = 0
        prev_err = float("inf")
        for k in range(self.max_inner_steps):
            self._inner_step(target_pos, target_rot, self._gripper_cmd)
            if self.on_substep_callback is not None and (k % 3 == 2):
                self.on_substep_callback(self.read_cameras())
            pe = float(np.linalg.norm(target_pos - self._ee_pos()))
            re = float(np.linalg.norm(_rotation_error(target_rot, self._ee_rotmat())))
            if k >= 2 and pe < self.pos_tol_m and re < np.deg2rad(1.5):
                break
            if abs(prev_err - pe) < 0.0004 and k >= 6:
                stalled += 1
                if stalled >= 4:
                    break
            else:
                stalled = 0
            prev_err = pe

        self.step_count += 1
        actual_pos_delta = self._ee_pos() - pos_before
        applied = d.copy()
        applied[:3] = actual_pos_delta
        if len(d) >= 4:
            actual_rotvec = _rotation_error(self._ee_rotmat(), rot_before)
            if len(d) == 4:
                applied[3] = float(actual_rotvec[2])
            elif len(d) >= 6:
                applied[3:6] = actual_rotvec
        # Detect physical table/object stop if commanded >1.2cm translation without large concurrent rotation
        cmd_norm = float(np.linalg.norm(d[:3]))
        act_norm = float(np.linalg.norm(actual_pos_delta))
        rot_cmd = float(np.linalg.norm(d[3:])) if len(d) > 3 else 0.0
        contact = (cmd_norm > 0.012) and (rot_cmd < np.deg2rad(4.0)) and (act_norm < 0.18 * cmd_norm)
        return StepFeedback(contact_triggered=contact, applied_delta=applied)

    def set_gripper(self, state: GripperState) -> StepFeedback:
        self._gripper_cmd = -1.0 if state == "open" else 1.0
        hold_pos = self._ee_pos().copy()
        if self._rot_ref is None:
            self._rot_ref = self._ee_rotmat()
        for _ in range(18):
            self._inner_step(hold_pos, self._rot_ref, self._gripper_cmd)
        return StepFeedback(contact_triggered=False, gripper_width_m=self.gripper_opening_m())

    def is_success(self) -> bool:
        if hasattr(self.env, "check_success"):
            return bool(self.env.check_success())
        return False

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()


@dataclass
class WildCamConfig:
    """Configuration for the WildCam uncalibrated robustness benchmark (Section 5.1)."""

    randomize_view_on_reset: bool = True
    azimuth_jitter_deg: float = 25.0
    elevation_jitter_deg: float = 10.0
    fov_jitter_deg: float = 6.0
    # Mid-episode camera kick parameters
    enable_camera_kick: bool = False
    kick_at_step: int = 16
    kick_cam_name: str = "agentview"
    kick_yaw_deg: float = 30.0
    seed: int = 0


class WildCamWrapper(RobotEnv):
    """Wraps a LiberoEnvAdapter to inject Zero-Calib Random Views & Mid-Episode Camera Kicks."""

    def __init__(self, adapter: LiberoEnvAdapter, config: Optional[WildCamConfig] = None):
        self.adapter = adapter
        self.config = config or WildCamConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self._kicked = False
        self._orig_cam_state: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    def _backup_cameras(self) -> None:
        sim = self.adapter.sim
        for cname in (self.adapter.cam1_name, self.adapter.cam2_name):
            cid = sim.model.camera_name2id(cname)
            if cname not in self._orig_cam_state:
                self._orig_cam_state[cname] = (
                    sim.model.cam_pos[cid].copy(),
                    sim.model.cam_quat[cid].copy(),
                    float(sim.model.cam_fovy[cid]),
                )

    def _rotate_mujoco_camera(
        self,
        cam_name: str,
        yaw_deg: float,
        pitch_deg: float = 0.0,
        fov_delta: float = 0.0,
    ) -> None:
        """Rotate a MuJoCo camera about the table workspace center without telling the agent."""
        sim = self.adapter.sim
        cid = sim.model.camera_name2id(cam_name)
        table_center = np.array([0.0, 0.0, 0.90])

        pos = sim.model.cam_pos[cid].copy()
        rel = pos - table_center
        rel = _rot_z(np.deg2rad(yaw_deg)) @ rel
        if abs(pitch_deg) > 1e-6:
            rel[2] = max(0.20, rel[2] + 0.008 * pitch_deg)
        new_pos = table_center + rel
        sim.model.cam_pos[cid] = new_pos

        forward = table_center - new_pos
        forward /= np.linalg.norm(forward) + 1e-12
        right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, forward)
        R = np.column_stack([right, up, -forward])
        sim.model.cam_quat[cid] = self._mat_to_quat_wxyz(R)
        sim.model.cam_fovy[cid] = float(np.clip(sim.model.cam_fovy[cid] + fov_delta, 32.0, 72.0))
        sim.forward()

    @staticmethod
    def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
        tr = float(np.trace(R))
        if tr > 0:
            s = 0.5 / np.sqrt(tr + 1.0)
            w = 0.25 / s
            x = (R[2, 1] - R[1, 2]) * s
            y = (R[0, 2] - R[2, 0]) * s
            z = (R[1, 0] - R[0, 1]) * s
        elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
            w = (R[2, 1] - R[1, 2]) / s
            x = 0.25 * s
            y = (R[0, 1] + R[1, 0]) / s
            z = (R[0, 2] + R[2, 0]) / s
        elif R[1, 1] > R[2, 2]:
            s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
            w = (R[0, 2] - R[2, 0]) / s
            x = (R[0, 1] + R[1, 0]) / s
            y = 0.25 * s
            z = (R[1, 2] + R[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
            w = (R[1, 0] - R[0, 1]) / s
            x = (R[0, 2] + R[2, 0]) / s
            y = (R[1, 2] + R[2, 1]) / s
            z = 0.25 * s
        q = np.array([w, x, y, z], dtype=np.float64)
        return q / (np.linalg.norm(q) + 1e-12)

    def reset(self, init_state: Optional[np.ndarray] = None) -> CameraBatch:
        self.adapter.reset(init_state=init_state)
        self._backup_cameras()
        self._kicked = False

        sim = self.adapter.sim
        for cname, (p, q, fov) in self._orig_cam_state.items():
            cid = sim.model.camera_name2id(cname)
            sim.model.cam_pos[cid] = p.copy()
            sim.model.cam_quat[cid] = q.copy()
            sim.model.cam_fovy[cid] = fov
        sim.forward()

        if self.config.randomize_view_on_reset:
            for cname in (self.adapter.cam1_name, self.adapter.cam2_name):
                if "eye_in_hand" in cname:
                    continue
                self._rotate_mujoco_camera(
                    cname,
                    yaw_deg=float(self.rng.uniform(-self.config.azimuth_jitter_deg, self.config.azimuth_jitter_deg)),
                    pitch_deg=float(self.rng.uniform(-self.config.elevation_jitter_deg, self.config.elevation_jitter_deg)),
                    fov_delta=float(self.rng.uniform(-self.config.fov_jitter_deg, self.config.fov_jitter_deg)),
                )
        return self.read_cameras()

    def read_cameras(self) -> CameraBatch:
        return self.adapter.read_cameras()

    def move_delta(self, delta: np.ndarray) -> StepFeedback:
        fb = self.adapter.move_delta(delta)
        if (
            self.config.enable_camera_kick
            and not self._kicked
            and self.adapter.step_count >= self.config.kick_at_step
        ):
            self._rotate_mujoco_camera(self.config.kick_cam_name, yaw_deg=self.config.kick_yaw_deg)
            self._kicked = True
        return fb

    def set_gripper(self, state: GripperState) -> StepFeedback:
        return self.adapter.set_gripper(state)

    def is_success(self) -> bool:
        return self.adapter.is_success()

    def close(self) -> None:
        self.adapter.close()
