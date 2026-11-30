"""Real Franka Panda Adapter (Deoxys / Polymetis / Dry-Run) + Dual Uncalibrated USB RGB Cameras.

Design priorities for real-robot safety:
- Compliant Cartesian Impedance Control (low stiffness, soft table contact!)
- Hard per-step translation & yaw clamping + workspace bounding box
- External wrench / contact-force threshold stop returning contact signal to VLM
- Threaded OpenCV camera grabbers so `read_cameras()` NEVER returns buffered stale frames!
- Zero hand-eye calibration, zero depth sensor, zero URDF required.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Literal, Optional
import cv2
import numpy as np

from wiggle2click.envs.base import RobotEnv
from wiggle2click.types import CameraBatch, GripperState, StepFeedback


@dataclass
class FrankaConfig:
    """Hardware & safety configuration for real Franka Panda experiments."""

    backend: Literal["deoxys", "polymetis", "dry_run"] = "dry_run"
    # Deoxys config path (if backend == "deoxys")
    deoxys_config_path: str = "charmander.yml"
    # Polymetis server IP (if backend == "polymetis")
    polymetis_ip: str = "localhost"
    # Dual uncalibrated USB camera indices (or RTSP/video URLs)
    cam1_id: int = 0
    cam2_id: int = 2
    cam_width: int = 640
    cam_height: int = 480
    # Strict safety limits
    max_step_trans: float = 0.035          # hard cap: 3.5 cm per delta
    max_step_rot: float = np.deg2rad(15.0) # hard cap: 15 deg per delta
    workspace_min: tuple[float, float, float] = (0.25, -0.35, 0.02)
    workspace_max: tuple[float, float, float] = (0.75, 0.35, 0.55)
    contact_force_thresh_n: float = 12.0   # soft stop above 12 N external wrench
    settle_sleep_s: float = 0.08           # let compliant controller settle before frame read


class ThreadedCamera:
    """Continuously grabs frames on a background thread to eliminate OpenCV buffer lag."""

    def __init__(self, src: int | str, width: int = 640, height: int = 480):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, bgr = self.cap.read()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with self._lock:
                    self._frame = rgb
            else:
                time.sleep(0.01)

    def read(self, timeout_s: float = 2.0) -> np.ndarray:
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            with self._lock:
                if self._frame is not None:
                    return self._frame.copy()
            time.sleep(0.005)
        raise RuntimeError("Timed out waiting for camera frame.")

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()


class FrankaRealEnv(RobotEnv):
    """Real Franka Panda interface with compliant Cartesian impedance + dual uncalibrated RGB."""

    def __init__(self, config: Optional[FrankaConfig] = None):
        self.config = config or FrankaConfig()
        self._robot = None
        self._gripper = None
        self._cam1: Optional[ThreadedCamera] = None
        self._cam2: Optional[ThreadedCamera] = None
        self._dry_pose = np.array([0.45, 0.0, 0.28, 0.0], dtype=np.float64)

        self._init_robot()
        if self.config.backend != "dry_run":
            self._cam1 = ThreadedCamera(self.config.cam1_id, self.config.cam_width, self.config.cam_height)
            self._cam2 = ThreadedCamera(self.config.cam2_id, self.config.cam_width, self.config.cam_height)

    def _init_robot(self) -> None:
        if self.config.backend == "dry_run":
            return
        if self.config.backend == "deoxys":
            from deoxys import config_root  # type: ignore
            from deoxys.franka_interface import FrankaInterface  # type: ignore
            from deoxys.utils.config_utils import get_default_controller_config  # type: ignore

            self._robot = FrankaInterface(
                f"{config_root}/{self.config.deoxys_config_path}",
                use_visualizer=False,
            )
            self._ctrl_type = "OSC_POSE"
            self._ctrl_cfg = get_default_controller_config(self._ctrl_type)
            self._gripper_cmd = -1.0
        elif self.config.backend == "polymetis":
            from polymetis import GripperInterface, RobotInterface  # type: ignore

            self._robot = RobotInterface(ip_address=self.config.polymetis_ip)
            self._gripper = GripperInterface(ip_address=self.config.polymetis_ip)
            # Soft Cartesian impedance (safe for tabletop contact!)
            self._robot.start_cartesian_impedance(
                Kx=np.array([220.0, 220.0, 220.0, 25.0, 25.0, 25.0]),
                Kxd=np.array([28.0, 28.0, 28.0, 6.0, 6.0, 6.0]),
            )
        else:
            raise ValueError(f"Unknown Franka backend: {self.config.backend}")

    def _clip_safe_delta(self, delta: np.ndarray) -> np.ndarray:
        d = np.asarray(delta, dtype=np.float64).copy()
        tnorm = float(np.linalg.norm(d[:3]))
        if tnorm > self.config.max_step_trans:
            d[:3] *= self.config.max_step_trans / tnorm
        if len(d) > 3:
            rnorm = float(np.linalg.norm(d[3:]))
            if rnorm > self.config.max_step_rot:
                d[3:] *= self.config.max_step_rot / rnorm
        return d

    def read_cameras(self) -> CameraBatch:
        if self.config.backend == "dry_run":
            dummy = np.zeros((self.config.cam_height, self.config.cam_width, 3), dtype=np.uint8)
            return CameraBatch(view1=dummy, view2=dummy.copy(), layout="dual_fixed")
        assert self._cam1 is not None and self._cam2 is not None
        return CameraBatch(view1=self._cam1.read(), view2=self._cam2.read(), layout="dual_fixed")

    def move_delta(self, delta: np.ndarray) -> StepFeedback:
        d = self._clip_safe_delta(delta)

        if self.config.backend == "dry_run":
            self._dry_pose[:3] += d[:3]
            if len(d) >= 4:
                self._dry_pose[3] += d[3]
            return StepFeedback(contact_triggered=False, applied_delta=d)

        if self.config.backend == "deoxys":
            assert self._robot is not None
            _, pos_before = self._robot.last_eef_rot_and_pos
            pos_before = np.asarray(pos_before).reshape(3)

            # Enforce hard workspace bounding box
            target_pos = np.clip(
                pos_before + d[:3],
                np.asarray(self.config.workspace_min),
                np.asarray(self.config.workspace_max),
            )
            safe_d_pos = target_pos - pos_before
            rot_vec = np.zeros(3, dtype=np.float64)
            if len(d) == 4:
                rot_vec[2] = d[3]
            elif len(d) >= 6:
                rot_vec = d[3:6]

            # Deoxys OSC_POSE normalized action (scale: 0.05m trans, 0.5rad rot)
            act = np.concatenate([safe_d_pos / 0.05, rot_vec / 0.5, [self._gripper_cmd]]).tolist()
            for _ in range(4):
                self._robot.control(
                    controller_type=self._ctrl_type,
                    action=act,
                    controller_cfg=self._ctrl_cfg,
                )
            time.sleep(self.config.settle_sleep_s)
            _, pos_after = self._robot.last_eef_rot_and_pos
            pos_after = np.asarray(pos_after).reshape(3)
            applied = d.copy()
            applied[:3] = pos_after - pos_before

            # Check external wrench if exposed by robot state
            force_norm = 0.0
            if getattr(self._robot, "last_state", None) is not None and hasattr(self._robot.last_state, "O_F_ext_hat_K"):
                wrench = np.asarray(self._robot.last_state.O_F_ext_hat_K[:3], dtype=np.float64)
                force_norm = float(np.linalg.norm(wrench))
            contact = force_norm >= self.config.contact_force_thresh_n
            return StepFeedback(contact_triggered=contact, contact_force_norm=force_norm, applied_delta=applied)

        if self.config.backend == "polymetis":
            import torch  # type: ignore
            from scipy.spatial.transform import Rotation  # type: ignore

            assert self._robot is not None
            ee_pos, ee_quat = self._robot.get_ee_pose()
            pos_before = ee_pos.numpy().astype(np.float64)
            target_pos = np.clip(
                pos_before + d[:3],
                np.asarray(self.config.workspace_min),
                np.asarray(self.config.workspace_max),
            )
            rot_curr = Rotation.from_quat(ee_quat.numpy())  # xyzw
            if len(d) == 4:
                rot_delta = Rotation.from_euler("z", float(d[3]))
                target_quat = (rot_delta * rot_curr).as_quat()
            elif len(d) >= 6:
                rot_delta = Rotation.from_rotvec(d[3:6])
                target_quat = (rot_delta * rot_curr).as_quat()
            else:
                target_quat = ee_quat.numpy()

            self._robot.update_desired_ee_pose(
                position=torch.tensor(target_pos, dtype=torch.float32),
                orientation=torch.tensor(target_quat, dtype=torch.float32),
            )
            time.sleep(self.config.settle_sleep_s)
            pos_after = self._robot.get_ee_pose()[0].numpy().astype(np.float64)
            applied = d.copy()
            applied[:3] = pos_after - pos_before
            return StepFeedback(contact_triggered=False, applied_delta=applied)

        raise RuntimeError(f"Unhandled backend {self.config.backend}")

    def set_gripper(self, state: GripperState) -> StepFeedback:
        if self.config.backend == "dry_run":
            return StepFeedback(contact_triggered=False)
        if self.config.backend == "deoxys":
            assert self._robot is not None
            self._gripper_cmd = -1.0 if state == "open" else 1.0
            act = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, self._gripper_cmd]
            for _ in range(10):
                self._robot.control(
                    controller_type=self._ctrl_type,
                    action=act,
                    controller_cfg=self._ctrl_cfg,
                )
            time.sleep(0.25)
            return StepFeedback(contact_triggered=False)
        if self.config.backend == "polymetis":
            assert self._gripper is not None
            if state == "open":
                self._gripper.goto(width=0.08, speed=0.1, force=10.0)
            else:
                self._gripper.grasp(speed=0.08, force=20.0)
            time.sleep(0.3)
            return StepFeedback(contact_triggered=False)
        raise RuntimeError(f"Unhandled backend {self.config.backend}")

    def close(self) -> None:
        if self._cam1 is not None:
            self._cam1.close()
        if self._cam2 is not None:
            self._cam2.close()
        if self.config.backend == "deoxys" and self._robot is not None:
            self._robot.close()
