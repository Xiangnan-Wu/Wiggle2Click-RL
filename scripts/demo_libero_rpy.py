"""Live Qwen3.5-9B + Wiggle-to-Click 4-DoF (Yaw) & 6-DoF (Roll/Pitch/Yaw) Demos in Real LIBERO MuJoCo.

Demonstrates our existing zero-calibration Wiggle-to-Click framework controlling full RPY orientations
purely from 2D target points in two uncalibrated RGB cameras (ZERO camera matrices, ZERO depth,
ZERO URDF, ZERO Euler angles predicted by the VLM):

  - Mode `4dof_yaw` (libero_goal Task 6: "put the cream cheese in the bowl", rotated +55 deg in Yaw):
      1. ActiveJacobianProber(dof=4) probes J in R^{8x4} (2 fingertips x 2 views).
      2. Qwen3.5-9B predicts a pure 2D grasp line (p_L*, p_R*) across the narrow sides of the rotated
         cream cheese box + destination bowl in clean View 1 & View 2.
      3. WeightedBroydenServo(dof=4) simultaneously solves (dx, dy, dz, dyaw) to align both fingertips
         onto the 2D grasp line, grasps the rotated box, and drops it into the bowl!

  - Mode `6dof_drawer` (libero_goal Task 0: "open the middle drawer of the cabinet"):
      1. ActiveJacobianProber(dof=6) probes J in R^{12x6} (3 rigid hand keypoints: p_L, p_R, p_wrist).
      2. Qwen3.5-9B grounds the middle silver drawer handle in clean View 1 & View 2.
      3. From the handle's 2D center + probed J columns, constructs 3 pure-2D target keypoints
         (finger above handle, finger below handle, wrist horizontally to the right -> horizontal approach!).
      4. WeightedBroydenServo(dof=6) automatically rotates the Franka wrist ~80 deg in Roll/Pitch from
         vertical top-down to horizontal side-approach purely from 2D pixels, clamps the handle, and pulls it open!

Note on 2D keypoint tracking: uses a noisy 2D keypoint tracker (sigma=0.5 px, simulating CoTracker3
under large 80-deg self-occluding rotations) that exposes ONLY noisy 2D pixel coordinates — ZERO
camera intrinsics, extrinsics, depth, URDF, or object poses are ever given to Wiggle-to-Click.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import re
import subprocess
import time
from typing import Optional

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image
from scipy.spatial.transform import Rotation

from wiggle2click.discovery import self_discover_hand_keypoints
from wiggle2click.envs.libero_env import LiberoEnvAdapter
from wiggle2click.geometry import ActiveJacobianProber, ProbeConfig, epipolar_consistency_check
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import CoTracker3OnlineTracker
from wiggle2click.types import CameraBatch, TrackingState


def _b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class Noisy2DKeypointTracker:
    """Simulated CoTracker3 2D keypoint tracker (sigma=0.5px) for 2-pt (4-DoF) or 3-pt (6-DoF) hand tracking.

    Exposes ONLY noisy 2D pixel positions in both cameras (NEVER camera matrices, depth, or 3D poses!).
    """

    def __init__(self, adapter: LiberoEnvAdapter, num_kpts: int = 2, sigma_pix: float = 0.5, seed: int = 0):
        self.adapter = adapter
        self.num_kpts = num_kpts
        self.sigma_pix = sigma_pix
        self.rng = np.random.default_rng(seed)

    def _proj(self, pt3: np.ndarray, cam: str) -> np.ndarray:
        from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix  # type: ignore

        sim = self.adapter.sim
        sz = self.adapter.render_size
        K = get_camera_intrinsic_matrix(sim, cam, sz, sz)
        pc = np.linalg.inv(get_camera_extrinsic_matrix(sim, cam)) @ np.append(pt3, 1.0)
        uv = K @ pc[:3]
        return np.array([uv[0] / uv[2], uv[1] / uv[2]], dtype=np.float64)

    def initialize(self, batch: CameraBatch, p1: np.ndarray, p2: np.ndarray) -> TrackingState:
        return self.update(batch)

    def update(self, batch: CameraBatch) -> TrackingState:
        p = self.adapter._ee_pos()
        R = self.adapter._ee_rotmat()
        # Local gripper frame: left fingertip (-Y), right fingertip (+Y), wrist (-Z = up along hand axis)
        pts3 = [
            p + R @ np.array([0.0, -0.04, 0.0]),
            p + R @ np.array([0.0, 0.04, 0.0]),
        ]
        if self.num_kpts >= 3:
            pts3.append(p + R @ np.array([0.0, 0.0, -0.09]))
        v1 = np.concatenate([self._proj(q, self.adapter.cam1_name) for q in pts3])
        v2 = np.concatenate([self._proj(q, self.adapter.cam2_name) for q in pts3])
        pix = np.concatenate([v1, v2])
        if self.sigma_pix > 0.0:
            pix = pix + self.rng.normal(0.0, self.sigma_pix, size=pix.shape)
        return TrackingState(pixels=pix, visibility=np.ones_like(pix))


class MultiKptVideoRecorder:
    """Streams dual-view H.264 MP4 with live multi-keypoint cursors (p_L red, p_R cyan, p_W yellow) & target overlays."""

    def __init__(self, out_path: Path, size: int, fps: int = 18, header: str = ""):
        self.size = size
        self.header = header
        self.header_h = 34
        self.sep_w = 4
        self.out_w = size * 2 + self.sep_w
        self.out_h = size + self.header_h
        self.phase = "INIT"
        self.target_pts_v1: Optional[np.ndarray] = None  # (K, 2)
        self.target_pts_v2: Optional[np.ndarray] = None  # (K, 2)
        self.extra_pt_v1: Optional[np.ndarray] = None
        self.extra_pt_v2: Optional[np.ndarray] = None
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.out_w}x{self.out_h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    @staticmethod
    def _draw_kpts(
        img: np.ndarray,
        cur_pts: Optional[np.ndarray],
        tgt_pts: Optional[np.ndarray],
        extra_pt: Optional[np.ndarray],
        title: str,
        cur_vis: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        # Colors: p_L = green, p_R = cyan, p_wrist = yellow
        colors = [(40, 240, 90), (60, 220, 255), (255, 220, 40)]
        labels = ["L", "R", "W"]

        if tgt_pts is not None:
            pts = tgt_pts.reshape(-1, 2)
            if len(pts) >= 2:
                cv2.line(out, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (255, 70, 70), 2, cv2.LINE_AA)
            if len(pts) >= 3:
                mid = 0.5 * (pts[0] + pts[1])
                cv2.line(out, tuple(np.round(mid).astype(int)), tuple(np.round(pts[2]).astype(int)), (255, 140, 40), 2, cv2.LINE_AA)
            for i, pt in enumerate(pts):
                px, py = int(round(pt[0])), int(round(pt[1]))
                cv2.circle(out, (px, py), 7, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.circle(out, (px, py), 6, (255, 60, 60), 2, cv2.LINE_AA)

        if cur_pts is not None:
            pts = cur_pts.reshape(-1, 2)
            vis_ok = [True if cur_vis is None else (float(cur_vis[i]) > 0.10) for i in range(len(pts))]
            if len(pts) >= 2 and vis_ok[0] and vis_ok[1]:
                cv2.line(out, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (40, 240, 90), 2, cv2.LINE_AA)
            if len(pts) >= 3 and vis_ok[0] and vis_ok[1] and vis_ok[2]:
                mid = 0.5 * (pts[0] + pts[1])
                cv2.line(out, tuple(np.round(mid).astype(int)), tuple(np.round(pts[2]).astype(int)), (255, 220, 40), 2, cv2.LINE_AA)
            for i, pt in enumerate(pts):
                px, py = int(round(pt[0])), int(round(pt[1]))
                if vis_ok[i]:
                    col = colors[i % len(colors)]
                    cv2.circle(out, (px, py), 6, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(out, (px, py), 4, col, -1, cv2.LINE_AA)
                    cv2.putText(out, labels[i], (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 2, cv2.LINE_AA)
                    cv2.putText(out, labels[i], (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
                else:
                    # Occluded / gated out (weight = 0.0 in Weighted LM-IBVS)
                    cv2.circle(out, (px, py), 5, (150, 150, 150), 1, cv2.LINE_AA)
                    cv2.putText(out, f"{labels[i]}(occ)", (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (160, 160, 160), 1, cv2.LINE_AA)

        if extra_pt is not None:
            ex, ey = int(round(extra_pt[0])), int(round(extra_pt[1]))
            cv2.circle(out, (ex, ey), 7, (50, 140, 255), 2, cv2.LINE_AA)

        cv2.rectangle(out, (0, h - 22), (min(w, 8 * len(title) + 16), h), (20, 35, 60), -1)
        cv2.putText(out, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def add_frame(self, batch: CameraBatch, state: Optional[TrackingState] = None, rpy_deg: Optional[np.ndarray] = None, repeat: int = 1) -> None:
        if self._proc.stdin is None:
            return
        c1 = c2 = v1_w = v2_w = None
        if state is not None:
            half = len(state.pixels) // 2
            c1 = state.pixels[:half].reshape(-1, 2)
            c2 = state.pixels[half:].reshape(-1, 2)
            v1_w = state.visibility[:half:2]
            v2_w = state.visibility[half::2]
        v1 = self._draw_kpts(batch.view1, c1, self.target_pts_v1, self.extra_pt_v1, "VIEW 1 (agentview)", cur_vis=v1_w)
        v2 = self._draw_kpts(batch.view2, c2, self.target_pts_v2, self.extra_pt_v2, "VIEW 2 (sideview)", cur_vis=v2_w)
        sep = np.full((self.size, self.sep_w, 3), 235, dtype=np.uint8)
        canvas = np.full((self.out_h, self.out_w, 3), 24, dtype=np.uint8)
        canvas[self.header_h:, :] = np.concatenate([v1, sep, v2], axis=1)
        rpy_str = f"  |  dRPY=({rpy_deg[0]:+.0f},{rpy_deg[1]:+.0f},{rpy_deg[2]:+.0f})deg" if rpy_deg is not None else ""
        label = f"{self.header}  |  {self.phase}{rpy_str}"
        cv2.putText(canvas, label[:132], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 245, 255), 1, cv2.LINE_AA)
        raw = canvas.tobytes()
        for _ in range(max(1, repeat)):
            self._proc.stdin.write(raw)

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)


def _call_qwen_json(client: OpenAI, model: str, messages: list[dict], max_tokens: int = 1400, thinking: bool = True) -> dict | list:
    for use_think in ([True, False] if thinking else [False]):
        resp = client.chat.completions.create(
            model=model,
            temperature=0.0,
            max_tokens=max_tokens if use_think else 350,
            extra_body={"chat_template_kwargs": {"enable_thinking": use_think}},
            messages=messages,
        )
        msg = resp.choices[0].message
        txt = (msg.content or "").strip()
        if not txt:
            extra = getattr(msg, "model_extra", None) or {}
            txt = (getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or "").strip()
        cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
        for blob in (cleaned, txt):
            for pat in (r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", r"(\[[^\[\]]*\{.*?\}[^\[\]]*\])", r"(\{.*\})"):
                for m in reversed(list(re.finditer(pat, blob, flags=re.DOTALL))):
                    try:
                        return json.loads(m.group(1))
                    except Exception:
                        continue
    raise ValueError(f"Could not parse JSON from Qwen response: {txt[-300:]!r}")


def _norm_to_px(pt: list[float], size: int) -> np.ndarray:
    return np.array([float(pt[0]) * (size - 1) / 1000.0, float(pt[1]) * (size - 1) / 1000.0], dtype=np.float64)


def _bbox_center_px(bbox: list[float], size: int) -> np.ndarray:
    return _norm_to_px([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])], size)


def _make_tracker_and_discover(
    adapter: LiberoEnvAdapter,
    tracker_type: str,
    num_kpts: int,
    dof: int,
    cotracker_ckpt: str,
    rec: MultiKptVideoRecorder,
    drpy_fn,
    seed: int = 0,
    hand_kpt_ckpt: str = "/DATA/wxn/checkpoints/hand_kpt_net/franka_hand_kpt_resnet34.pt",
):
    """Initialize universal frame-by-frame RobotHandKeypointTracker, CoTracker3OnlineTracker, or noisy GT."""
    if tracker_type == "hand_kpt_net":
        tracker = RobotHandKeypointTracker(checkpoint=hand_kpt_ckpt, num_kpts=num_kpts, device="cuda")
        st0 = tracker.initialize(adapter.read_cameras())
        rec.phase = f"0. UNIVERSAL PURE-RGB 2D HAND KEYPOINT DETECTOR ({num_kpts} KPTS)"
        rec.add_frame(adapter.read_cameras(), st0, drpy_fn(), repeat=12)
        adapter.on_substep_callback = lambda b: rec.add_frame(b, tracker.update(b), drpy_fn())
        return tracker

    if tracker_type == "cotracker3":
        rec.phase = f"0. PURE-RGB SELF-DISCOVERY ({num_kpts} HAND KPTS @ +35deg YAW)"
        adapter.on_substep_callback = lambda b: rec.add_frame(b, None, drpy_fn())
        kpts1, kpts2, b_disc, fg_masks = self_discover_hand_keypoints(
            adapter, num_kpts=num_kpts, dof=dof, unocclude_yaw_deg=35.0, wrist_offset_m=0.085, return_masks=True
        )
        tracker = CoTracker3OnlineTracker(
            device="cuda", checkpoint=cotracker_ckpt, add_support_grid=False, cluster_size=3
        )
        st0 = tracker.initialize(b_disc, kpts1, kpts2, fg_masks=fg_masks)
        rec.add_frame(b_disc, st0, drpy_fn(), repeat=14)

        # Hook CoTracker3 frame ingestion + video recording onto every substep!
        # Stay directly at the unoccluded +35deg pose (no backward spin to 0deg self-occlusion!).
        def _substep_ct(b: CameraBatch) -> None:
            tracker.push_frame(b)
            rec.add_frame(b, tracker._pack(), drpy_fn())

        adapter.on_substep_callback = _substep_ct
        return tracker

    tracker = Noisy2DKeypointTracker(adapter, num_kpts=num_kpts, sigma_pix=0.5, seed=seed)
    adapter.on_substep_callback = lambda b: rec.add_frame(b, tracker.update(b), drpy_fn())
    return tracker


def run_demo_4dof_yaw(
    base_url: str,
    model: str,
    out_dir: Path,
    rot_yaw_deg: float = 55.0,
    tracker_type: str = "hand_kpt_net",
    cotracker_ckpt: str = "/DATA/wxn/checkpoints/cotracker3/scaled_online.pth",
    hand_kpt_ckpt: str = "/DATA/wxn/checkpoints/hand_kpt_net/franka_hand_kpt_resnet34.pt",
) -> dict:
    """Demo 1: 4-DoF (X, Y, Z, Yaw) zero-calib grasp of a +55 deg rotated cream cheese box into bowl."""
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    size = 512
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = suite.get_task(6)  # put the cream cheese in the bowl
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    raw.seed(42)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=size)
    adapter.reset(init_state=suite.get_task_init_states(6)[0])

    # Rotate the cream cheese box by +rot_yaw_deg around Z so Yaw alignment is genuinely required!
    sim = adapter.sim
    jid = sim.model.joint_name2id("cream_cheese_1_joint0")
    qadr = sim.model.jnt_qposadr[jid]
    q_cur = sim.data.qpos[qadr + 3:qadr + 7].copy()  # wxyz
    R_cur = Rotation.from_quat([q_cur[1], q_cur[2], q_cur[3], q_cur[0]]).as_matrix()
    R_new = Rotation.from_euler("z", rot_yaw_deg, degrees=True).as_matrix() @ R_cur
    q_xyzw = Rotation.from_matrix(R_new).as_quat()
    sim.data.qpos[qadr + 3:qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    sim.forward()
    for _ in range(10):
        adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)

    R0 = adapter._ee_rotmat().copy()

    def _drpy() -> np.ndarray:
        return np.rad2deg(Rotation.from_matrix(adapter._ee_rotmat() @ R0.T).as_euler("xyz", degrees=False))

    rec = MultiKptVideoRecorder(
        out_dir / f"rollout_4dof_yaw_{tracker_type}.mp4", size=size, fps=18,
        header=f"Wiggle2Click 4-DoF ({tracker_type.upper()}) + {model} | Box ({rot_yaw_deg:+.0f}deg)",
    )
    tracker = _make_tracker_and_discover(
        adapter, tracker_type, num_kpts=2, dof=4, cotracker_ckpt=cotracker_ckpt,
        rec=rec, drpy_fn=_drpy, seed=0, hand_kpt_ckpt=hand_kpt_ckpt,
    )

    # 1. Zero-Calib 4-DoF Active Jacobian Probing (J in R^{8x4})
    rec.phase = "1. 0.4s 4-DoF PROBING (dx,dy,dz,dyaw -> J in R^{8x4})"
    prober = ActiveJacobianProber(dof=4, config=ProbeConfig(delta_trans=0.025, delta_rot=np.deg2rad(12.0), method="central"))
    J4, state = prober.probe(adapter, tracker)

    # 2. Live Qwen3.5-9B Pure-2D Grasp Line (p_L*, p_R*) + Destination Bowl Grounding
    batch = adapter.read_cameras()
    state = tracker.update(batch)
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    t_vlm0 = time.time()

    p_v1 = (
        f"Robot task: \"{task.language}\"\n"
        "Locate the tight 2D bounding box [x1, y1, x2, y2] (integers in 0..1000) of:\n"
        "1) the blue rectangular cream cheese box (`cream_cheese_bbox_v1`)\n"
        "2) the black round bowl (`bowl_bbox_v1`)\n"
        "Output ONLY JSON: {\"cream_cheese_bbox_v1\": [x1, y1, x2, y2], \"bowl_bbox_v1\": [x1, y1, x2, y2]}"
    )
    d1_box = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
        {"type": "text", "text": p_v1},
    ]}])

    # Zoomed-in crop around the rotated cream cheese box so Qwen3.5-9B clearly sees its 55-deg diagonal edges!
    cc_c1_init = _bbox_center_px(d1_box["cream_cheese_bbox_v1"], size)
    crop_r = 72
    cx0 = int(np.clip(round(cc_c1_init[0]) - crop_r, 0, size - 2 * crop_r))
    cy0 = int(np.clip(round(cc_c1_init[1]) - crop_r, 0, size - 2 * crop_r))
    crop_img = batch.view1[cy0:cy0 + 2 * crop_r, cx0:cx0 + 2 * crop_r]
    crop_hi = cv2.resize(crop_img, (384, 384), interpolation=cv2.INTER_CUBIC)
    p_grasp = (
        "This zoomed-in close-up shows a rotated rectangular blue cream cheese box on a wooden table.\n"
        "Give the exact 2D coordinates (integers in 0..1000 inside this zoomed image) of the centers of the "
        "TWO OPPOSITE SHORT ENDS along the box's LONG AXIS (`end1` and `end2`).\n"
        "Output ONLY JSON: {\"end1\": [x1, y1], \"end2\": [x2, y2]}"
    )
    d1_line = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(crop_hi)}"}},
        {"type": "text", "text": p_grasp},
    ]}])
    if isinstance(d1_line, dict):
        pt_a = d1_line.get("end1") or d1_line.get("p1") or list(d1_line.values())[0]
        pt_b = d1_line.get("end2") or d1_line.get("p2") or list(d1_line.values())[1]
    else:
        pts_parsed = []
        for it in d1_line:
            if isinstance(it, dict):
                v = it.get("point_2d") or it.get("point") or it.get("bbox_2d")
                if isinstance(v, list) and len(v) == 4:
                    v = [0.5 * (v[0] + v[2]), 0.5 * (v[1] + v[3])]
                if isinstance(v, list) and len(v) == 2:
                    pts_parsed.append(v)
            elif isinstance(it, list) and len(it) == 2:
                pts_parsed.append(it)
        pt_a, pt_b = pts_parsed[0], pts_parsed[1]
    p1_crop = _norm_to_px(pt_a, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
    p2_crop = _norm_to_px(pt_b, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
    d1 = {"box": d1_box, "long_axis_crop": d1_line, "end1_v1_px": np.round(p1_crop, 1).tolist(), "end2_v1_px": np.round(p2_crop, 1).tolist()}

    p_v2 = (
        f"Robot task: \"{task.language}\"\n"
        "Look at this side-view tabletop image. Locate the tight 2D bounding boxes [x1, y1, x2, y2] (0..1000) of:\n"
        "1) the small blue rectangular cream cheese box on the wooden table (`cream_cheese`)\n"
        "2) the metallic/black round bowl sitting next to the white red-striped plate (`bowl` — NOT the stove knob on the far right!).\n"
        "Output ONLY JSON: [{\"label\": \"cream_cheese\", \"bbox_2d\": [x1,y1,x2,y2]}, {\"label\": \"bowl\", \"bbox_2d\": [x1,y1,x2,y2]}]"
    )
    d2_raw = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
        {"type": "text", "text": p_v2},
    ]}])
    vlm_s = round(time.time() - t_vlm0, 2)

    items2 = d2_raw if isinstance(d2_raw, list) else [{"label": k, "bbox_2d": v} for k, v in d2_raw.items() if isinstance(v, list) and len(v) == 4]
    J_tcp = np.vstack([0.5 * (J4[0:2, :3] + J4[2:4, :3]), 0.5 * (J4[4:6, :3] + J4[6:8, :3])])

    def _pick_v2_by_epi(c1_px: np.ndarray, keys: tuple[str, ...]) -> np.ndarray:
        cands = [it for it in items2 if any(k in str(it.get("label", "")).lower() for k in keys)] or items2
        best_c2, best_r = None, 1e9
        for it in cands:
            c2_cand = _bbox_center_px(it["bbox_2d"], size)
            r = epipolar_consistency_check(J_tcp, np.concatenate([c1_px, c2_cand]) - state.tcp_pixels(), tau_epi=0.35).residual
            if r < best_r:
                best_r, best_c2 = r, c2_cand
        assert best_c2 is not None
        return best_c2

    pL1, pR1 = p1_crop, p2_crop
    c1 = 0.5 * (pL1 + pR1)
    bowl_c1 = _bbox_center_px(d1_box["bowl_bbox_v1"], size)
    c2 = _pick_v2_by_epi(c1, ("cream", "cheese", "blue", "box"))
    bowl_c2 = _pick_v2_by_epi(bowl_c1, ("bowl",))
    d2 = {"items": items2}

    # Zero-calib projection: map Qwen's 2D long-axis vector into robot XY via probed J_tcp,
    # then take its 90-deg perpendicular so the parallel jaws pinch across the NARROW width!
    v1_raw = pR1 - pL1
    if np.linalg.norm(v1_raw) < 3.0:
        v1_raw = np.array([1.0, 0.0])
    dxy_long = np.linalg.solve(J_tcp[0:2, 0:2], v1_raw)
    dxy_long /= (np.linalg.norm(dxy_long) + 1e-9)
    dxy_unit = np.array([-dxy_long[1], dxy_long[0]], dtype=np.float64)  # exact 90-deg grasp span!
    half_span_3d = np.array([dxy_unit[0], dxy_unit[1], 0.0]) * 0.040
    span_4 = J_tcp @ half_span_3d  # 3D-consistent half-span in View 1 & View 2!
    # CRITICAL: align (p_R - p_L) sign with the gripper's CURRENT (p_R - p_L) vector to take the shortest Yaw arc (<=90 deg)!
    cur_vec_v1 = state.pixels[2:4] - state.pixels[0:2]
    if float(np.dot(span_4[0:2], cur_vec_v1)) < 0.0:
        span_4 = -span_4

    u_center_4 = np.concatenate([c1, c2])
    u_grasp_8 = np.concatenate([
        u_center_4[0:2] - span_4[0:2],
        u_center_4[0:2] + span_4[0:2],
        u_center_4[2:4] - span_4[2:4],
        u_center_4[2:4] + span_4[2:4],
    ])
    u_bowl_4 = np.concatenate([bowl_c1, bowl_c2])

    # Epipolar consistency check on grounded box center
    epi = epipolar_consistency_check(J_tcp, u_center_4 - state.tcp_pixels(), tau_epi=0.30)

    rec.target_pts_v1 = u_grasp_8[0:4].reshape(2, 2)
    rec.target_pts_v2 = u_grasp_8[4:8].reshape(2, 2)
    rec.extra_pt_v1 = bowl_c1
    rec.extra_pt_v2 = bowl_c2
    rec.phase = f"2. QWEN 2D GRASP LINE (epi={epi.residual:.2f}) -> 4-DoF SERVO"
    rec.add_frame(batch, state, _drpy(), repeat=24)

    # 3. Closed-Loop 4-DoF (X, Y, Z, Yaw) Visual Servoing!
    servo = WeightedBroydenServo(
        dof=4, prober=prober,
        config=BroydenServoConfig(alpha=0.58, max_step_trans=0.025, max_step_rot=np.deg2rad(12.0), pixel_tol=2.5, max_servo_steps=45),
    )

    # 3a. Hover 9cm above rotated box WHILE ROTATING YAW TO ALIGN BOTH FINGERTIPS!
    rec.phase = "3a. 4-DoF SERVO (X,Y,Z + YAW ALIGNMENT) -> HOVER"
    u_hover_8 = u_grasp_8 + 0.09 * J4[:, 2]
    rec.target_pts_v1 = u_hover_8[0:4].reshape(2, 2)
    rec.target_pts_v2 = u_hover_8[4:8].reshape(2, 2)
    J4, state, out1 = servo.servo_to_target(adapter, tracker, J4, u_hover_8, tcp_only=False)
    yaw_aligned_deg = float(_drpy()[2])

    # 3b. Descend straight onto the rotated box preserving aligned Yaw!
    rec.phase = f"3b. DESCEND AT YAW={yaw_aligned_deg:+.1f}deg & PINCH"
    u_desc_8 = u_grasp_8 - 0.012 * J4[:, 2]
    rec.target_pts_v1 = u_desc_8[0:4].reshape(2, 2)
    rec.target_pts_v2 = u_desc_8[4:8].reshape(2, 2)
    J4, state, out2 = servo.servo_to_target(adapter, tracker, J4, u_desc_8, tcp_only=False)

    # Save pre-grasp snapshot
    b_pre = adapter.read_cameras()
    sep = np.full((size, 4, 3), 240, dtype=np.uint8)
    Image.fromarray(np.concatenate([
        rec._draw_kpts(b_pre.view1, state.pixels[:4].reshape(2, 2), u_grasp_8[0:4].reshape(2, 2), bowl_c1, f"PRE-GRASP 4-DoF (Yaw={yaw_aligned_deg:+.1f}deg)", cur_vis=state.visibility[:4:2]),
        sep,
        rec._draw_kpts(b_pre.view2, state.pixels[4:8].reshape(2, 2), u_grasp_8[4:8].reshape(2, 2), bowl_c2, "PRE-GRASP V2", cur_vis=state.visibility[4:8:2]),
    ], axis=1)).save(out_dir / "step2_pregrasp_4dof.png")

    adapter.set_gripper("close")
    state = tracker.update(adapter.read_cameras())
    rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=8)

    # 3c. Lift, move over bowl, lower, release (using tcp_only=True on live J4!)
    rec.phase = "4. LIFT & PLACE IN BOWL"
    rec.target_pts_v1 = rec.target_pts_v2 = None
    J_tcp_live = servo._tcp_rows(J4, state.visibility)
    u_lift_4 = state.tcp_pixels() + 0.14 * J_tcp_live[:, 2]
    J4, state, out3 = servo.servo_to_target(adapter, tracker, J4, u_lift_4, tcp_only=True)
    u_over_4 = u_bowl_4 + 0.13 * J_tcp_live[:, 2]
    J4, state, out4 = servo.servo_to_target(adapter, tracker, J4, u_over_4, tcp_only=True)
    u_drop_4 = u_bowl_4 + 0.05 * J_tcp_live[:, 2]
    J4, state, out5 = servo.servo_to_target(adapter, tracker, J4, u_drop_4, tcp_only=True)

    adapter.set_gripper("open")
    adapter.move_delta(np.zeros(4))
    adapter.move_delta(np.array([0.0, 0.0, 0.10, 0.0]))
    adapter.move_delta(np.zeros(4))
    success = adapter.is_success()

    b_end = adapter.read_cameras()
    state = tracker.update(b_end)
    Image.fromarray(np.concatenate([
        rec._draw_kpts(b_end.view1, state.pixels[:4].reshape(2, 2), None, bowl_c1, f"4-DoF FINAL ({'SUCCESS' if success else 'FAIL'})", cur_vis=state.visibility[:4:2]),
        sep,
        rec._draw_kpts(b_end.view2, state.pixels[4:8].reshape(2, 2), None, bowl_c2, "FINAL V2", cur_vis=state.visibility[4:8:2]),
    ], axis=1)).save(out_dir / "step3_final_4dof.png")
    rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'}"
    rec.add_frame(b_end, state, _drpy(), repeat=28)
    rec.close()
    adapter.close()

    res = {
        "demo": "4dof_yaw_cream_cheese",
        "tracker": tracker_type,
        "instruction": task.language,
        "injected_box_yaw_deg": rot_yaw_deg,
        "achieved_gripper_yaw_deg": round(yaw_aligned_deg, 1),
        "success": success,
        "epipolar_residual": round(epi.residual, 3),
        "hover_steps": out1.steps_taken,
        "hover_px_err": round(out1.final_pixel_error, 2),
        "vlm_time_s": vlm_s,
        "qwen_v1": d1,
        "qwen_v2": d2,
        "video_path": str(out_dir / f"rollout_4dof_yaw_{tracker_type}.mp4"),
    }
    (out_dir / f"result_4dof_{tracker_type}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def run_demo_6dof_drawer(
    base_url: str,
    model: str,
    out_dir: Path,
    tracker_type: str = "hand_kpt_net",
    cotracker_ckpt: str = "/DATA/wxn/checkpoints/cotracker3/scaled_online.pth",
    hand_kpt_ckpt: str = "/DATA/wxn/checkpoints/hand_kpt_net/franka_hand_kpt_resnet34.pt",
    wildcam_seed: Optional[int] = None,
) -> dict:
    """Demo 2: Full 6-DoF (X, Y, Z, Roll, Pitch, Yaw) zero-calib horizontal drawer opening (libero_goal Task 0)."""
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    out_dir.mkdir(parents=True, exist_ok=True)
    size = 512
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task = suite.get_task(0)  # open the middle drawer of the cabinet
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    raw.seed(42)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=size)
    if wildcam_seed is not None:
        from wiggle2click.envs.libero_env import WildCamConfig, WildCamWrapper
        wc = WildCamWrapper(adapter, WildCamConfig(azimuth_jitter_deg=18.0, elevation_jitter_deg=8.0, fov_jitter_deg=5.0, seed=wildcam_seed))
        wc.reset(init_state=suite.get_task_init_states(0)[0])
    else:
        adapter.reset(init_state=suite.get_task_init_states(0)[0])
    R0 = adapter._ee_rotmat().copy()

    def _drpy() -> np.ndarray:
        return np.rad2deg(Rotation.from_matrix(adapter._ee_rotmat() @ R0.T).as_euler("xyz", degrees=False))

    rec = MultiKptVideoRecorder(
        out_dir / f"rollout_6dof_drawer_{tracker_type}.mp4", size=size, fps=18,
        header=f"Wiggle2Click 6-DoF ({tracker_type.upper()}) + {model} | Open Middle Drawer",
    )
    tracker = _make_tracker_and_discover(
        adapter, tracker_type, num_kpts=3, dof=6, cotracker_ckpt=cotracker_ckpt,
        rec=rec, drpy_fn=_drpy, seed=1, hand_kpt_ckpt=hand_kpt_ckpt,
    )

    # 1. Zero-Calib 6-DoF Active Jacobian Probing (J in R^{12x6})
    rec.phase = "1. 6-DoF PROBING (dx,dy,dz,droll,dpitch,dyaw -> J in R^{12x6})"
    prober = ActiveJacobianProber(dof=6, config=ProbeConfig(delta_trans=0.025, delta_rot=np.deg2rad(12.0), method="central"))
    J6, state = prober.probe(adapter, tracker)

    # 2. Live Qwen3.5-9B Grounds the Middle Silver Drawer Handle in Clean View 1 & View 2!
    batch = adapter.read_cameras()
    state = tracker.update(batch)
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    t_vlm0 = time.time()

    p_v1 = (
        f"Robot task: \"{task.language}\"\n"
        "Look at the dark wooden 3-drawer cabinet on the left side of the table. It has 3 silver drawer handles "
        "(top, middle, bottom). Locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY the MIDDLE silver drawer handle.\n"
        "Output ONLY JSON: {\"handle_bbox_v1\": [x1, y1, x2, y2]}"
    )
    d1 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
        {"type": "text", "text": p_v1},
    ]}])

    p_v2 = (
        f"Robot task: \"{task.language}\"\n"
        "Look at the dark wooden 3-drawer cabinet facing us in this side camera view. It has 3 horizontal silver drawer handles "
        "(top, middle, bottom). Locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY the MIDDLE silver drawer handle.\n"
        "Output ONLY JSON: {\"handle_bbox_v2\": [x1, y1, x2, y2]}"
    )
    d2 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
        {"type": "text", "text": p_v2},
    ]}])
    vlm_s = round(time.time() - t_vlm0, 2)

    h1 = _bbox_center_px(d1["handle_bbox_v1"], size)
    h2 = _bbox_center_px(d2["handle_bbox_v2"], size)
    u_handle_4 = np.concatenate([h1, h2])

    # Collapse J6 translation columns to TCP midpoint (4x3)
    J_tcp = np.vstack([0.5 * (J6[0:2, :3] + J6[2:4, :3]), 0.5 * (J6[6:8, :3] + J6[8:10, :3])])
    epi = epipolar_consistency_check(J_tcp, u_handle_4 - state.tcp_pixels(), tau_epi=0.35)

    # 3. Clean, task-agnostic 3-point 6-DoF horizontal target (ZERO task-specific waypoints or hacks!):
    #    Constructed purely from Qwen's 2D handle center + probed J_tcp (4x3):
    #      - p_L*: 4 cm above handle (+Z), p_R*: 4 cm below handle (-Z), p_W*: 9 cm right (+Y pull-out side).
    cur_p0_x = float(state.pixels[0])
    cur_p1_x = float(state.pixels[2])
    sign_lr = 1.0 if cur_p0_x <= cur_p1_x else -1.0

    def _make_3pt_target(u_tcp_4: np.ndarray) -> np.ndarray:
        p0 = u_tcp_4 + (sign_lr * 0.04) * J_tcp[:, 2]
        p1 = u_tcp_4 - (sign_lr * 0.04) * J_tcp[:, 2]
        pW = u_tcp_4 + 0.09 * J_tcp[:, 1]
        return np.concatenate([p0[0:2], p1[0:2], pW[0:2], p0[2:4], p1[2:4], pW[2:4]])

    # Standard 2-step approach: standoff (+9 cm) -> grasp (-0.5 cm) -> pull (+19 cm)
    u_standoff_12 = _make_3pt_target(u_handle_4 + 0.09 * J_tcp[:, 1])
    u_grasp_12 = _make_3pt_target(u_handle_4 - 0.005 * J_tcp[:, 1])

    rec.target_pts_v1 = u_standoff_12[0:6].reshape(3, 2)
    rec.target_pts_v2 = u_standoff_12[6:12].reshape(3, 2)
    rec.phase = f"2. QWEN HANDLE GROUNDING (epi={epi.residual:.2f}) -> 3-PT 6-DoF TARGET"
    rec.add_frame(batch, state, _drpy(), repeat=24)

    # 4. Full 6-DoF Closed-Loop Visual Servoing!
    servo6 = WeightedBroydenServo(
        dof=6, prober=prober,
        config=BroydenServoConfig(
            alpha=0.55,
            max_step_trans=0.025,
            max_step_rot=np.deg2rad(12.0),
            pixel_tol=3.0,
            max_servo_steps=50,
            reprobe_residual_thresh=0.45,
            reprobe_streak_thresh=2,
            max_reprobes_per_cmd=2,
        ),
    )

    rec.phase = "3a. 6-DoF SERVO -> HORIZONTAL STANDOFF (~90deg ROLL)"
    J6, state, out1 = servo6.servo_to_target(adapter, tracker, J6, u_standoff_12, tcp_only=False)
    rpy_standoff = _drpy()

    rec.phase = "3b. 6-DoF SERVO -> SLIDE HORIZONTALLY ONTO HANDLE"
    rec.target_pts_v1 = u_grasp_12[0:6].reshape(3, 2)
    rec.target_pts_v2 = u_grasp_12[6:12].reshape(3, 2)
    J6, state, out2 = servo6.servo_to_target(adapter, tracker, J6, u_grasp_12, tcp_only=False)
    rpy_grasp = _drpy()

    b_pre = adapter.read_cameras()
    sep = np.full((size, 4, 3), 240, dtype=np.uint8)
    Image.fromarray(np.concatenate([
        rec._draw_kpts(b_pre.view1, state.pixels[:6].reshape(3, 2), u_grasp_12[0:6].reshape(3, 2), None, f"6-DoF PRE-GRASP (dRPY={rpy_grasp[0]:+.0f},{rpy_grasp[1]:+.0f},{rpy_grasp[2]:+.0f})", cur_vis=state.visibility[:6:2]),
        sep,
        rec._draw_kpts(b_pre.view2, state.pixels[6:12].reshape(3, 2), u_grasp_12[6:12].reshape(3, 2), None, "6-DoF PRE-GRASP V2", cur_vis=state.visibility[6:12:2]),
    ], axis=1)).save(out_dir / "step2_pregrasp_6dof.png")

    # 5. Clamp handle & pull drawer straight out along +Y (+20 cm) holding horizontal wrist fixed (tcp_only=True)!
    adapter.set_gripper("close")
    state = tracker.update(adapter.read_cameras())
    rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=8)

    rec.phase = "4. PULL MIDDLE DRAWER OPEN (LOCKED HORIZONTAL WRIST)!"
    J_tcp_pull = servo6._tcp_rows(J6, state.visibility)
    u_pull_4 = state.tcp_pixels() + 0.21 * J_tcp_pull[:, 1]
    rec.target_pts_v1 = u_pull_4[0:2].reshape(1, 2)
    rec.target_pts_v2 = u_pull_4[2:4].reshape(1, 2)
    J6, state, out3 = servo6.servo_to_target(adapter, tracker, J6, u_pull_4, tcp_only=True)
    success = adapter.is_success()

    # Read middle drawer joint opening distance for audit
    sim = adapter.sim
    drawer_open_cm = 0.0
    for j in range(sim.model.njnt):
        jname = sim.model.joint_id2name(j)
        if "middle" in jname and "cabinet" in jname:
            drawer_open_cm = round(abs(float(sim.data.qpos[sim.model.jnt_qposadr[j]])) * 100.0, 2)

    b_end = adapter.read_cameras()
    state = tracker.update(b_end)
    Image.fromarray(np.concatenate([
        rec._draw_kpts(b_end.view1, state.pixels[:6].reshape(3, 2), None, None, f"6-DoF FINAL ({'SUCCESS' if success else 'FAIL'}, open={drawer_open_cm}cm)", cur_vis=state.visibility[:6:2]),
        sep,
        rec._draw_kpts(b_end.view2, state.pixels[6:12].reshape(3, 2), None, None, "6-DoF FINAL V2", cur_vis=state.visibility[6:12:2]),
    ], axis=1)).save(out_dir / "step3_final_6dof.png")
    rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'} (drawer opened {drawer_open_cm}cm)"
    rec.add_frame(b_end, state, _drpy(), repeat=28)
    rec.close()
    adapter.close()

    res = {
        "demo": "6dof_rpy_open_middle_drawer",
        "tracker": tracker_type,
        "instruction": task.language,
        "success": success,
        "drawer_opened_cm": drawer_open_cm,
        "achieved_dRPY_standoff_deg": np.round(rpy_standoff, 1).tolist(),
        "achieved_dRPY_grasp_deg": np.round(rpy_grasp, 1).tolist(),
        "epipolar_residual": round(epi.residual, 3),
        "standoff_steps": out1.steps_taken,
        "standoff_reprobes": out1.reprobe_count,
        "standoff_px_err": round(out1.final_pixel_error, 2),
        "vlm_time_s": vlm_s,
        "qwen_v1": d1,
        "qwen_v2": d2,
        "video_path": str(out_dir / f"rollout_6dof_drawer_{tracker_type}.mp4"),
    }
    (out_dir / f"result_6dof_{tracker_type}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["4dof_yaw", "6dof_drawer"], required=True)
    parser.add_argument("--tracker", choices=["hand_kpt_net", "cotracker3", "noisy_gt"], default="hand_kpt_net")
    parser.add_argument("--cotracker-ckpt", default="/DATA/wxn/checkpoints/cotracker3/scaled_online.pth")
    parser.add_argument("--hand-kpt-ckpt", default="/DATA/wxn/checkpoints/hand_kpt_net/franka_hand_kpt_resnet34.pt")
    parser.add_argument("--base-url", default="http://127.0.0.1:18020/v1")
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--yaw-deg", type=float, default=55.0)
    parser.add_argument("--wildcam-seed", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs/rpy_demos_handkpt")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / args.mode
    if args.mode == "4dof_yaw":
        res = run_demo_4dof_yaw(
            args.base_url, args.model, out_dir,
            rot_yaw_deg=args.yaw_deg,
            tracker_type=args.tracker,
            cotracker_ckpt=args.cotracker_ckpt,
            hand_kpt_ckpt=args.hand_kpt_ckpt,
        )
    else:
        res = run_demo_6dof_drawer(
            args.base_url, args.model, out_dir,
            tracker_type=args.tracker,
            cotracker_ckpt=args.cotracker_ckpt,
            hand_kpt_ckpt=args.hand_kpt_ckpt,
            wildcam_seed=args.wildcam_seed,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
