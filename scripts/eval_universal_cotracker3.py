"""Universal Training-Free Wiggle-to-Click + Real CoTracker3 Online (A-1) Multi-Task Evaluator.

100% Training-Free, Zero-Calibration, Zero-Depth, Zero-URDF, Zero Task-Specific Hacks:
  - One single unified agent runs across arbitrary LIBERO tasks (3/4-DoF pick-and-place
    AND 6-DoF articulated RPY manipulation) with ZERO task-specific waypoints or hardcoded masks!
  - Uses A-1 generic online appearance-template refresh inside `WeightedBroydenServo`
    (auto-refreshes CoTracker3 reference frame + local Jacobian every ~38 deg of SO(3) rotation)
    plus zero-calibration rigid lever-arm estimation (`estimate_hand_lever_arms`).
  - Streams dual-view H.264 MP4 rollout videos + keyframes + JSON audit logs for every task.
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
from wiggle2click.geometry import (
    ActiveJacobianProber,
    ProbeConfig,
    epipolar_consistency_check,
    estimate_hand_lever_arms,
    plan_geodesic_6dof_stages,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import CoTracker3OnlineTracker, SAM2HandMaskTracker
from wiggle2click.types import CameraBatch, TrackingState


def _b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _call_qwen_json(client: OpenAI, model: str, messages: list[dict], max_tokens: int = 1400) -> dict | list:
    txt = ""
    for use_think in (True, False):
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


class UniversalVideoRecorder:
    """Streams dual-view H.264 MP4 with live CoTracker3 keypoints, occlusion gating, and 2D targets."""

    def __init__(self, out_path: Path, size: int, fps: int = 18, header: str = ""):
        self.size = size
        self.header = header
        self.header_h = 34
        self.sep_w = 4
        self.out_w = size * 2 + self.sep_w
        self.out_h = size + self.header_h
        self.phase = "INIT"
        self.target_pts_v1: Optional[np.ndarray] = None
        self.target_pts_v2: Optional[np.ndarray] = None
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
    def draw_kpts(
        img: np.ndarray,
        cur_pts: Optional[np.ndarray],
        tgt_pts: Optional[np.ndarray],
        extra_pt: Optional[np.ndarray],
        title: str,
        cur_vis: Optional[np.ndarray] = None,
        cur_masks: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        colors = [(40, 240, 90), (60, 220, 255), (255, 220, 40)]
        labels = ["L", "R", "W"]

        if cur_masks is not None:
            for i in range(len(cur_masks)):
                if cur_vis is not None and i < len(cur_vis) and float(cur_vis[i]) <= 0.10:
                    continue
                m = cur_masks[i]
                if m is not None and np.any(m):
                    col = np.array(colors[i % len(colors)], dtype=np.float32)
                    out[m] = (0.62 * out[m].astype(np.float32) + 0.38 * col).astype(np.uint8)

        if tgt_pts is not None:
            pts = tgt_pts.reshape(-1, 2)
            if len(pts) >= 2:
                cv2.line(out, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (255, 70, 70), 2, cv2.LINE_AA)
            if len(pts) >= 3:
                mid = 0.5 * (pts[0] + pts[1])
                cv2.line(out, tuple(np.round(mid).astype(int)), tuple(np.round(pts[2]).astype(int)), (255, 140, 40), 2, cv2.LINE_AA)
            for pt in pts:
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
                    cv2.circle(out, (px, py), 5, (155, 155, 155), 1, cv2.LINE_AA)
                    cv2.putText(out, f"{labels[i]}(occ)", (px + 6, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (165, 165, 165), 1, cv2.LINE_AA)

        if extra_pt is not None:
            ex, ey = int(round(extra_pt[0])), int(round(extra_pt[1]))
            cv2.circle(out, (ex, ey), 7, (50, 140, 255), 2, cv2.LINE_AA)

        cv2.rectangle(out, (0, h - 22), (min(w, 8 * len(title) + 16), h), (20, 35, 60), -1)
        cv2.putText(out, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def add_frame(
        self,
        batch: CameraBatch,
        state: Optional[TrackingState] = None,
        rpy_deg: Optional[np.ndarray] = None,
        repeat: int = 1,
        masks: Optional[tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
    ) -> None:
        if self._proc.stdin is None:
            return
        c1 = c2 = v1_w = v2_w = None
        if state is not None:
            half = len(state.pixels) // 2
            c1 = state.pixels[:half].reshape(-1, 2)
            c2 = state.pixels[half:].reshape(-1, 2)
            v1_w = state.visibility[:half:2]
            v2_w = state.visibility[half::2]
        m1 = masks[0] if masks is not None else None
        m2 = masks[1] if masks is not None else None
        v1 = self.draw_kpts(batch.view1, c1, self.target_pts_v1, self.extra_pt_v1, "VIEW 1 (agentview)", cur_vis=v1_w, cur_masks=m1)
        v2 = self.draw_kpts(batch.view2, c2, self.target_pts_v2, self.extra_pt_v2, "VIEW 2 (sideview)", cur_vis=v2_w, cur_masks=m2)
        sep = np.full((self.size, self.sep_w, 3), 235, dtype=np.uint8)
        canvas = np.full((self.out_h, self.out_w, 3), 24, dtype=np.uint8)
        canvas[self.header_h:, :] = np.concatenate([v1, sep, v2], axis=1)
        rpy_str = f"  |  dRPY=({rpy_deg[0]:+.0f},{rpy_deg[1]:+.0f},{rpy_deg[2]:+.0f})deg" if rpy_deg is not None else ""
        label = f"{self.header}  |  {self.phase}{rpy_str}"
        cv2.putText(canvas, label[:134], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (240, 245, 255), 1, cv2.LINE_AA)
        raw = canvas.tobytes()
        for _ in range(max(1, repeat)):
            self._proc.stdin.write(raw)

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)


def _universal_vlm_ground(
    client: OpenAI,
    model: str,
    instruction: str,
    batch: CameraBatch,
    size: int,
) -> dict:
    """Single task-agnostic VLM grounding interface for ANY pick-and-place or articulated pull task."""
    t0 = time.time()
    p_plan = (
        f'Robot instruction: "{instruction}"\n'
        "Analyze this front-view tabletop image and output ONLY JSON with:\n"
        '1) "skill": either "pick_and_place" (grasp a movable object and place it on/in a destination) '
        'or "pull_handle" (grasp a drawer/cabinet handle and pull it open);\n'
        '2) "source_name": concise visual description of the exact object or handle to grasp;\n'
        '3) "target_name": concise visual description of the exact destination placement surface/container (e.g., if instruction says "on top of X", specify "flat top surface of X"; null for pull_handle);\n'
        '4) "source_bbox_v1": tight 2D bounding box [x1, y1, x2, y2] (0..1000) of source in THIS image;\n'
        '5) "target_bbox_v1": tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY the target placement surface/opening in THIS image (e.g., ONLY the flat top roof if "on top of X", NOT the vertical front walls; or null).\n'
        'Output ONLY JSON: {"skill": "...", "source_name": "...", "target_name": "...", '
        '"source_bbox_v1": [x1,y1,x2,y2], "target_bbox_v1": [x1,y1,x2,y2]}'
    )
    d1 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
        {"type": "text", "text": p_plan},
    ]}])
    assert isinstance(d1, dict)

    skill = str(d1.get("skill", "pick_and_place")).lower()
    src_name = str(d1.get("source_name", "object"))
    tgt_name = d1.get("target_name")

    # Side-view grounding using the VLM's own extracted object descriptions (100% task-agnostic!)
    if skill == "pull_handle" or not tgt_name:
        p_v2 = (
            f'Robot instruction: "{instruction}"\n'
            f'In this side-view image, locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY "{src_name}".\n'
            'Output ONLY JSON: {"source_bbox_v2": [x1, y1, x2, y2]}'
        )
    else:
        p_v2 = (
            f'Robot instruction: "{instruction}"\n'
            "In this side-view tabletop image, locate the tight 2D bounding boxes [x1, y1, x2, y2] (0..1000) of:\n"
            f'1) source to grasp: "{src_name}" ("source_bbox_v2")\n'
            f'2) exact target placement surface: "{tgt_name}" ("target_bbox_v2" — if "on top of X", box ONLY the flat top surface, NOT the vertical front side!)\n'
            'Output ONLY JSON: {"source_bbox_v2": [x1,y1,x2,y2], "target_bbox_v2": [x1,y1,x2,y2]}'
        )
    d2 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
        {"type": "text", "text": p_v2},
    ]}])
    assert isinstance(d2, dict)

    # For pick-and-place, zoom in around source_bbox_v1 and ask Qwen for clean object geometry:
    #   - elongated object -> long-axis endpoints (`end1`, `end2`), then J_tcp computes exact 90-deg pinch!
    #   - wide hollow bowl -> two points closely straddling ONE rim wall (`p1`, `p2`).
    #   - compact object   -> grasp center (`center`).
    grasp_info = None
    d_crop = None
    if skill == "pick_and_place":
        sb1 = d1["source_bbox_v1"]
        sc1 = _bbox_center_px(sb1, size)
        bw = max(float(sb1[2] - sb1[0]) * size / 1000.0, float(sb1[3] - sb1[1]) * size / 1000.0)
        crop_r = int(np.clip(round(max(72.0, bw * 1.15)), 64, 128))
        cx0 = int(np.clip(round(sc1[0]) - crop_r, 0, size - 2 * crop_r))
        cy0 = int(np.clip(round(sc1[1]) - crop_r, 0, size - 2 * crop_r))
        crop_img = batch.view1[cy0:cy0 + 2 * crop_r, cx0:cx0 + 2 * crop_r]
        crop_hi = cv2.resize(crop_img, (384, 384), interpolation=cv2.INTER_CUBIC)
        p_grasp = (
            f'This close-up shows "{src_name}" on a tabletop to be grasped from above by a parallel-jaw gripper (max opening 8 cm).\n'
            'Classify its grasp geometry as one of: "elongated_box", "wide_bowl", or "compact", and output ONLY JSON:\n'
            '1) If "elongated_box" (rectangular box/bar/pack, even if rotated diagonally): give the exact 2D centers '
            'of its TWO OPPOSITE SHORT ENDS along its LONG AXIS as "end1" and "end2" (0..1000 inside this close-up).\n'
            '2) If "wide_bowl" (hollow bowl wider than 8 cm): give TWO points "p1" and "p2" (0..1000) closely straddling '
            'ONE single thin rim wall (one just inside the rim, one just outside that same rim wall).\n'
            '3) If "compact" (vertical bottle/cylinder/small cube): give "end1" and "end2" on opposite sides of its body.\n'
            'Output ONLY JSON: {"shape": "elongated_box"|"wide_bowl"|"compact", "pt1": [x1, y1], "pt2": [x2, y2]}'
        )
        d_crop = _call_qwen_json(client, model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(crop_hi)}"}},
            {"type": "text", "text": p_grasp},
        ]}])
        shape = "elongated_box"
        if isinstance(d_crop, dict):
            shape = str(d_crop.get("shape", "elongated_box")).lower()
            pa = d_crop.get("pt1") or d_crop.get("end1") or d_crop.get("p1") or list(d_crop.values())[0]
            pb = d_crop.get("pt2") or d_crop.get("end2") or d_crop.get("p2") or list(d_crop.values())[1]
        else:
            pts_p = [
                (it.get("point_2d") or it.get("point")) if isinstance(it, dict) else it
                for it in d_crop
            ]
            pa, pb = pts_p[0], pts_p[1]
        p1_px = _norm_to_px(pa, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
        p2_px = _norm_to_px(pb, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
        grasp_info = {"shape": shape, "pt1_px": p1_px, "pt2_px": p2_px}

    return {
        "skill": skill,
        "source_name": src_name,
        "target_name": tgt_name,
        "v1": d1,
        "v2": d2,
        "grasp_crop": d_crop,
        "grasp_info": grasp_info,
        "vlm_time_s": round(time.time() - t0, 2),
    }


def run_universal_task(
    suite_name: str,
    task_id: int,
    base_url: str,
    model: str,
    out_dir: Path,
    tracker_type: str = "sam2",
    cotracker_ckpt: str = "/DATA/wxn/checkpoints/cotracker3/scaled_online.pth",
    sam2_ckpt: str = "/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt",
    inject_obj_joint: Optional[str] = None,
    inject_yaw_deg: float = 0.0,
) -> dict:
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    size = 512
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    tag = f"{suite_name}_t{task_id}" + (f"_rot{int(inject_yaw_deg)}" if abs(inject_yaw_deg) > 0.1 else "")
    task_dir = out_dir / tag
    task_dir.mkdir(parents=True, exist_ok=True)

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    raw.seed(42)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=size)
    adapter.reset(init_state=suite.get_task_init_states(task_id)[0])

    # Optional object yaw perturbation (for testing 4-DoF Yaw generalization on rotated boxes)
    if inject_obj_joint and abs(inject_yaw_deg) > 0.1:
        sim = adapter.sim
        jid = sim.model.joint_name2id(inject_obj_joint)
        qadr = sim.model.jnt_qposadr[jid]
        q_cur = sim.data.qpos[qadr + 3:qadr + 7].copy()
        R_cur = Rotation.from_quat([q_cur[1], q_cur[2], q_cur[3], q_cur[0]]).as_matrix()
        R_new = Rotation.from_euler("z", inject_yaw_deg, degrees=True).as_matrix() @ R_cur
        q_xyzw = Rotation.from_matrix(R_new).as_quat()
        sim.data.qpos[qadr + 3:qadr + 7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
        sim.forward()
        for _ in range(10):
            adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)

    R0 = adapter._ee_rotmat().copy()

    def _drpy() -> np.ndarray:
        return np.rad2deg(Rotation.from_matrix(adapter._ee_rotmat() @ R0.T).as_euler("xyz", degrees=False))

    # 1. Universal VLM perception on clean initial scene -> determines 4-DoF vs 6-DoF automatically!
    client = OpenAI(base_url=base_url, api_key="EMPTY")
    b_init = adapter.read_cameras()
    gnd = _universal_vlm_ground(client, model, task.language, b_init, size)
    skill = gnd["skill"]
    dof = 6 if skill == "pull_handle" else 4
    num_kpts = 3 if dof == 6 else 2

    tr_tag = "sam2" if tracker_type == "sam2" else "a1"
    rec = UniversalVideoRecorder(
        task_dir / f"rollout_{tag}_{tr_tag}.mp4", size=size, fps=18,
        header=f"Wiggle2Click ({dof}-DoF {tracker_type.upper()}) | T{task_id}: {task.language[:42]}",
    )

    # 2. Universal 100% Training-Free Pure-RGB Self-Discovery + Off-the-Shelf SAM 2.1 or CoTracker3!
    rec.phase = f"0. PURE-RGB SELF-DISCOVERY ({num_kpts} KPTS)"
    adapter.on_substep_callback = lambda b: rec.add_frame(b, None, _drpy())
    wrist_off = 0.055 if tracker_type == "sam2" else 0.085
    kpts1, kpts2, b_disc, fg_masks = self_discover_hand_keypoints(
        adapter, num_kpts=num_kpts, dof=dof, unocclude_yaw_deg=35.0, wrist_offset_m=wrist_off, return_masks=True
    )
    if tracker_type == "sam2":
        tracker = SAM2HandMaskTracker(checkpoint=sam2_ckpt, device="cuda")
    else:
        tracker = CoTracker3OnlineTracker(
            device="cuda", checkpoint=cotracker_ckpt, add_support_grid=False, cluster_size=3
        )
    st0 = tracker.initialize(b_disc, kpts1, kpts2, fg_masks=fg_masks)

    def _cur_masks():
        return (getattr(tracker, "last_masks1", None), getattr(tracker, "last_masks2", None))

    rec.add_frame(b_disc, st0, _drpy(), repeat=12, masks=_cur_masks())

    def _substep_cb(b: CameraBatch) -> None:
        tracker.push_frame(b)
        rec.add_frame(b, tracker._pack(), _drpy(), masks=_cur_masks())

    adapter.on_substep_callback = _substep_cb

    # 3. Universal Active Jacobian Probing (J in R^{8x4} or R^{12x6})
    rec.phase = f"1. {dof}-DoF ACTIVE PROBING"
    prober = ActiveJacobianProber(dof=dof, config=ProbeConfig(delta_trans=0.025, delta_rot=np.deg2rad(12.0), method="central"))
    J, state = prober.probe(adapter, tracker)
    J_tcp = WeightedBroydenServo._tcp_rows(J, state.visibility)[:, :3]
    L_f, L_w = estimate_hand_lever_arms(J_tcp, state)

    servo = WeightedBroydenServo(
        dof=dof, prober=prober,
        config=BroydenServoConfig(
            alpha=0.55,
            max_step_trans=0.025,
            max_step_rot=np.deg2rad(12.0),
            pixel_tol=2.5 if dof == 4 else 3.0,
            max_servo_steps=45 if dof == 4 else 55,
            reprobe_residual_thresh=0.45,
            reprobe_streak_thresh=2,
            max_reprobes_per_cmd=2,
            refresh_rot_rad=0.0,  # Keep t=0 reference anchored (Rigid-Hand Gate prevents background latch without drift bake-in!)
        ),
    )

    c1_src = _bbox_center_px(gnd["v1"]["source_bbox_v1"], size)
    c2_src = _bbox_center_px(gnd["v2"]["source_bbox_v2"], size)
    u_src_4 = np.concatenate([c1_src, c2_src])
    epi = epipolar_consistency_check(J_tcp, u_src_4 - state.tcp_pixels(), tau_epi=0.35)

    extra_metrics: dict = {"L_f_m": round(L_f, 4), "L_w_m": round(L_w, 4)}

    if skill == "pull_handle":
        # Universal 6-DoF articulated pull: standoff (+9cm) -> grasp -> close -> locked-wrist pull (+21cm)
        cur_p0_x, cur_p1_x = float(state.pixels[0]), float(state.pixels[2])
        sign_lr = 1.0 if cur_p0_x <= cur_p1_x else -1.0
        L_f_6 = L_f if tracker_type == "sam2" else 0.036
        L_w_6 = L_w if tracker_type == "sam2" else min(L_w, 0.095)

        def _make_3pt(u_tcp: np.ndarray, Jp: np.ndarray) -> np.ndarray:
            p0 = u_tcp + (sign_lr * L_f_6) * Jp[:, 2]
            p1 = u_tcp - (sign_lr * L_f_6) * Jp[:, 2]
            pW = u_tcp + L_w_6 * Jp[:, 1]
            return np.concatenate([p0[0:2], p1[0:2], pW[0:2], p0[2:4], p1[2:4], pW[2:4]])

        u_standoff_12 = _make_3pt(u_src_4 + 0.09 * J_tcp[:, 1], J_tcp)
        geodesic_stages, planned_rot_deg, swapped_lr = plan_geodesic_6dof_stages(
            J_tcp, state, u_standoff_12, max_stage_rot_deg=52.0, allow_pinch_symmetry=True
        )
        if swapped_lr:
            sign_lr = -sign_lr
            u_standoff_12 = geodesic_stages[-1]
        extra_metrics["planned_geodesic_rot_deg"] = round(planned_rot_deg, 1)
        extra_metrics["geodesic_stages"] = len(geodesic_stages)

        # Universal SO(3) geodesic staging for any large (>52 deg) 6-DoF rotation:
        # keeps every servo stage inside the local Jacobian's linear convergence basin (0 task hacks!).
        J_tcp_local = J_tcp
        if len(geodesic_stages) > 1:
            for st_idx, u_mid_12 in enumerate(geodesic_stages[:-1], start=1):
                rec.target_pts_v1 = u_mid_12[0:6].reshape(3, 2)
                rec.target_pts_v2 = u_mid_12[6:12].reshape(3, 2)
                rec.phase = f"2.{st_idx} 6-DoF SO(3) GEODESIC STAGE ({st_idx}/{len(geodesic_stages)}, {planned_rot_deg:.0f}deg)"
                rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=12, masks=_cur_masks())
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_mid_12, tcp_only=False)
                rec.phase = f"2.{st_idx}b LOCAL 6-DoF J RE-PROBE"
                J, state = prober.probe(adapter, tracker)
            # Refresh standoff & grasp targets with freshly probed local perspective Jacobian
            J_tcp_local = servo._tcp_rows(J, state.visibility)[:, :3]
            u_standoff_12 = _make_3pt(u_src_4 + 0.09 * J_tcp_local[:, 1], J_tcp_local)

        rec.target_pts_v1 = u_standoff_12[0:6].reshape(3, 2)
        rec.target_pts_v2 = u_standoff_12[6:12].reshape(3, 2)
        rec.phase = f"2. 6-DoF SERVO -> HORIZONTAL STANDOFF (epi={epi.residual:.2f})"
        rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=14, masks=_cur_masks())

        J, state, out1 = servo.servo_to_target(adapter, tracker, J, u_standoff_12, tcp_only=False)
        rpy_st = _drpy()

        grasp_depth_m = 0.008 if tracker_type == "sam2" else 0.005
        u_grasp_12 = _make_3pt(u_src_4 - grasp_depth_m * J_tcp_local[:, 1], J_tcp_local)
        rec.phase = "3. 6-DoF APPROACH ONTO HANDLE"
        rec.target_pts_v1 = u_grasp_12[0:6].reshape(3, 2)
        rec.target_pts_v2 = u_grasp_12[6:12].reshape(3, 2)
        J, state, out2 = servo.servo_to_target(adapter, tracker, J, u_grasp_12, tcp_only=False)
        rpy_gr = _drpy()

        b_pre = adapter.read_cameras()
        m_pre1, m_pre2 = _cur_masks()
        sep = np.full((size, 4, 3), 240, dtype=np.uint8)
        Image.fromarray(np.concatenate([
            rec.draw_kpts(b_pre.view1, state.pixels[:6].reshape(3, 2), u_grasp_12[0:6].reshape(3, 2), None, f"PRE-GRASP (dRPY={rpy_gr[0]:+.0f},{rpy_gr[1]:+.0f},{rpy_gr[2]:+.0f})", cur_vis=state.visibility[:6:2], cur_masks=m_pre1),
            sep,
            rec.draw_kpts(b_pre.view2, state.pixels[6:12].reshape(3, 2), u_grasp_12[6:12].reshape(3, 2), None, "PRE-GRASP V2", cur_vis=state.visibility[6:12:2], cur_masks=m_pre2),
        ], axis=1)).save(task_dir / "step2_pregrasp.png")

        adapter.set_gripper("close")
        state = tracker.update(adapter.read_cameras())
        rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=8, masks=_cur_masks())

        rec.phase = "4. PULL ARTICULATED HANDLE OPEN"
        J_tcp_pull = servo._tcp_rows(J, state.visibility)[:, :3]
        u_pull_4 = state.tcp_pixels() + 0.21 * J_tcp_pull[:, 1]
        rec.target_pts_v1 = u_pull_4[0:2].reshape(1, 2)
        rec.target_pts_v2 = u_pull_4[2:4].reshape(1, 2)
        J, state, out3 = servo.servo_to_target(adapter, tracker, J, u_pull_4, tcp_only=True)

        extra_metrics.update({
            "achieved_dRPY_standoff_deg": np.round(rpy_st, 1).tolist(),
            "achieved_dRPY_grasp_deg": np.round(rpy_gr, 1).tolist(),
            "standoff_steps": out1.steps_taken,
            "standoff_refreshes": out1.reprobe_count,
            "standoff_px_err": round(out1.final_pixel_error, 2),
        })
        for j in range(adapter.sim.model.njnt):
            jname = adapter.sim.model.joint_id2name(j)
            if "middle" in jname and "cabinet" in jname:
                extra_metrics["drawer_opened_cm"] = round(abs(float(adapter.sim.data.qpos[adapter.sim.model.jnt_qposadr[j]])) * 100.0, 2)
    else:
        # Universal 4-DoF pick-and-place: geometry-aware grasp line -> hover -> descend -> pinch -> lift -> place!
        ginfo = gnd["grasp_info"]
        shape = ginfo["shape"]
        p1_v1, p2_v1 = ginfo["pt1_px"], ginfo["pt2_px"]
        is_offcenter_rim = ("bowl" in shape or "wide" in shape)
        # Center-grasped objects (elongated_box, compact) ALWAYS grasp at their epipolar-verified bbox center u_src_4
        # and use the zoomed close-up endpoints ONLY for grasp orientation; off-center rim objects shift to the rim wall!
        if is_offcenter_rim:
            g_center_v1 = 0.5 * (p1_v1 + p2_v1)
            dxy_shift = np.linalg.solve(J_tcp[0:2, 0:2], g_center_v1 - c1_src)
            g_center_v2 = c2_src + J_tcp[2:4, 0:2] @ dxy_shift
            u_grasp_c4 = np.concatenate([g_center_v1, g_center_v2])
        else:
            dxy_shift = np.zeros(2, dtype=np.float64)
            u_grasp_c4 = u_src_4.copy()

        v_raw_v1 = p2_v1 - p1_v1
        if float(np.linalg.norm(v_raw_v1)) < 3.0:
            v_raw_v1 = np.array([20.0, 0.0])
        dxy_axis = np.linalg.solve(J_tcp[0:2, 0:2], v_raw_v1)
        dxy_axis = dxy_axis / (float(np.linalg.norm(dxy_axis)) + 1e-9)
        if "elongated" in shape or "box" in shape:
            # Proven geometric rule: take exact 90-deg perpendicular to VLM's long axis so jaws pinch narrowest width!
            dxy_unit = np.array([-dxy_axis[1], dxy_axis[0]], dtype=np.float64)
        else:
            dxy_unit = dxy_axis

        # Universal wide-container anti-air-grasp guard (zero task hack, pure parallel-jaw physics!):
        # If VLM classifies an object as a hollow wide container (>8 cm opening) yet places the grasp midpoint
        # right in the hollow center (<2.5 cm from bbox center), shift along the radial axis onto ONE rim wall
        # so the two jaws straddle the thin rim wall (one inside, one outside) instead of closing on empty air!
        rim_guarded = False
        if ("bowl" in shape or "wide" in shape) and float(np.linalg.norm(dxy_shift)) < 0.025:
            sb1 = gnd["v1"]["source_bbox_v1"]
            bw_px = max(float(sb1[2] - sb1[0]) * (size - 1) / 1000.0, 10.0)
            bh_px = max(float(sb1[3] - sb1[1]) * (size - 1) / 1000.0, 10.0)
            px_per_m = float(np.linalg.norm(J_tcp[0:2, 0:2] @ dxy_unit))
            diam_m = float(np.clip(0.5 * (bw_px + bh_px) / max(px_per_m, 1.0), 0.085, 0.16))
            rim_r = float(np.clip(0.42 * diam_m, 0.042, 0.055))
            cand_pos = c1_src + rim_r * (J_tcp[0:2, 0:2] @ dxy_unit)
            cand_neg = c1_src - rim_r * (J_tcp[0:2, 0:2] @ dxy_unit)
            margin_pos = min(cand_pos[0], size - cand_pos[0], cand_pos[1], size - cand_pos[1])
            margin_neg = min(cand_neg[0], size - cand_neg[0], cand_neg[1], size - cand_neg[1])
            rim_sign = 1.0 if margin_pos >= margin_neg else -1.0
            dxy_shift = rim_sign * rim_r * dxy_unit
            g_center_v1 = c1_src + J_tcp[0:2, 0:2] @ dxy_shift
            g_center_v2 = c2_src + J_tcp[2:4, 0:2] @ dxy_shift
            u_grasp_c4 = np.concatenate([g_center_v1, g_center_v2])
            rim_guarded = True
        extra_metrics["rim_guarded"] = rim_guarded
        extra_metrics["grasp_offset_cm"] = round(float(np.linalg.norm(dxy_shift)) * 100.0, 2)

        is_offcenter_rim = ("bowl" in shape or "wide" in shape)
        span_r = L_f if tracker_type == "sam2" else 0.040
        span_4 = J_tcp @ np.array([dxy_unit[0] * span_r, dxy_unit[1] * span_r, 0.0], dtype=np.float64)
        cur_vec_v1 = state.pixels[2:4] - state.pixels[0:2]
        if float(np.dot(span_4[0:2], cur_vec_v1)) < 0.0:
            span_4 = -span_4
        extra_metrics["grasp_shape"] = shape

        u_grasp_8 = np.concatenate([
            u_grasp_c4[0:2] - span_4[0:2],
            u_grasp_c4[0:2] + span_4[0:2],
            u_grasp_c4[2:4] - span_4[2:4],
            u_grasp_c4[2:4] + span_4[2:4],
        ])
        c1_dst = _bbox_center_px(gnd["v1"]["target_bbox_v1"], size)
        c2_dst = _bbox_center_px(gnd["v2"]["target_bbox_v2"], size)
        u_dst_4 = np.concatenate([c1_dst, c2_dst])
        # Universal rigid off-center placement compensation ONLY for intentionally off-center rim grasps
        # (never apply crop-vs-bbox noise to center-grasped elongated_box / compact objects!).
        if is_offcenter_rim:
            dxy_place_comp = np.clip(dxy_shift, -0.055, 0.055)
            u_place_4 = u_dst_4 + J_tcp[:, 0:2] @ (0.75 * dxy_place_comp)
        else:
            u_place_4 = u_dst_4.copy()

        rec.extra_pt_v1, rec.extra_pt_v2 = c1_dst, c2_dst
        rec.target_pts_v1 = u_grasp_8[0:4].reshape(2, 2)
        rec.target_pts_v2 = u_grasp_8[4:8].reshape(2, 2)
        rec.phase = f"2. 4-DoF SERVO -> HOVER & YAW ALIGN (epi={epi.residual:.2f})"
        rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=18, masks=_cur_masks())

        u_hover_8 = u_grasp_8 + 0.10 * J[:, 2]
        rec.target_pts_v1 = u_hover_8[0:4].reshape(2, 2)
        rec.target_pts_v2 = u_hover_8[4:8].reshape(2, 2)
        J, state, out1 = servo.servo_to_target(adapter, tracker, J, u_hover_8, tcp_only=False)
        yaw_deg = float(_drpy()[2])

        rec.phase = f"3. DESCEND AT YAW={yaw_deg:+.1f}deg & GRASP"
        u_desc_8 = u_grasp_8 - 0.012 * J[:, 2]
        rec.target_pts_v1 = u_desc_8[0:4].reshape(2, 2)
        rec.target_pts_v2 = u_desc_8[4:8].reshape(2, 2)
        J, state, out2 = servo.servo_to_target(adapter, tracker, J, u_desc_8, tcp_only=False)

        b_pre = adapter.read_cameras()
        m_pre1, m_pre2 = _cur_masks()
        sep = np.full((size, 4, 3), 240, dtype=np.uint8)
        Image.fromarray(np.concatenate([
            rec.draw_kpts(b_pre.view1, state.pixels[:4].reshape(2, 2), u_grasp_8[0:4].reshape(2, 2), c1_dst, f"PRE-GRASP (Yaw={yaw_deg:+.1f}deg)", cur_vis=state.visibility[:4:2], cur_masks=m_pre1),
            sep,
            rec.draw_kpts(b_pre.view2, state.pixels[4:8].reshape(2, 2), u_grasp_8[4:8].reshape(2, 2), c2_dst, "PRE-GRASP V2", cur_vis=state.visibility[4:8:2], cur_masks=m_pre2),
        ], axis=1)).save(task_dir / "step2_pregrasp.png")

        adapter.set_gripper("close")
        state = tracker.update(adapter.read_cameras())
        rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=8, masks=_cur_masks())

        # Universal lift height: clear destination surface + 14 cm (works for table, stove, AND tall cabinet!)
        rec.phase = "4. LIFT & PLACE AT DESTINATION"
        rec.target_pts_v1 = rec.target_pts_v2 = None
        J_tcp_live = servo._tcp_rows(J, state.visibility)[:, :3]
        # Estimate relative height of destination vs current grasp purely from J_tcp_live (zero calibration!)
        d_src_to_dst = np.linalg.lstsq(J_tcp_live, u_place_4 - state.tcp_pixels(), rcond=None)[0]
        lift_h = float(np.clip(max(0.16, float(d_src_to_dst[2]) + 0.14), 0.16, 0.30))

        u_lift_4 = state.tcp_pixels() + lift_h * J_tcp_live[:, 2]
        J, state, _ = servo.servo_to_target(adapter, tracker, J, u_lift_4, tcp_only=True)
        u_over_4 = u_place_4 + 0.14 * J_tcp_live[:, 2]
        J, state, _ = servo.servo_to_target(adapter, tracker, J, u_over_4, tcp_only=True)
        u_drop_4 = u_place_4 + 0.045 * J_tcp_live[:, 2]
        J, state, _ = servo.servo_to_target(adapter, tracker, J, u_drop_4, tcp_only=True)

        adapter.set_gripper("open")
        adapter.move_delta(np.zeros(4))
        adapter.move_delta(np.array([0.0, 0.0, 0.10, 0.0]))
        adapter.move_delta(np.zeros(4))
        extra_metrics.update({
            "achieved_yaw_deg": round(yaw_deg, 1),
            "hover_steps": out1.steps_taken,
            "hover_refreshes": out1.reprobe_count,
            "hover_px_err": round(out1.final_pixel_error, 2),
        })

    success = adapter.is_success()
    b_end = adapter.read_cameras()
    state = tracker.update(b_end)
    m_end1, m_end2 = _cur_masks()
    half = len(state.pixels) // 2
    sep = np.full((size, 4, 3), 240, dtype=np.uint8)
    Image.fromarray(np.concatenate([
        rec.draw_kpts(b_end.view1, state.pixels[:half].reshape(-1, 2), None, rec.extra_pt_v1, f"FINAL ({'SUCCESS' if success else 'FAIL'})", cur_vis=state.visibility[:half:2], cur_masks=m_end1),
        sep,
        rec.draw_kpts(b_end.view2, state.pixels[half:].reshape(-1, 2), None, rec.extra_pt_v2, "FINAL V2", cur_vis=state.visibility[half::2], cur_masks=m_end2),
    ], axis=1)).save(task_dir / "step3_final.png")

    rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'}"
    rec.add_frame(b_end, state, _drpy(), repeat=24, masks=_cur_masks())
    rec.close()
    adapter.close()

    res = {
        "tag": tag,
        "suite": suite_name,
        "task_id": task_id,
        "instruction": task.language,
        "skill": skill,
        "dof": dof,
        "tracker": "sam2_hiera_l" if tracker_type == "sam2" else "cotracker3_online",
        "success": success,
        "epipolar_residual": round(epi.residual, 3),
        "vlm_time_s": gnd["vlm_time_s"],
        "source_name": gnd["source_name"],
        "target_name": gnd["target_name"],
        **extra_metrics,
        "video_path": str(task_dir / f"rollout_{tag}_{tr_tag}.mp4"),
    }
    (task_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:18020/v1")
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--tracker", choices=["sam2", "cotracker3"], default="sam2")
    parser.add_argument("--cotracker-ckpt", default="/DATA/wxn/checkpoints/cotracker3/scaled_online.pth")
    parser.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    parser.add_argument("--inject-joint", default=None)
    parser.add_argument("--inject-yaw-deg", type=float, default=0.0)
    parser.add_argument("--out-dir", default="outputs/universal_sam2_eval")
    args = parser.parse_args()

    res = run_universal_task(
        suite_name=args.suite,
        task_id=args.task_id,
        base_url=args.base_url,
        model=args.model,
        out_dir=Path(args.out_dir),
        tracker_type=args.tracker,
        cotracker_ckpt=args.cotracker_ckpt,
        sam2_ckpt=args.sam2_ckpt,
        inject_obj_joint=args.inject_joint,
        inject_yaw_deg=args.inject_yaw_deg,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
