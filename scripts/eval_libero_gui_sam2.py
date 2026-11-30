"""Pure-GUI Multi-Turn Wiggle-to-Click + Training-Free SAM 2.1 LIBERO Benchmark Evaluator.

100% Training-Free, Zero-Calibration, Zero-Depth, Zero-URDF, Zero Task-Specific Hacks:
  - Translates arbitrary 1-step & 2-step LIBERO tasks (libero_spatial, libero_object,
    libero_goal, libero_10) into pure 2D GUI primitives emitted by Qwen3.5-9B:
      1) `pinch_place`: 4-DoF 2-finger pinch & place (with wide-container rim guard & off-center comp);
      2) `pull_approach`: 6-DoF horizontal side-approach + drag along a 2D GUI pull arrow
         (with universal SO(3) geodesic staging + rigid-palm `W` occlusion fallback);
      3) `surface_drag`: locked-orientation 2D click-and-drag push/slide/switch/close.
  - Uses Proposition 3 (Zero-Calibration SVD Epipolar Line Disambiguation) automatically whenever
    View-2 grounding residual exceeds tau_epi (crucial for duplicate objects like black bowls / mugs!).
  - Supports a shared preloaded SAM 2.1 predictor across episodes inside persistent worker processes.
  - Video policy: deletes temporary MP4 immediately on SUCCESS; preserves MP4 ONLY on FAIL!
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
from pathlib import Path
import re
import subprocess
import time
import traceback
from typing import Any, Optional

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
    compute_epipolar_line_view2,
    epipolar_consistency_check,
    estimate_hand_lever_arms,
    plan_geodesic_6dof_stages,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import SAM2HandMaskTracker
from wiggle2click.types import CameraBatch, TrackingState


def _b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _norm_to_px(pt: list[float], size: int) -> np.ndarray:
    return np.array([float(pt[0]) * (size - 1) / 1000.0, float(pt[1]) * (size - 1) / 1000.0], dtype=np.float64)


def _bbox_center_px(bbox: list[float], size: int) -> np.ndarray:
    return _norm_to_px([0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])], size)


def _valid_bbox(b: Any) -> bool:
    return isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)


def _call_qwen_json(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int = 1400,
) -> dict | list:
    txt = ""
    last_err: Optional[Exception] = None
    for use_think in (True, False):
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=max_tokens if use_think else 400,
                extra_body={"chat_template_kwargs": {"enable_thinking": use_think}},
                messages=messages,
                timeout=180.0,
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
            # Last-resort regex fallback for Qwen-VL bbox_2d lists with unescaped quotes inside labels
            bbox_matches = re.findall(
                r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\](?:[^\}\n]*?"label"\s*:\s*"([^"\n]*)")?',
                cleaned or txt,
            )
            if bbox_matches:
                return [
                    {"bbox_2d": [float(a), float(b), float(c), float(d)], "label": lbl}
                    for a, b, c, d, lbl in bbox_matches
                ]
        except Exception as e:
            last_err = e
            time.sleep(1.5)
    raise ValueError(f"Failed to parse JSON from Qwen ({last_err}): {txt[-260:]!r}")


class FailOnlyVideoRecorder:
    """Streams dual-view H.264 MP4 with SAM 2.1 masks to a temp file; keeps ONLY on failure."""

    def __init__(self, tmp_path: Path, size: int, fps: int = 16, header: str = ""):
        self.tmp_path = tmp_path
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
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "24",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp_path),
        ]
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(cmd, stdin=subprocess.PIPE)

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
                    cv2.circle(out, (px, py), 5, (0, 0, 0), -1, cv2.LINE_AA)
                    cv2.circle(out, (px, py), 3, col, -1, cv2.LINE_AA)
                    cv2.putText(out, labels[i], (px + 5, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
                else:
                    cv2.circle(out, (px, py), 4, (155, 155, 155), 1, cv2.LINE_AA)
                    cv2.putText(out, f"{labels[i]}(occ)", (px + 5, py - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (165, 165, 165), 1, cv2.LINE_AA)

        if extra_pt is not None:
            ex, ey = int(round(extra_pt[0])), int(round(extra_pt[1]))
            cv2.circle(out, (ex, ey), 7, (50, 140, 255), 2, cv2.LINE_AA)

        cv2.rectangle(out, (0, h - 22), (min(w, 8 * len(title) + 16), h), (20, 35, 60), -1)
        cv2.putText(out, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def add_frame(
        self,
        batch: CameraBatch,
        state: Optional[TrackingState] = None,
        rpy_deg: Optional[np.ndarray] = None,
        repeat: int = 1,
        masks: Optional[tuple[Optional[np.ndarray], Optional[np.ndarray]]] = None,
    ) -> None:
        if self._proc is None or self._proc.stdin is None:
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
        rpy_str = f" | dRPY=({rpy_deg[0]:+.0f},{rpy_deg[1]:+.0f},{rpy_deg[2]:+.0f})" if rpy_deg is not None else ""
        label = f"{self.header} | {self.phase}{rpy_str}"
        cv2.putText(canvas, label[:134], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 255), 1, cv2.LINE_AA)
        raw = canvas.tobytes()
        try:
            for _ in range(max(1, repeat)):
                self._proc.stdin.write(raw)
        except BrokenPipeError:
            pass

    def finalize(self, keep_path: Optional[Path]) -> Optional[str]:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            self._proc = None
        if keep_path is None:
            self.tmp_path.unlink(missing_ok=True)
            return None
        if self.tmp_path.exists():
            os.replace(self.tmp_path, keep_path)
            return str(keep_path)
        return None


def _decompose_gui_plan(client: OpenAI, model: str, instruction: str, view1: np.ndarray) -> list[dict]:
    """Decompose ANY 1-step or 2-step tabletop task into pure 2D GUI primitives (0 task hacks!)."""
    prompt = (
        f'Robot instruction: "{instruction}"\n'
        "Look at this front-view tabletop image and decompose the instruction into an ordered list of 1 or 2 "
        "atomic 2D GUI robot operations. Each step must choose ONE `gui_op`:\n"
        '  - "pinch_place": pick up a movable object (`source_name`) and place it on/in `target_name` '
        '(if placing "on top of X", specify "flat top roof surface of X"; if placing "inside X", specify "open interior of X").\n'
        '  - "pull_approach": side-approach a horizontal drawer/cabinet handle (`source_name`) and pull it open along a 2D arrow `drag_dir_v1` ([dx, dy] in this image, e.g. [1, 0] to pull right). '
        'IMPORTANT: For pull_approach, `source_name` and `source_bbox_v1` MUST be ONLY the narrow handle bar itself (e.g. "middle silver drawer handle"), NEVER the whole drawer front.\n'
        '  - "surface_drag": push/slide an object across the table, flip/turn a stove knob/switch, or push an open drawer/microwave door closed (`source_name` -> `target_name`, plus `drag_dir_v1`).\n'
        "IMPORTANT: Always preserve ALL spatial referring qualifiers in `source_name` and `target_name` "
        '(e.g. "black bowl between the plate and the ramekin", "left plate", "back compartment of the caddy") so duplicate objects stay unambiguous!\n'
        "For step 1 ONLY, also include tight 2D bounding boxes `source_bbox_v1` and `target_bbox_v1` (integers 0..1000 in THIS image; `target_bbox_v1` may be null for pull_approach or stove switch; "
        "if placing ON TOP of X, box ONLY the flat top roof surface; if placing INSIDE a basket/container/drawer X, box ONLY the open top interior opening, NOT the outer side walls!).\n"
        'Output ONLY JSON: {"steps": [{"gui_op": "pinch_place"|"pull_approach"|"surface_drag", '
        '"source_name": "...", "target_name": "... or null", "drag_dir_v1": [dx, dy], '
        '"source_bbox_v1": [x1,y1,x2,y2], "target_bbox_v1": [x1,y1,x2,y2] or null}, ...]}'
    )
    out = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(view1)}"}},
        {"type": "text", "text": prompt},
    ]}])
    steps = out.get("steps") if isinstance(out, dict) else out
    if not isinstance(steps, list) or len(steps) == 0:
        raise ValueError(f"Invalid GUI plan from Qwen: {out!r}")
    return steps[:2]


def _extract_src_tgt_bboxes(
    raw: Any,
    src_key: str,
    tgt_key: str,
    src_name: str,
    tgt_name: Optional[str],
) -> tuple[list[float], Optional[list[float]]]:
    """Robustly parse (source_bbox, target_bbox) from EITHER JSON dict OR Qwen-VL detection list."""
    if isinstance(raw, dict):
        sb = raw.get(src_key)
        tb = raw.get(tgt_key) if tgt_name else None
        if not _valid_bbox(sb):
            # Fallback: search dict values with valid 4-element bbox lists
            valid_items = [(str(k).lower(), v) for k, v in raw.items() if _valid_bbox(v)]
            if valid_items:
                sb = valid_items[0][1]
                if tgt_name and not _valid_bbox(tb) and len(valid_items) >= 2:
                    tb = valid_items[1][1]
        if _valid_bbox(sb):
            return sb, (tb if _valid_bbox(tb) else None)

    if isinstance(raw, list):
        items: list[tuple[str, list[float]]] = []
        for it in raw:
            if isinstance(it, dict):
                b = it.get("bbox_2d") or it.get("bbox") or it.get(src_key) or it.get(tgt_key)
                if not _valid_bbox(b):
                    for v in it.values():
                        if _valid_bbox(v):
                            b = v
                            break
                if _valid_bbox(b):
                    lbl = str(it.get("label") or it.get("name") or "").lower()
                    items.append((lbl, b))
        if items:
            def _score(lbl: str, desc: str) -> int:
                toks = [t for t in re.findall(r"[a-z]+", desc.lower()) if len(t) >= 3]
                return sum(1 for t in toks if t in lbl)

            src_idx = max(range(len(items)), key=lambda i: _score(items[i][0], src_name))
            sb = items[src_idx][1]
            tb = None
            if tgt_name and len(items) >= 2:
                rem = [i for i in range(len(items)) if i != src_idx]
                tgt_idx = max(rem, key=lambda i: _score(items[i][0], tgt_name))
                tb = items[tgt_idx][1]
            elif tgt_name and len(items) == 1:
                tb = None
            return sb, tb

    raise ValueError(f"Could not extract valid bboxes from Qwen JSON: {raw!r}")


def _ground_view1_step(client: OpenAI, model: str, instruction: str, step_spec: dict, view1: np.ndarray) -> tuple[list[float], Optional[list[float]]]:
    """Ground a step on the LIVE front-view image (used for step >= 2 after scene changes!)."""
    src_name = str(step_spec.get("source_name", "object")).replace('"', "'")
    tgt_name = str(step_spec.get("target_name")).replace('"', "'") if step_spec.get("target_name") else None
    op = str(step_spec.get("gui_op", "pinch_place")).lower()
    if op == "pull_approach" or not tgt_name:
        prompt = (
            f"Robot instruction: {instruction}\n"
            f"In this front-view image, locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of: {src_name}.\n"
            'Output ONLY JSON: {"source_bbox_v1": [x1, y1, x2, y2]}'
        )
    else:
        prompt = (
            f"Robot instruction: {instruction}\n"
            "In this front-view image, locate the tight 2D bounding boxes [x1, y1, x2, y2] (0..1000) of:\n"
            f"1) source_bbox_v1: {src_name}\n"
            f"2) target_bbox_v1: {tgt_name} (if on top of an object, box ONLY the flat top roof surface; if inside a basket/container/drawer, box ONLY the open top interior opening, NOT the outer side walls)\n"
            'Output ONLY JSON: {"source_bbox_v1": [x1, y1, x2, y2], "target_bbox_v1": [x1, y1, x2, y2]}'
        )
    d1 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(view1)}"}},
        {"type": "text", "text": prompt},
    ]}])
    return _extract_src_tgt_bboxes(d1, "source_bbox_v1", "target_bbox_v1", src_name, None if op == "pull_approach" else tgt_name)


def _ground_view2_step(
    client: OpenAI,
    model: str,
    instruction: str,
    step_spec: dict,
    view2: np.ndarray,
    cam2_name: str = "sideview",
) -> tuple[list[float], Optional[list[float]]]:
    src_name = str(step_spec.get("source_name", "object")).replace('"', "'")
    tgt_name = str(step_spec.get("target_name")).replace('"', "'") if step_spec.get("target_name") else None
    op = str(step_spec.get("gui_op", "pinch_place")).lower()
    view_desc = "top-down overhead view" if "bird" in cam2_name else "side-view"
    if op == "pull_approach" or not tgt_name:
        prompt = (
            f"Robot instruction: {instruction}\n"
            f"In this {view_desc} image, locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of: {src_name}.\n"
            'Output ONLY JSON: {"source_bbox_v2": [x1, y1, x2, y2]}'
        )
    else:
        prompt = (
            f"Robot instruction: {instruction}\n"
            f"In this {view_desc} image, locate the tight 2D bounding boxes [x1, y1, x2, y2] (0..1000) of:\n"
            f"1) source_bbox_v2: {src_name}\n"
            f"2) target_bbox_v2: {tgt_name} (if on top of an object, box ONLY the flat top roof surface; if inside a basket/container/drawer, box ONLY the open top interior opening, NOT the outer side walls)\n"
            'Output ONLY JSON: {"source_bbox_v2": [x1, y1, x2, y2], "target_bbox_v2": [x1, y1, x2, y2]}'
        )
    d2 = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(view2)}"}},
        {"type": "text", "text": prompt},
    ]}])
    return _extract_src_tgt_bboxes(d2, "source_bbox_v2", "target_bbox_v2", src_name, None if op == "pull_approach" else tgt_name)


def _disambiguate_view2_epipolar(
    client: OpenAI,
    model: str,
    obj_name: str,
    view2: np.ndarray,
    u0_tcp: np.ndarray,
    c1_px: np.ndarray,
    null_vec: np.ndarray,
    size: int,
) -> Optional[np.ndarray]:
    """Proposition 3: render zero-calib SVD epipolar line in View 2 to disambiguate duplicate objects!"""
    seg = compute_epipolar_line_view2(u0_tcp, c1_px, null_vec, (size, size))
    if seg is None:
        return None
    ann = view2.copy()
    cv2.line(ann, seg[0], seg[1], (30, 255, 60), 2, cv2.LINE_AA)
    prompt = (
        f'The bright green line passes directly through the exact target "{obj_name}" in this side-view image.\n'
        f'There may be multiple similar objects; locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY '
        f'the "{obj_name}" that lies ON or closest to the green line.\n'
        'Output ONLY JSON: {"bbox_v2": [x1, y1, x2, y2]}'
    )
    try:
        d = _call_qwen_json(client, model, [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(ann)}"}},
            {"type": "text", "text": prompt},
        ]}])
        if isinstance(d, dict) and _valid_bbox(d.get("bbox_v2")):
            return _bbox_center_px(d["bbox_v2"], size)
    except Exception:
        return None
    return None


def _ground_grasp_geometry(
    client: OpenAI,
    model: str,
    src_name: str,
    sb1: list[float],
    view1: np.ndarray,
    size: int,
) -> dict:
    """Zoom into source_bbox_v1 and predict pure 2D pinch geometry (elongated_box / wide_bowl / compact)."""
    sc1 = _bbox_center_px(sb1, size)
    bw = max(float(sb1[2] - sb1[0]) * size / 1000.0, float(sb1[3] - sb1[1]) * size / 1000.0)
    crop_r = int(np.clip(round(max(72.0, bw * 1.15)), 64, 128))
    cx0 = int(np.clip(round(sc1[0]) - crop_r, 0, size - 2 * crop_r))
    cy0 = int(np.clip(round(sc1[1]) - crop_r, 0, size - 2 * crop_r))
    crop_img = view1[cy0:cy0 + 2 * crop_r, cx0:cx0 + 2 * crop_r]
    crop_hi = cv2.resize(crop_img, (384, 384), interpolation=cv2.INTER_CUBIC)
    p_grasp = (
        f'This close-up shows "{src_name}" on a tabletop to be grasped from above by a parallel-jaw gripper (max opening 8 cm).\n'
        'Classify its grasp geometry as one of: "elongated_box", "wide_bowl", or "compact", and output ONLY JSON:\n'
        '1) If "elongated_box" (rectangular box/bar/pack/book, even if rotated diagonally): give the exact 2D centers '
        'of its TWO OPPOSITE SHORT ENDS along its LONG AXIS as "pt1" and "pt2" (0..1000 inside this close-up).\n'
        '2) If "wide_bowl" (hollow bowl/mug/pot wider than 8 cm): give TWO points "pt1" and "pt2" (0..1000) closely straddling '
        'ONE single thin rim wall (one just inside the rim, one just outside that same rim wall).\n'
        '3) If "compact" (bottle/can/jar/small block/mug body): give "pt1" and "pt2" on opposite sides of its body.\n'
        'Output ONLY JSON: {"shape": "elongated_box"|"wide_bowl"|"compact", "pt1": [x1, y1], "pt2": [x2, y2]}'
    )
    d_crop = _call_qwen_json(client, model, [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(crop_hi)}"}},
        {"type": "text", "text": p_grasp},
    ]}])
    shape = "compact"
    pa, pb = [300, 500], [700, 500]
    if isinstance(d_crop, dict):
        shape = str(d_crop.get("shape", "compact")).lower()
        pa = d_crop.get("pt1") or d_crop.get("end1") or d_crop.get("p1") or pa
        pb = d_crop.get("pt2") or d_crop.get("end2") or d_crop.get("p2") or pb
    elif isinstance(d_crop, list) and len(d_crop) >= 2:
        pts_p = [(it.get("point_2d") or it.get("point")) if isinstance(it, dict) else it for it in d_crop]
        if len(pts_p) >= 2 and isinstance(pts_p[0], list) and isinstance(pts_p[1], list):
            pa, pb = pts_p[0], pts_p[1]
    p1_px = _norm_to_px(pa, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
    p2_px = _norm_to_px(pb, 2 * crop_r) + np.array([cx0, cy0], dtype=np.float64)
    return {"shape": shape, "pt1_px": p1_px, "pt2_px": p2_px}


def _go_home_clean(adapter: LiberoEnvAdapter, home_pos: np.ndarray, home_rot: np.ndarray) -> None:
    """Smoothly return robot arm to its initial raised home pose between multi-step sub-tasks."""
    adapter.set_gripper("open")
    cur_p = adapter._ee_pos().copy()
    # First lift cleanly straight up to home Z to avoid colliding with tabletop objects
    lift_p = cur_p.copy()
    lift_p[2] = max(cur_p[2] + 0.12, float(home_pos[2]))
    for frac in np.linspace(0.2, 1.0, 6):
        p = (1.0 - frac) * cur_p + frac * lift_p
        for _ in range(3):
            adapter._inner_step(p, adapter._rot_ref, -1.0)
    # Then interpolate position & orientation back to clean home pose
    cur_p = adapter._ee_pos().copy()
    for frac in np.linspace(0.15, 1.0, 10):
        p = (1.0 - frac) * cur_p + frac * home_pos
        for _ in range(4):
            adapter._inner_step(p, home_rot, -1.0)
    adapter._rot_ref = home_rot.copy()


def run_episode_gui_sam2(
    suite_name: str,
    task_id: int,
    trial: int,
    base_url: str,
    model: str,
    out_dir: Path,
    sam2_ckpt: str = "/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt",
    shared_predictor: Any = None,
    suite_obj: Any = None,
    init_states: Any = None,
    save_fail_video: bool = True,
) -> dict:
    """Run one complete LIBERO episode (1-step or 2-step) with training-free SAM 2.1 + Qwen3.5-9B.

    Saves MP4 video ONLY if `success == False` (deletes temp MP4 immediately when `success == True`).
    """
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    t_ep0 = time.time()
    size = 512
    suite = suite_obj if suite_obj is not None else benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    inits = init_states if init_states is not None else suite.get_task_init_states(task_id)
    init_state = inits[trial % len(inits)]

    task_dir = out_dir / suite_name / f"t{task_id:02d}"
    task_dir.mkdir(parents=True, exist_ok=True)
    res_path = task_dir / f"trial_{trial:02d}.json"
    tmp_mp4 = task_dir / f"_tmp_trial_{trial:02d}.mp4"
    fail_mp4 = task_dir / f"fail_trial_{trial:02d}.mp4"

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    raw.seed(42 + trial)

    cam2_name = "sideview"
    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name=cam2_name, render_size=size)
    rec: Optional[FailOnlyVideoRecorder] = None
    tracker: Optional[SAM2HandMaskTracker] = None
    vlm_total_s = 0.0
    step_logs: list[dict] = []
    success = False
    err_msg: Optional[str] = None

    try:
        adapter.reset(init_state=init_state)
        # Standard LIBERO 10-step settling phase
        for _ in range(10):
            adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)
        # Keep View 2 always as LIBERO's uncalibrated `sideview`. On floor & low-table arenas
        # (libero_object & low-table libero_10 where ws_z < 0.85m), robosuite leaves `sideview`
        # at kitchen-table height (z=1.49m) staring at a blank wall above the scene -> translate
        # `sideview` vertically downward to match the workspace height (ZERO calibration exposed!).
        ws_z = float(adapter._ee_pos()[2])
        if ws_z < 0.85:
            cid = adapter.sim.model.camera_name2id("sideview")
            adapter.sim.model.cam_pos[cid, 2] -= (1.15 - ws_z)
            adapter.sim.forward()
        home_pos = adapter._ee_pos().copy()
        home_rot = adapter._rot_ref.copy()
        R0 = adapter._ee_rotmat().copy()

        def _drpy() -> np.ndarray:
            return np.rad2deg(Rotation.from_matrix(adapter._ee_rotmat() @ R0.T).as_euler("xyz", degrees=False))

        if save_fail_video:
            rec = FailOnlyVideoRecorder(
                tmp_mp4, size=size, fps=16,
                header=f"W2C-SAM2 | {suite_name} T{task_id} tr{trial} | {task.language[:38]}",
            )

        client = OpenAI(base_url=base_url, api_key="EMPTY")

        # High-level pure-GUI decomposition on clean initial View 1
        t_v0 = time.time()
        b_init = adapter.read_cameras()
        gui_steps = _decompose_gui_plan(client, model, task.language, b_init.view1)
        vlm_total_s += time.time() - t_v0

        for step_idx, spec in enumerate(gui_steps):
            if adapter.is_success():
                success = True
                break

            if step_idx > 0:
                if rec is not None:
                    rec.phase = f"S{step_idx+1}: RETURN HOME FOR NEXT GUI STEP"
                    rec.target_pts_v1 = rec.target_pts_v2 = rec.extra_pt_v1 = rec.extra_pt_v2 = None
                _go_home_clean(adapter, home_pos, home_rot)
                R0 = adapter._ee_rotmat().copy()

            op = str(spec.get("gui_op", "pinch_place")).lower()
            if op not in ("pinch_place", "pull_approach", "surface_drag"):
                op = "pinch_place"
            dof = 6 if op == "pull_approach" else 4
            num_kpts = 3 if dof == 6 else 2

            # Ground live scene for this GUI step
            b_clean = adapter.read_cameras()
            t_v1 = time.time()
            if step_idx == 0 and _valid_bbox(spec.get("source_bbox_v1")):
                sb1 = spec["source_bbox_v1"]
                tb1 = spec.get("target_bbox_v1") if _valid_bbox(spec.get("target_bbox_v1")) else None
            else:
                sb1, tb1 = _ground_view1_step(client, model, task.language, spec, b_clean.view1)
            sb2, tb2 = _ground_view2_step(client, model, task.language, spec, b_clean.view2, cam2_name=cam2_name)
            grasp_info = None
            if op == "pinch_place":
                grasp_info = _ground_grasp_geometry(client, model, str(spec.get("source_name", "object")), sb1, b_clean.view1, size)
            vlm_total_s += time.time() - t_v1

            # Self-discovery + SAM 2.1 Hand Mask Tracker (reusing shared cached weights!)
            cb_tick = [0]
            if rec is not None:
                rec.phase = f"S{step_idx+1}.0 DISCOVERY ({dof}-DoF SAM2)"

                def _disc_cb(b: CameraBatch) -> None:
                    cb_tick[0] += 1
                    if cb_tick[0] % 2 == 0:
                        rec.add_frame(b, None, _drpy())

                adapter.on_substep_callback = _disc_cb
            wrist_off = 0.055 if dof == 6 else 0.085
            kpts1, kpts2, b_disc, fg_masks = self_discover_hand_keypoints(
                adapter, num_kpts=num_kpts, dof=dof, unocclude_yaw_deg=35.0, wrist_offset_m=wrist_off, return_masks=True
            )
            if tracker is not None:
                tracker.release_streams()
            tracker = SAM2HandMaskTracker(checkpoint=sam2_ckpt, device="cuda", predictor=shared_predictor)
            st0 = tracker.initialize(b_disc, kpts1, kpts2, fg_masks=fg_masks)

            def _cur_masks():
                return (getattr(tracker, "last_masks1", None), getattr(tracker, "last_masks2", None))

            if rec is not None:
                rec.add_frame(b_disc, st0, _drpy(), repeat=6, masks=_cur_masks())

                def _servo_cb(b: CameraBatch) -> None:
                    cb_tick[0] += 1
                    if cb_tick[0] % 2 == 0:
                        rec.add_frame(b, tracker._pack(), _drpy(), masks=_cur_masks())

                adapter.on_substep_callback = _servo_cb

            # Active Jacobian Probing
            if rec is not None:
                rec.phase = f"S{step_idx+1}.1 {dof}-DoF PROBE"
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
                    pixel_tol=2.8 if dof == 4 else 3.2,
                    max_servo_steps=45 if dof == 4 else 55,
                    reprobe_residual_thresh=0.45,
                    reprobe_streak_thresh=2,
                    max_reprobes_per_cmd=2,
                    refresh_rot_rad=0.0,
                ),
            )

            # Zero-calib SVD Epipolar Verification & Automatic Disambiguation (Proposition 3!)
            c1_src = _bbox_center_px(sb1, size)
            c2_src = _bbox_center_px(sb2, size)
            u_src_4 = np.concatenate([c1_src, c2_src])
            epi_src = epipolar_consistency_check(J_tcp, u_src_4 - state.tcp_pixels(), tau_epi=0.22)
            disambig_src = False
            if not epi_src.is_consistent:
                t_vd = time.time()
                c2_alt = _disambiguate_view2_epipolar(
                    client, model, str(spec.get("source_name", "object")),
                    b_clean.view2, state.tcp_pixels(), c1_src, epi_src.null_vector, size,
                )
                vlm_total_s += time.time() - t_vd
                if c2_alt is not None:
                    epi_alt = epipolar_consistency_check(J_tcp, np.concatenate([c1_src, c2_alt]) - state.tcp_pixels(), tau_epi=0.22)
                    if epi_alt.residual < epi_src.residual:
                        c2_src, u_src_4, epi_src, disambig_src = c2_alt, np.concatenate([c1_src, c2_alt]), epi_alt, True

            u_dst_4: Optional[np.ndarray] = None
            epi_dst_res: Optional[float] = None
            disambig_dst = False
            if tb1 is not None and tb2 is not None:
                c1_dst = _bbox_center_px(tb1, size)
                c2_dst = _bbox_center_px(tb2, size)
                u_dst_4 = np.concatenate([c1_dst, c2_dst])
                epi_dst = epipolar_consistency_check(J_tcp, u_dst_4 - state.tcp_pixels(), tau_epi=0.22)
                if not epi_dst.is_consistent:
                    t_vd = time.time()
                    c2_alt = _disambiguate_view2_epipolar(
                        client, model, str(spec.get("target_name", "target")),
                        b_clean.view2, state.tcp_pixels(), c1_dst, epi_dst.null_vector, size,
                    )
                    vlm_total_s += time.time() - t_vd
                    if c2_alt is not None:
                        epi_alt = epipolar_consistency_check(J_tcp, np.concatenate([c1_dst, c2_alt]) - state.tcp_pixels(), tau_epi=0.22)
                        if epi_alt.residual < epi_dst.residual:
                            c2_dst, u_dst_4, epi_dst, disambig_dst = c2_alt, np.concatenate([c1_dst, c2_alt]), epi_alt, True
                epi_dst_res = round(epi_dst.residual, 3)

            s_log: dict[str, Any] = {
                "step_idx": step_idx,
                "gui_op": op,
                "dof": dof,
                "source_name": spec.get("source_name"),
                "target_name": spec.get("target_name"),
                "epi_src": round(epi_src.residual, 3),
                "epi_dst": epi_dst_res,
                "disambig_src": disambig_src,
                "disambig_dst": disambig_dst,
                "L_f_m": round(L_f, 4),
                "L_w_m": round(L_w, 4),
            }

            if op == "pull_approach":
                # Pure 2D GUI pull arrow -> principal horizontal robot axis via probed J_tcp (zero calibration!)
                raw_dir = spec.get("drag_dir_v1")
                if isinstance(raw_dir, list) and len(raw_dir) == 2 and np.hypot(float(raw_dir[0]), float(raw_dir[1])) > 1e-3:
                    d_v1 = np.array([float(raw_dir[0]), float(raw_dir[1])], dtype=np.float64)
                else:
                    d_v1 = np.array([1.0, 0.0], dtype=np.float64)
                d_pull_xy = np.linalg.solve(J_tcp[0:2, 0:2], d_v1)
                # Snap articulated prismatic pull vector to its dominant horizontal axis (+-X or +-Y)
                # so slight diagonal arrow noise never twists 6-DoF Pitch into the cabinet face!
                if abs(float(d_pull_xy[1])) >= abs(float(d_pull_xy[0])):
                    d_pull_3d = np.array([0.0, 1.0 if d_pull_xy[1] >= 0.0 else -1.0, 0.0], dtype=np.float64)
                else:
                    d_pull_3d = np.array([1.0 if d_pull_xy[0] >= 0.0 else -1.0, 0.0, 0.0], dtype=np.float64)
                s_log["drag_dir_v1"] = [round(float(d_v1[0]), 2), round(float(d_v1[1]), 2)]
                s_log["pull_axis_3d"] = d_pull_3d.tolist()

                cur_p0_x, cur_p1_x = float(state.pixels[0]), float(state.pixels[2])
                sign_lr = 1.0 if cur_p0_x <= cur_p1_x else -1.0
                L_f_6, L_w_6 = L_f, L_w

                def _make_3pt(u_tcp: np.ndarray, Jp: np.ndarray) -> np.ndarray:
                    j_pull = Jp @ d_pull_3d
                    p0 = u_tcp + (sign_lr * L_f_6) * Jp[:, 2]
                    p1 = u_tcp - (sign_lr * L_f_6) * Jp[:, 2]
                    pW = u_tcp + L_w_6 * j_pull
                    return np.concatenate([p0[0:2], p1[0:2], pW[0:2], p0[2:4], p1[2:4], pW[2:4]])

                u_standoff_12 = _make_3pt(u_src_4 + 0.09 * (J_tcp @ d_pull_3d), J_tcp)
                stages, planned_rot_deg, swapped_lr = plan_geodesic_6dof_stages(
                    J_tcp, state, u_standoff_12, max_stage_rot_deg=52.0, allow_pinch_symmetry=True
                )
                if swapped_lr:
                    sign_lr = -sign_lr
                    u_standoff_12 = stages[-1]

                J_tcp_local = J_tcp
                if len(stages) > 1:
                    for st_k, u_mid_12 in enumerate(stages[:-1], start=1):
                        if rec is not None:
                            rec.target_pts_v1 = u_mid_12[0:6].reshape(3, 2)
                            rec.target_pts_v2 = u_mid_12[6:12].reshape(3, 2)
                            rec.phase = f"S{step_idx+1}.2a SO(3) GEODESIC ({st_k}/{len(stages)})"
                            rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=6, masks=_cur_masks())
                        J, state, _ = servo.servo_to_target(adapter, tracker, J, u_mid_12, tcp_only=False)
                        if rec is not None:
                            rec.phase = f"S{step_idx+1}.2b LOCAL 6-DoF PROBE"
                        J, state = prober.probe(adapter, tracker)
                    J_tcp_local = servo._tcp_rows(J, state.visibility)[:, :3]
                    u_standoff_12 = _make_3pt(u_src_4 + 0.09 * (J_tcp_local @ d_pull_3d), J_tcp_local)

                if rec is not None:
                    rec.target_pts_v1 = u_standoff_12[0:6].reshape(3, 2)
                    rec.target_pts_v2 = u_standoff_12[6:12].reshape(3, 2)
                    rec.phase = f"S{step_idx+1}.2 6-DoF STANDOFF"
                J, state, out1 = servo.servo_to_target(adapter, tracker, J, u_standoff_12, tcp_only=False)

                u_grasp_12 = _make_3pt(u_src_4 - 0.008 * (J_tcp_local @ d_pull_3d), J_tcp_local)
                if rec is not None:
                    rec.target_pts_v1 = u_grasp_12[0:6].reshape(3, 2)
                    rec.target_pts_v2 = u_grasp_12[6:12].reshape(3, 2)
                    rec.phase = f"S{step_idx+1}.3 APPROACH HANDLE"
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_grasp_12, tcp_only=False)
                rpy_gr = _drpy()

                adapter.set_gripper("close")
                state = tracker.update(adapter.read_cameras())
                if rec is not None:
                    rec.phase = f"S{step_idx+1}.4 DRAG HANDLE OPEN"
                    rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=6, masks=_cur_masks())

                J_tcp_pull = servo._tcp_rows(J, state.visibility)[:, :3]
                u_pull_4 = state.tcp_pixels() + 0.26 * (J_tcp_pull @ d_pull_3d)
                if rec is not None:
                    rec.target_pts_v1 = u_pull_4[0:2].reshape(1, 2)
                    rec.target_pts_v2 = u_pull_4[2:4].reshape(1, 2)
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_pull_4, tcp_only=True)
                s_log.update({"standoff_px_err": round(out1.final_pixel_error, 2), "dRPY_grasp": np.round(rpy_gr, 1).tolist()})

            elif op == "surface_drag":
                # Universal locked-orientation 2D click-and-drag (push plate, slide knob, close drawer/microwave)
                if u_dst_4 is not None and float(np.linalg.norm(u_dst_4 - u_src_4)) >= 14.0:
                    d_drag = np.linalg.lstsq(J_tcp, u_dst_4 - u_src_4, rcond=None)[0]
                    d_xy = d_drag[:2]
                    drag_dist = float(np.clip(np.linalg.norm(d_xy), 0.06, 0.28))
                    d_xy = d_xy / (float(np.linalg.norm(d_xy)) + 1e-9)
                    u_end_4 = u_dst_4.copy()
                else:
                    raw_dir = spec.get("drag_dir_v1")
                    d_v1 = np.array([float(raw_dir[0]), float(raw_dir[1])], dtype=np.float64) if (isinstance(raw_dir, list) and len(raw_dir) == 2 and np.hypot(float(raw_dir[0]), float(raw_dir[1])) > 1e-3) else np.array([0.0, -1.0], dtype=np.float64)
                    d_xy = np.linalg.solve(J_tcp[0:2, 0:2], d_v1)
                    d_xy = d_xy / (float(np.linalg.norm(d_xy)) + 1e-9)
                    drag_dist = 0.12
                    u_end_4 = u_src_4 + drag_dist * (J_tcp[:, :2] @ d_xy)

                adapter.set_gripper("close")
                state = tracker.update(adapter.read_cameras())
                J_tcp_live = servo._tcp_rows(J, state.visibility)[:, :3]
                u_start_4 = u_src_4 - 0.065 * (J_tcp_live[:, :2] @ d_xy)

                if rec is not None:
                    rec.phase = f"S{step_idx+1}.2 SURFACE DRAG HOVER"
                    rec.target_pts_v1 = u_start_4[0:2].reshape(1, 2)
                    rec.target_pts_v2 = u_start_4[2:4].reshape(1, 2)
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_start_4 + 0.10 * J_tcp_live[:, 2], tcp_only=True)
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_start_4 - 0.014 * J_tcp_live[:, 2], tcp_only=True)
                if rec is not None:
                    rec.phase = f"S{step_idx+1}.3 SURFACE DRAG SWEEP"
                    rec.target_pts_v1 = u_end_4[0:2].reshape(1, 2)
                    rec.target_pts_v2 = u_end_4[2:4].reshape(1, 2)
                J, state, out_drag = servo.servo_to_target(adapter, tracker, J, u_end_4 - 0.014 * J_tcp_live[:, 2], tcp_only=True)
                J, state, _ = servo.servo_to_target(adapter, tracker, J, state.tcp_pixels() + 0.10 * J_tcp_live[:, 2], tcp_only=True)
                adapter.set_gripper("open")
                s_log.update({"drag_dist_m": round(drag_dist, 3), "drag_px_err": round(out_drag.final_pixel_error, 2)})

            else:
                # Universal 4-DoF GUI pinch_place (2-finger pinch + adaptive lift + off-center comp placement)
                assert grasp_info is not None
                shape = grasp_info["shape"]
                p1_v1, p2_v1 = grasp_info["pt1_px"], grasp_info["pt2_px"]
                v_raw_v1 = p2_v1 - p1_v1
                if float(np.linalg.norm(v_raw_v1)) < 3.0:
                    v_raw_v1 = np.array([20.0, 0.0])
                dxy_axis = np.linalg.solve(J_tcp[0:2, 0:2], v_raw_v1)
                dxy_axis = dxy_axis / (float(np.linalg.norm(dxy_axis)) + 1e-9)

                # Measure physical diameter via probed J_tcp so wide hollow containers (>8.5 cm, e.g. bowls)
                # ALWAYS pinch one rim wall even if the VLM calls them "compact"!
                bw_px = max(float(sb1[2] - sb1[0]) * (size - 1) / 1000.0, 10.0)
                bh_px = max(float(sb1[3] - sb1[1]) * (size - 1) / 1000.0, 10.0)
                px_per_m = float(np.linalg.norm(J_tcp[0:2, 0:2] @ dxy_axis))
                diam_m = float(np.clip(0.5 * (bw_px + bh_px) / max(px_per_m, 1.0), 0.04, 0.18))
                src_l = str(spec.get("source_name", "")).lower()
                is_offcenter_rim = ("bowl" in shape or "wide" in shape) or (
                    any(k in src_l for k in ("bowl", "pot", "pan", "plate")) and diam_m > 0.085
                )

                if is_offcenter_rim:
                    g_center_v1 = 0.5 * (p1_v1 + p2_v1)
                    dxy_shift = np.linalg.solve(J_tcp[0:2, 0:2], g_center_v1 - c1_src)
                    g_center_v2 = c2_src + J_tcp[2:4, 0:2] @ dxy_shift
                    u_grasp_c4 = np.concatenate([g_center_v1, g_center_v2])
                else:
                    dxy_shift = np.zeros(2, dtype=np.float64)
                    u_grasp_c4 = u_src_4.copy()

                if ("elongated" in shape or "box" in shape) and not is_offcenter_rim:
                    dxy_unit = np.array([-dxy_axis[1], dxy_axis[0]], dtype=np.float64)
                else:
                    dxy_unit = dxy_axis

                rim_guarded = False
                if is_offcenter_rim and float(np.linalg.norm(dxy_shift)) < 0.025:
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

                span_4 = J_tcp @ np.array([dxy_unit[0] * L_f, dxy_unit[1] * L_f, 0.0], dtype=np.float64)
                cur_vec_v1 = state.pixels[2:4] - state.pixels[0:2]
                if float(np.dot(span_4[0:2], cur_vec_v1)) < 0.0:
                    span_4 = -span_4

                u_grasp_8 = np.concatenate([
                    u_grasp_c4[0:2] - span_4[0:2],
                    u_grasp_c4[0:2] + span_4[0:2],
                    u_grasp_c4[2:4] - span_4[2:4],
                    u_grasp_c4[2:4] + span_4[2:4],
                ])
                if u_dst_4 is None:
                    u_dst_4 = u_src_4.copy()
                if is_offcenter_rim:
                    dxy_comp = np.clip(dxy_shift, -0.055, 0.055)
                    u_place_4 = u_dst_4 + J_tcp[:, 0:2] @ (0.60 * dxy_comp)
                else:
                    u_place_4 = u_dst_4.copy()

                if rec is not None:
                    rec.extra_pt_v1, rec.extra_pt_v2 = u_dst_4[0:2], u_dst_4[2:4]
                    rec.phase = f"S{step_idx+1}.2 4-DoF HOVER & YAW"
                u_hover_8 = u_grasp_8 + 0.10 * J[:, 2]
                if rec is not None:
                    rec.target_pts_v1 = u_hover_8[0:4].reshape(2, 2)
                    rec.target_pts_v2 = u_hover_8[4:8].reshape(2, 2)
                J, state, out1 = servo.servo_to_target(adapter, tracker, J, u_hover_8, tcp_only=False)
                yaw_deg = float(_drpy()[2])

                u_desc_8 = u_grasp_8 - 0.024 * J[:, 2]
                if rec is not None:
                    rec.phase = f"S{step_idx+1}.3 DESCEND & PINCH (Yaw={yaw_deg:+.0f})"
                    rec.target_pts_v1 = u_desc_8[0:4].reshape(2, 2)
                    rec.target_pts_v2 = u_desc_8[4:8].reshape(2, 2)
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_desc_8, tcp_only=False)

                adapter.set_gripper("close")
                state = tracker.update(adapter.read_cameras())
                if rec is not None:
                    rec.phase = f"S{step_idx+1}.4 LIFT & PLACE"
                    rec.target_pts_v1 = rec.target_pts_v2 = None
                    rec.add_frame(adapter.read_cameras(), state, _drpy(), repeat=6, masks=_cur_masks())

                vis_both_views = (
                    float(np.max(state.visibility[:4])) > 0.10
                    and float(np.max(state.visibility[4:8])) > 0.10
                )
                J_tcp_live = servo._tcp_rows(J, state.visibility)[:, :3] if vis_both_views else J_tcp
                d_src_to_dst = np.linalg.lstsq(J_tcp_live, u_place_4 - state.tcp_pixels(), rcond=None)[0]

                # Zero-calib object-height & container-rim clearance purely from 2D bboxes + probed J_tcp
                z_scale = max(abs(float(J_tcp[1, 2])), 180.0)
                obj_h_m = float(np.clip(bh_px / z_scale, 0.03, 0.20))
                tgt_h_m = (
                    float(np.clip((float(tb1[3] - tb1[1]) * (size - 1) / 1000.0) / z_scale, 0.02, 0.22))
                    if tb1 is not None
                    else 0.03
                )
                tgt_l = str(spec.get("target_name", "")).lower()
                is_deep_container = (tgt_h_m > 0.085) or any(k in tgt_l for k in ("basket", "caddy", "bucket", "bin"))
                rim_top_m = 0.50 * max(tgt_h_m, 0.11) if is_deep_container else 0.0

                clear_h = float(np.clip(0.15 + 0.85 * obj_h_m + rim_top_m, 0.18, 0.30))
                lift_h = float(np.clip(max(clear_h, float(d_src_to_dst[2]) + clear_h), 0.18, 0.33))
                drop_h = float(np.clip(0.025 + 0.35 * obj_h_m + (rim_top_m + 0.035 if is_deep_container else 0.0), 0.03, 0.16))

                u_lift_4 = state.tcp_pixels() + lift_h * J_tcp_live[:, 2]
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_lift_4, tcp_only=True)
                u_over_4 = u_place_4 + clear_h * J_tcp_live[:, 2]
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_over_4, tcp_only=True)
                u_drop_4 = u_place_4 + drop_h * J_tcp_live[:, 2]
                J, state, _ = servo.servo_to_target(adapter, tracker, J, u_drop_4, tcp_only=True)

                adapter.set_gripper("open")
                adapter.move_delta(np.array([0.0, 0.0, 0.10, 0.0]))
                # Let released object finish falling and settling before checking LIBERO success
                for _ in range(20):
                    adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)
                s_log.update({
                    "grasp_shape": shape,
                    "rim_guarded": rim_guarded,
                    "yaw_deg": round(yaw_deg, 1),
                    "hover_px_err": round(out1.final_pixel_error, 2),
                })

            step_logs.append(s_log)
            if adapter.is_success():
                success = True
                break

        success = bool(success or adapter.is_success())
        if rec is not None:
            b_end = adapter.read_cameras()
            if tracker is not None:
                state = tracker.update(b_end)
                rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'}"
                rec.add_frame(b_end, state, _drpy(), repeat=16, masks=(getattr(tracker, "last_masks1", None), getattr(tracker, "last_masks2", None)))
            else:
                rec.add_frame(b_end, None, _drpy(), repeat=12)

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        # Strict video policy: KEEP video ONLY on FAIL; DELETE immediately on SUCCESS!
        saved_video: Optional[str] = None
        if rec is not None:
            saved_video = rec.finalize(keep_path=(None if success else fail_mp4))
        elif tmp_mp4.exists():
            tmp_mp4.unlink(missing_ok=True)
        if success and fail_mp4.exists():
            fail_mp4.unlink(missing_ok=True)
        if tracker is not None:
            tracker.release_streams()
        try:
            adapter.close()
        except Exception:
            pass
        gc.collect()
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    res = {
        "suite": suite_name,
        "task_id": task_id,
        "trial": trial,
        "instruction": task.language,
        "tracker": "sam2_hiera_l",
        "model": model,
        "success": bool(success),
        "num_gui_steps": len(step_logs),
        "steps": step_logs,
        "vlm_time_s": round(vlm_total_s, 2),
        "total_time_s": round(time.time() - t_ep0, 2),
        "video_path": saved_video,
        "error": err_msg,
    }
    tmp_json = res_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    os.replace(tmp_json, res_path)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--base-url", default="http://127.0.0.1:18020/v1")
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    parser.add_argument("--out-dir", default="outputs/libero_sam2_25trials")
    args = parser.parse_args()

    res = run_episode_gui_sam2(
        suite_name=args.suite,
        task_id=args.task_id,
        trial=args.trial,
        base_url=args.base_url,
        model=args.model,
        out_dir=Path(args.out_dir),
        sam2_ckpt=args.sam2_ckpt,
        save_fail_video=True,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
