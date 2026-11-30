"""Fair Same-Model Validation & Video Recording of Wiggle-to-Click vs Direct-3D Baseline on LIBERO-Spatial (+ WildCam).

Supports apples-to-apples evaluation using the EXACT SAME local VLM checkpoint and identical
`enable_thinking` setting across:
  - `--method wiggle2click`: Zero-calib 0.2s TCP self-discovery + 0.4s central-diff probing +
    single-image native bbox_2d + 4x3 SVD epipolar matching + Weighted Broyden Servo + auto re-probing.
  - `--method direct3d`: Same-model zero-shot VLM robot-use baseline that observes the exact same
    dual-view RGB frames and directly outputs 3D Cartesian delta actions `(dx, dy, dz, gripper)`
    without Wiggle-to-Click probing or 2D cursor-click servoing.
  - `--no-reprobe`: Same-model ablation disabling Broyden residual-triggered re-probing (for WildCam Camera Kick).

Records browser/QuickTime-compatible H.264 `.mp4` rollout videos (`rollout.mp4`) via ffmpeg for every episode.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ProcessPoolExecutor, as_completed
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

from wiggle2click.discovery import self_discover_tcp
from wiggle2click.envs.libero_env import LiberoEnvAdapter, WildCamConfig, WildCamWrapper
from wiggle2click.geometry import (
    ActiveJacobianProber,
    ProbeConfig,
    compute_epipolar_line_view2,
    epipolar_consistency_check,
)
from wiggle2click.servo import BroydenServoConfig, WeightedBroydenServo
from wiggle2click.tracker import RigidHandFlowTracker
from wiggle2click.types import CameraBatch, TrackingState


def _b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def draw_annotated_view(
    img_rgb: np.ndarray,
    cursor_px: Optional[np.ndarray] = None,
    title: str = "VIEW",
    target_box_px: Optional[tuple[float, float, float, float]] = None,
    dest_box_px: Optional[tuple[float, float, float, float]] = None,
    target_pt: Optional[np.ndarray] = None,
    dest_pt: Optional[np.ndarray] = None,
    epipolar_seg: Optional[tuple[tuple[float, float], tuple[float, float]]] = None,
    labeled_boxes: Optional[list[tuple[str, tuple[float, float, float, float]]]] = None,
) -> np.ndarray:
    """Annotate a view with clean boxes, cursor crosshair, and optional SVD epipolar line."""
    img = img_rgb.copy()
    h, w = img.shape[:2]

    if epipolar_seg is not None:
        p0, p1 = epipolar_seg
        cv2.line(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (255, 55, 55), 2, cv2.LINE_AA)

    if labeled_boxes:
        palette = [(255, 220, 40), (60, 230, 255), (255, 120, 255), (120, 255, 120)]
        for idx, (tag, box) in enumerate(labeled_boxes):
            col = palette[idx % len(palette)]
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
            cv2.putText(img, tag, (x1 + 3, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, tag, (x1 + 3, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

    if target_box_px is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in target_box_px]
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 50, 50), 2, cv2.LINE_AA)
        cv2.putText(img, "TARGET", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "TARGET", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 70, 70), 1, cv2.LINE_AA)

    if dest_box_px is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in dest_box_px]
        cv2.rectangle(img, (x1, y1), (x2, y2), (50, 140, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "DEST", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, "DEST", (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 180, 255), 1, cv2.LINE_AA)

    if cursor_px is not None:
        cx, cy = int(round(cursor_px[0])), int(round(cursor_px[1]))
        cv2.circle(img, (cx, cy), 9, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 8, (40, 240, 90), 2, cv2.LINE_AA)
        cv2.line(img, (cx - 15, cy), (cx + 15, cy), (40, 240, 90), 1, cv2.LINE_AA)
        cv2.line(img, (cx, cy - 15), (cx, cy + 15), (40, 240, 90), 1, cv2.LINE_AA)

    if target_pt is not None:
        tx, ty = int(round(target_pt[0])), int(round(target_pt[1]))
        cv2.circle(img, (tx, ty), 7, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (tx, ty), 6, (255, 50, 50), 2, cv2.LINE_AA)
        cv2.circle(img, (tx, ty), 2, (255, 50, 50), -1, cv2.LINE_AA)

    if dest_pt is not None:
        dx, dy = int(round(dest_pt[0])), int(round(dest_pt[1]))
        cv2.circle(img, (dx, dy), 7, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (dx, dy), 6, (50, 140, 255), 2, cv2.LINE_AA)
        cv2.circle(img, (dx, dy), 2, (50, 140, 255), -1, cv2.LINE_AA)

    if title:
        tw = max(110, 8 * len(title) + 14)
        cv2.rectangle(img, (0, h - 22), (min(w, tw), h), (20, 35, 60), -1)
        cv2.putText(img, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img


class RolloutVideoRecorder:
    """Streams dual-view annotated RGB frames straight into an H.264 MP4 via ffmpeg."""

    def __init__(self, out_path: Path, frame_size_hw: tuple[int, int], fps: int = 20, header_text: str = ""):
        self.out_path = out_path
        self.h, self.w = frame_size_hw
        self.fps = fps
        self.header_text = header_text
        self.header_h = 34
        self.sep_w = 4
        # Ensure even dimensions for yuv420p H.264
        self.out_w = self.w * 2 + self.sep_w
        self.out_h = self.h + self.header_h
        if self.out_w % 2 != 0:
            self.out_w += 1
        if self.out_h % 2 != 0:
            self.out_h += 1

        self.phase: str = "INIT"
        self.target_pt_v1: Optional[np.ndarray] = None
        self.target_pt_v2: Optional[np.ndarray] = None
        self.dest_pt_v1: Optional[np.ndarray] = None
        self.dest_pt_v2: Optional[np.ndarray] = None
        self.target_box_v1: Optional[tuple[float, float, float, float]] = None
        self.target_box_v2: Optional[tuple[float, float, float, float]] = None
        self.dest_box_v1: Optional[tuple[float, float, float, float]] = None
        self.dest_box_v2: Optional[tuple[float, float, float, float]] = None
        self.epipolar_seg: Optional[tuple[tuple[float, float], tuple[float, float]]] = None
        self._frame_idx = 0

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{self.out_w}x{self.out_h}",
            "-r", str(self.fps),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def compose(self, batch: CameraBatch, cursor_4: Optional[np.ndarray] = None, banner_extra: str = "") -> np.ndarray:
        c1 = cursor_4[0:2] if cursor_4 is not None else None
        c2 = cursor_4[2:4] if cursor_4 is not None else None
        v1 = draw_annotated_view(
            batch.view1,
            cursor_px=c1,
            title="VIEW 1 (agentview)",
            target_box_px=self.target_box_v1,
            dest_box_px=self.dest_box_v1,
            target_pt=self.target_pt_v1,
            dest_pt=self.dest_pt_v1,
        )
        v2 = draw_annotated_view(
            batch.view2,
            cursor_px=c2,
            title="VIEW 2 (sideview)",
            target_box_px=self.target_box_v2,
            dest_box_px=self.dest_box_v2,
            target_pt=self.target_pt_v2,
            dest_pt=self.dest_pt_v2,
            epipolar_seg=self.epipolar_seg,
        )
        sep = np.full((self.h, self.sep_w, 3), 235, dtype=np.uint8)
        body = np.concatenate([v1, sep, v2], axis=1)

        canvas = np.full((self.out_h, self.out_w, 3), 24, dtype=np.uint8)
        canvas[self.header_h:self.header_h + self.h, :body.shape[1]] = body
        label = f"{self.header_text}  |  {self.phase}"
        if banner_extra:
            label += f"  |  {banner_extra}"
        cv2.putText(canvas, label[:125], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
        return canvas

    def add_frame(self, batch: CameraBatch, cursor_4: Optional[np.ndarray] = None, repeat: int = 1, banner_extra: str = "") -> None:
        if self._proc.stdin is None:
            return
        frame = self.compose(batch, cursor_4=cursor_4, banner_extra=banner_extra)
        raw_bytes = frame.tobytes()
        for _ in range(max(1, repeat)):
            self._proc.stdin.write(raw_bytes)
            self._frame_idx += 1

    def close(self) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        self._proc.wait(timeout=30)


def _bbox_norm_to_px(bbox_norm: list[float], shape_hw: tuple[int, int]) -> tuple[float, float, float, float]:
    h, w = shape_hw
    x1, y1, x2, y2 = [float(v) for v in bbox_norm]
    return (
        x1 * (w - 1) / 1000.0,
        y1 * (h - 1) / 1000.0,
        x2 * (w - 1) / 1000.0,
        y2 * (h - 1) / 1000.0,
    )


def _bbox_center_px(bbox_px: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = bbox_px
    return np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2)], dtype=np.float64)


def _extract_bbox_items(text: str) -> list[dict]:
    """Parse Qwen3.5 native JSON bbox_2d list or dict robustly."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    def _try_parse(s: str) -> Optional[list[dict]]:
        try:
            obj = json.loads(s)
        except Exception:
            return None
        if isinstance(obj, list):
            items = [it for it in obj if isinstance(it, dict) and "bbox_2d" in it and len(it["bbox_2d"]) == 4]
            return items if items else None
        if isinstance(obj, dict):
            if "bbox_2d" in obj and len(obj["bbox_2d"]) == 4:
                return [obj]
            out = []
            for k, v in obj.items():
                if isinstance(v, list) and len(v) == 4 and all(isinstance(x, (int, float)) for x in v):
                    out.append({"label": k, "bbox_2d": v})
            return out if out else None
        return None

    for blob in (cleaned, text):
        for m in reversed(list(re.finditer(r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```", blob, flags=re.DOTALL))):
            res = _try_parse(m.group(1))
            if res:
                return res
        for pat in (r"\[[^\[\]]*\{.*?\}[^\[\]]*\]", r"\{[^{}]*\}"):
            for m in reversed(list(re.finditer(pat, blob, flags=re.DOTALL))):
                res = _try_parse(m.group(0))
                if res:
                    return res
    raise ValueError(f"No valid bbox_2d JSON found in: {text[-350:]!r}")


def _extract_json_dict(text: str, required_keys: tuple[str, ...]) -> dict:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for blob in (cleaned, text):
        for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", blob, flags=re.DOTALL))):
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj, dict) and any(k in obj for k in required_keys):
                    return obj
            except Exception:
                pass
        for m in reversed(list(re.finditer(r"\{[^{}]*\}", blob, flags=re.DOTALL))):
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and any(k in obj for k in required_keys):
                    return obj
            except Exception:
                pass
    raise ValueError(f"No JSON dict with {required_keys} in: {text[-300:]!r}")


def _pick_labeled_bbox(items: list[dict], preferred_keys: tuple[str, ...], fallback_idx: int) -> list[float]:
    for key in preferred_keys:
        for it in items:
            lbl = str(it.get("label", "")).lower()
            if key in lbl:
                return [float(v) for v in it["bbox_2d"]]
    return [float(v) for v in items[min(fallback_idx, len(items) - 1)]["bbox_2d"]]


def pure_twitch_reanchor(
    env,
    tracker: RigidHandFlowTracker,
    max_snap_dist_px: float = 45.0,
    max_cluster_std_px: float = 42.0,
) -> tuple[TrackingState, dict]:
    """Zero-calibration 0.1s pure gripper-twitch at hover height to eliminate perspective drift!"""
    b_open = env.read_cameras()
    tracker.update(b_open)
    env.set_gripper("close")
    b_closed = env.read_cameras()
    env.set_gripper("open")
    b_after = env.read_cameras()
    st_after = tracker.update(b_after)

    reanchored = {"view1_snapped": False, "view2_snapped": False, "delta_v1_px": 0.0, "delta_v2_px": 0.0}

    for idx, (im_a, im_b, cur_pt) in enumerate([
        (b_open.view1, b_closed.view1, st_after.pixels[0:2]),
        (b_open.view2, b_closed.view2, st_after.pixels[2:4]),
    ]):
        h, w = im_a.shape[:2]
        diff = np.linalg.norm(im_a.astype(np.float32) - im_b.astype(np.float32), axis=2)
        dmax = float(diff.max())
        if dmax < 25.0:
            continue
        mask = diff > max(20.0, 0.30 * dmax)
        ys, xs = np.where(mask)
        if len(xs) < 16:
            continue
        y_cut = float(np.percentile(ys, 35))
        sel = ys >= y_cut
        xs_f, ys_f = xs[sel], ys[sel]
        x_span = float(np.percentile(xs_f, 95) - np.percentile(xs_f, 5))
        if x_span < 0.055 * w:
            continue
        wt = diff[ys_f, xs_f]
        cx = float(np.sum(xs_f * wt) / np.sum(wt))
        cy = float(np.sum(ys_f * wt) / np.sum(wt))
        std = float(np.hypot(np.std(xs_f), np.std(ys_f)))
        cand = np.array([cx, cy], dtype=np.float64)
        dist = float(np.linalg.norm(cand - cur_pt))
        if std <= max_cluster_std_px and dist <= max_snap_dist_px:
            if idx == 0:
                tracker._tcp1 = cand
                reanchored["view1_snapped"] = True
                reanchored["delta_v1_px"] = round(dist, 2)
            else:
                tracker._tcp2 = cand
                reanchored["view2_snapped"] = True
                reanchored["delta_v2_px"] = round(dist, 2)

    st_after = tracker._pack()
    return st_after, reanchored


class QwenDualViewEpipolarAgent:
    """Zero-shot Qwen3.5 agent using single-image clean native bbox_2d + Zero-Calib SVD Epipolar Matching."""

    def __init__(
        self,
        base_url: str,
        model: str,
        enable_thinking: bool = False,
        max_tokens: int = 400,
    ):
        self.client = OpenAI(base_url=base_url, api_key="EMPTY")
        self.model = model
        self.enable_thinking = enable_thinking
        self.max_tokens = max_tokens

    def _call_vlm_raw(self, messages: list[dict], max_tokens: Optional[int] = None, think: Optional[bool] = None) -> tuple[str, float]:
        t0 = time.time()
        use_think = self.enable_thinking if think is None else think
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens or self.max_tokens,
            extra_body={"chat_template_kwargs": {"enable_thinking": use_think}},
            messages=messages,
        )
        msg = resp.choices[0].message
        content = (msg.content or "").strip()
        if not content:
            extra = getattr(msg, "model_extra", None) or {}
            content = (
                getattr(msg, "reasoning_content", None)
                or getattr(msg, "reasoning", None)
                or extra.get("reasoning_content")
                or extra.get("reasoning")
                or ""
            ).strip()
        return content, time.time() - t0

    def _call_vlm_bboxes(self, messages: list[dict], max_tokens: Optional[int] = None) -> tuple[list[dict], float]:
        attempts = [self.enable_thinking, False] if self.enable_thinking else [False]
        tot_dt = 0.0
        last_txt = ""
        for think in attempts:
            txt, dt = self._call_vlm_raw(messages, max_tokens=max_tokens, think=think)
            tot_dt += dt
            last_txt = txt
            try:
                return _extract_bbox_items(txt), tot_dt
            except Exception:
                continue
        raise ValueError(f"Failed to parse bbox_2d JSON from: {last_txt[-300:]!r}")

    def _match_v2_candidate(
        self,
        cands: list[dict],
        u1_center: np.ndarray,
        v1_ref_img: np.ndarray,
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        instruction: str,
        role_name: str,
        tau_epi: float = 0.25,
    ) -> tuple[list[float], tuple[float, float, float, float], float, bool, float]:
        """Match View-1 object to View-2 single-image candidate via Zero-Calib SVD Epipolar Residual."""
        scored = []
        for it in cands:
            bn = [float(v) for v in it["bbox_2d"]]
            bpx = _bbox_norm_to_px(bn, batch.shape2)
            c2 = _bbox_center_px(bpx)
            epi = epipolar_consistency_check(J, np.concatenate([u1_center, c2]) - state.pixels, tau_epi=tau_epi)
            scored.append((epi.residual, bn, bpx, epi))
        scored.sort(key=lambda x: x[0])

        # Unique candidate OR clear geometric SVD epipolar winner!
        if len(scored) == 1 or (scored[0][0] <= 0.11 and scored[1][0] >= max(0.14, 1.5 * scored[0][0])):
            best = scored[0]
            return best[1], best[2], best[0], False, 0.0

        # Near-tie inside epipolar band -> 1-token A/B/C disambiguation preserving exact single-image boxes
        top_k = scored[:4]
        tags = ["A", "B", "C", "D"][:len(top_k)]
        labeled = [(tags[i], top_k[i][2]) for i in range(len(top_k))]
        seg = compute_epipolar_line_view2(state.pixels, u1_center, top_k[0][3].null_vector, batch.shape2)
        v2_choices = draw_annotated_view(
            batch.view2,
            title="",
            epipolar_seg=seg,
            labeled_boxes=labeled,
        )
        p_choose = (
            f"Robot task: \"{instruction}\"\n"
            f"Image 1 shows the exact {role_name} object inside the {'RED TARGET' if role_name == 'TARGET' else 'BLUE DEST'} box.\n"
            f"Image 2 shows the exact same scene from a side camera (rotated 90 degrees), with candidate boxes labeled {', '.join(tags)} "
            f"and a red 3D epipolar line passing near the true matching object.\n"
            f"Pick the candidate letter ({'/'.join(tags)}) that lies CLOSEST to the red epipolar line AND matches the exact {role_name} object in Image 1.\n"
            f"Reply with ONLY JSON: {{\"choice\": \"A\"}}"
        )
        txt, dt = self._call_vlm_raw(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Image 1 (reference):"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(v1_ref_img)}"}},
                        {"type": "text", "text": f"Image 2 (choose among {', '.join(tags)}):"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(v2_choices)}"}},
                        {"type": "text", "text": p_choose},
                    ],
                }
            ],
            max_tokens=(self.max_tokens if self.enable_thinking else 80),
            think=self.enable_thinking,
        )
        chosen_idx = 0
        m = re.search(r'"choice"\s*:\s*"([A-D])"', txt, flags=re.IGNORECASE)
        if not m:
            m = re.search(r'\b([A-D])\b', txt)
        if m:
            letter = m.group(1).upper()
            if letter in tags:
                chosen_idx = tags.index(letter)
        chosen = top_k[chosen_idx]
        return chosen[1], chosen[2], chosen[0], True, dt

    def plan_pick_and_place(
        self,
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        instruction: str,
        tau_epi: float = 0.25,
        save_dir: Optional[Path] = None,
    ) -> dict:
        """Single-image clean native grounding on View 1 & View 2 + Zero-Calib SVD Epipolar Matching."""
        p1 = (
            f"Robot task: \"{instruction}\"\n"
            "Look carefully at this single tabletop image. If there are two similar black bowls, "
            "pay close attention to the exact spatial relation in the instruction to select the right one.\n"
            "Locate:\n"
            "1) the exact target object to pick up (label it \"target\")\n"
            "2) the destination object to place it on (label it \"destination\")\n"
            "Output ONLY their bbox_2d coordinates in JSON format."
        )
        items1, dt1 = self._call_vlm_bboxes([
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
                    {"type": "text", "text": p1},
                ],
            }
        ])
        t_box_v1_norm = _pick_labeled_bbox(items1, ("target", "bowl", "pick"), 0)
        d_box_v1_norm = _pick_labeled_bbox(items1, ("dest", "plate", "place"), 1)
        t_box_v1_px = _bbox_norm_to_px(t_box_v1_norm, batch.shape1)
        d_box_v1_px = _bbox_norm_to_px(d_box_v1_norm, batch.shape1)
        t_c1 = _bbox_center_px(t_box_v1_px)
        d_c1 = _bbox_center_px(d_box_v1_px)

        p2 = (
            f"Robot task: \"{instruction}\"\n"
            "Look at this single tabletop image from a side camera.\n"
            "Detect:\n"
            "1) EVERY dark/black bowl visible on the table (label each one \"target_cand\"). Do NOT include the small grey/white smooth ramekin cup.\n"
            "2) the white plate with red stripes (label it \"dest_cand\").\n"
            "Output ONLY their bbox_2d coordinates in JSON format."
        )
        items2, dt2 = self._call_vlm_bboxes([
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
                    {"type": "text", "text": p2},
                ],
            }
        ])
        t_cands = [it for it in items2 if any(k in str(it.get("label", "")).lower() for k in ("target", "bowl"))]
        d_cands = [it for it in items2 if any(k in str(it.get("label", "")).lower() for k in ("dest", "plate"))]
        if not t_cands:
            t_cands = items2
        if not d_cands:
            d_cands = items2

        v1_ref = draw_annotated_view(
            batch.view1,
            cursor_px=None,
            title="",
            target_box_px=t_box_v1_px,
            dest_box_px=d_box_v1_px,
        )
        t_box_v2_norm, t_box_v2_px, epi_t_res, t_disambig, dt3a = self._match_v2_candidate(
            t_cands, t_c1, v1_ref, batch, state, J, instruction, "TARGET", tau_epi=tau_epi
        )
        d_box_v2_norm, d_box_v2_px, epi_d_res, d_disambig, dt3b = self._match_v2_candidate(
            d_cands, d_c1, v1_ref, batch, state, J, instruction, "DEST", tau_epi=tau_epi
        )
        t_c2 = _bbox_center_px(t_box_v2_px)
        d_c2 = _bbox_center_px(d_box_v2_px)

        # Zero-Calib Viewpoint-Invariant Bowl Rim Offset via Probed J[:, 1] (robot jaw-opening axis!)
        u_target_center = np.concatenate([t_c1, t_c2])
        u_dest_center = np.concatenate([d_c1, d_c2])
        is_bowl = "bowl" in instruction.lower()
        if is_bowl:
            rim_r = 0.048
            cand_pos = u_target_center + rim_r * J[:, 1]
            cand_neg = u_target_center - rim_r * J[:, 1]
            h1, w1 = batch.shape1
            margin_pos = min(cand_pos[0], w1 - cand_pos[0], cand_pos[1], h1 - cand_pos[1])
            margin_neg = min(cand_neg[0], w1 - cand_neg[0], cand_neg[1], h1 - cand_neg[1])
            rim_sign = 1.0 if margin_pos >= margin_neg else -1.0
            rim_offset_px = rim_sign * rim_r * J[:, 1]
        else:
            rim_sign = 0.0
            rim_offset_px = np.zeros(4, dtype=np.float64)

        u_grasp = u_target_center + rim_offset_px
        # Use 0.45 * rim_offset on placement so the held bowl settles dead-center inside the plate!
        u_place = u_dest_center + 0.45 * rim_offset_px

        epi_t_obj = epipolar_consistency_check(J, u_target_center - state.pixels, tau_epi=tau_epi)
        seg_t = compute_epipolar_line_view2(state.pixels, t_c1, epi_t_obj.null_vector, batch.shape2)

        if save_dir is not None:
            sep = np.full((batch.view1.shape[0], 4, 3), 240, dtype=np.uint8)
            vis1 = draw_annotated_view(
                batch.view1,
                cursor_px=state.pixels[0:2],
                title="GROUNDING V1",
                target_box_px=t_box_v1_px,
                dest_box_px=d_box_v1_px,
                target_pt=u_grasp[0:2],
                dest_pt=u_place[0:2],
            )
            vis2 = draw_annotated_view(
                batch.view2,
                cursor_px=state.pixels[2:4],
                title=f"GROUNDING V2 (epi={epi_t_res:.2f})",
                target_box_px=t_box_v2_px,
                dest_box_px=d_box_v2_px,
                target_pt=u_grasp[2:4],
                dest_pt=u_place[2:4],
                epipolar_seg=seg_t,
            )
            Image.fromarray(np.concatenate([vis1, sep, vis2], axis=1)).save(save_dir / "step1_grounding.png")

        return {
            "u_grasp": u_grasp,
            "u_place": u_place,
            "u_target_center": u_target_center,
            "u_dest_center": u_dest_center,
            "rim_sign": rim_sign,
            "epi_target": round(epi_t_res, 3),
            "epi_dest": round(epi_d_res, 3),
            "disambiguated": {"target": t_disambig, "dest": d_disambig},
            "vlm_time_s": round(dt1 + dt2 + dt3a + dt3b, 2),
            "t_box_v1_norm": t_box_v1_norm,
            "d_box_v1_norm": d_box_v1_norm,
            "t_box_v2_norm": t_box_v2_norm,
            "d_box_v2_norm": d_box_v2_norm,
            "t_box_v1_px": t_box_v1_px,
            "d_box_v1_px": d_box_v1_px,
            "t_box_v2_px": t_box_v2_px,
            "d_box_v2_px": d_box_v2_px,
            "seg_t": seg_t,
        }


def _collect_audit(sim) -> dict:
    audit = {}
    for bname in ("akita_black_bowl_1_main", "plate_1_main"):
        try:
            bid = sim.model.body_name2id(bname)
            audit[bname] = np.round(sim.data.body_xpos[bid], 4).tolist()
        except Exception:
            pass
    if "akita_black_bowl_1_main" in audit and "plate_1_main" in audit:
        audit["bowl_to_plate_xy_cm"] = round(
            float(np.linalg.norm(np.array(audit["akita_black_bowl_1_main"][:2]) - np.array(audit["plate_1_main"][:2]))) * 100.0,
            2,
        )
    return audit


def run_direct3d_baseline_episode(
    suite,
    task_id: int,
    trial: int,
    qwen: QwenDualViewEpipolarAgent,
    wildcam_random_view: bool,
    wildcam_camera_kick: bool,
    kick_yaw_deg: float,
    render_size: int,
    out_dir: Path,
    max_turns: int = 16,
    record_video: bool = True,
) -> dict:
    """Same-model zero-shot Direct-3D VLM baseline (no Wiggle-to-Click probing or 2D cursor servo).

    Uses the EXACT SAME Qwen3.5 model and enable_thinking setting. At each turn, shows both RGB
    cameras and asks the VLM to directly predict 3D Cartesian delta (dx_cm, dy_cm, dz_cm, gripper).
    """
    from libero.libero import get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    task = suite.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=render_size, camera_widths=render_size)
    raw.seed(task_id * 100 + trial)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=render_size)
    env = WildCamWrapper(
        adapter,
        WildCamConfig(
            randomize_view_on_reset=wildcam_random_view,
            azimuth_jitter_deg=20.0,
            elevation_jitter_deg=8.0,
            fov_jitter_deg=5.0,
            enable_camera_kick=wildcam_camera_kick,
            kick_at_step=6,
            kick_cam_name="agentview",
            kick_yaw_deg=kick_yaw_deg,
            seed=task_id * 100 + trial,
        ),
    )
    init_states = suite.get_task_init_states(task_id)
    env.reset(init_state=init_states[trial % len(init_states)])

    ep_dir = out_dir / f"task{task_id:02d}_trial{trial}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    rec = None
    if record_video:
        rec = RolloutVideoRecorder(
            ep_dir / "rollout.mp4",
            (render_size, render_size),
            fps=16,
            header_text=f"Baseline Direct-3D ({qwen.model}) | Task {task_id}",
        )
        adapter.on_substep_callback = lambda b: rec.add_frame(b, cursor_4=None)
        rec.phase = "INIT"
        rec.add_frame(env.read_cameras(), repeat=10)

    gripper_state = "open"
    history_lines: list[str] = []
    vlm_time_s = 0.0
    turns_taken = 0
    success = False

    for turn in range(1, max_turns + 1):
        turns_taken = turn
        batch = env.read_cameras()
        if rec is not None:
            rec.phase = f"TURN {turn}/{max_turns} (gripper={gripper_state})"

        hist_str = "\n".join(history_lines[-6:]) if history_lines else "(no moves taken yet — arm is at home ~25cm above table)"
        prompt = (
            f"You are controlling a 3D Franka robot arm from two uncalibrated RGB cameras.\n"
            f"Task: \"{task.language}\"\n"
            f"Current turn: {turn}/{max_turns}, gripper: {gripper_state}.\n"
            f"Scene scale hint: the table surface is ~25 cm below the initial home hand position, "
            f"and objects on the table are typically 10-30 cm horizontally from the robot hand. "
            f"Take meaningful steps (4-10 cm when approaching, 2-4 cm for fine alignment) to reach the target bowl rim, "
            f"close the gripper to grasp it, lift up (+12 cm), move over the white red-striped plate, lower, and open.\n"
            f"Recent actions:\n{hist_str}\n\n"
            "Action coordinate convention (in centimeters, each in [-10, +10]):\n"
            "- dx_cm: +forward toward the front of the table (downward in Image 1, leftward in Image 2), -backward toward robot base\n"
            "- dy_cm: +right in Image 1, -left in Image 1\n"
            "- dz_cm: +up, -down toward the table\n"
            "- gripper: \"open\" or \"close\"\n"
            "- done: true ONLY after you have released the bowl on top of the plate.\n"
            "Output ONLY a valid JSON object like:\n"
            "{\"obs\": \"short note on gripper vs bowl\", \"dx_cm\": <number>, \"dy_cm\": <number>, \"dz_cm\": <number>, \"gripper\": \"open\", \"done\": false}"
        )
        msgs_d3 = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image 1 (front-top camera):"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
                    {"type": "text", "text": "Image 2 (side camera):"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        txt, dt = qwen._call_vlm_raw(
            msgs_d3,
            max_tokens=(qwen.max_tokens if qwen.enable_thinking else 220),
        )
        vlm_time_s += dt
        try:
            act = _extract_json_dict(txt, ("dx_cm", "dy_cm", "dz_cm", "gripper"))
        except Exception:
            if qwen.enable_thinking:
                txt2, dt2 = qwen._call_vlm_raw(msgs_d3, max_tokens=220, think=False)
                vlm_time_s += dt2
                try:
                    act = _extract_json_dict(txt2, ("dx_cm", "dy_cm", "dz_cm", "gripper"))
                except Exception:
                    act = {"dx_cm": 0.0, "dy_cm": 0.0, "dz_cm": 0.0, "gripper": gripper_state, "done": False}
            else:
                act = {"dx_cm": 0.0, "dy_cm": 0.0, "dz_cm": 0.0, "gripper": gripper_state, "done": False}

        dx = float(np.clip(float(act.get("dx_cm", 0.0)), -10.0, 10.0)) / 100.0
        dy = float(np.clip(float(act.get("dy_cm", 0.0)), -10.0, 10.0)) / 100.0
        dz = float(np.clip(float(act.get("dz_cm", 0.0)), -10.0, 10.0)) / 100.0
        req_grip = str(act.get("gripper", gripper_state)).lower()
        req_grip = "close" if "close" in req_grip else "open"
        done_flag = bool(act.get("done", False))

        history_lines.append(
            f"Turn {turn}: dx={dx*100:+.1f}cm, dy={dy*100:+.1f}cm, dz={dz*100:+.1f}cm, gripper={req_grip}"
        )

        # Execute smoothly in <=2.5cm increments so video and physics match Wiggle-to-Click
        delta = np.array([dx, dy, dz], dtype=np.float64)
        n_sub = max(1, int(np.ceil(float(np.linalg.norm(delta)) / 0.025)))
        for _ in range(n_sub):
            env.move_delta(delta / n_sub)
        if req_grip != gripper_state:
            env.set_gripper(req_grip)
            gripper_state = req_grip
            if rec is not None:
                rec.add_frame(env.read_cameras(), repeat=4)

        if env.is_success():
            success = True
            break
        if done_flag:
            break

    # Brief physics settle
    for _ in range(2):
        env.move_delta(np.zeros(3))
    success = env.is_success()

    b_end = env.read_cameras()
    sep = np.full((render_size, 4, 3), 240, dtype=np.uint8)
    Image.fromarray(np.concatenate([
        draw_annotated_view(b_end.view1, None, f"DIRECT-3D FINAL ({'SUCCESS' if success else 'FAIL'})"),
        sep,
        draw_annotated_view(b_end.view2, None, "DIRECT-3D FINAL V2"),
    ], axis=1)).save(ep_dir / "step3_final.png")

    if rec is not None:
        rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'}"
        rec.add_frame(b_end, repeat=24)
        rec.close()

    audit = _collect_audit(adapter.sim)
    env.close()
    res = {
        "method": "direct3d",
        "task_id": task_id,
        "trial": trial,
        "instruction": task.language,
        "success": success,
        "wildcam_random_view": wildcam_random_view,
        "wildcam_camera_kick": wildcam_camera_kick,
        "turns_taken": turns_taken,
        "vlm_time_s": round(vlm_time_s, 2),
        "total_time_s": round(time.time() - t0, 1),
        "video_path": str(ep_dir / "rollout.mp4") if record_video else None,
        "actions_log": history_lines,
        "audit": audit,
    }
    (ep_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def run_wiggle2click_episode(
    suite,
    task_id: int,
    trial: int,
    qwen: QwenDualViewEpipolarAgent,
    wildcam_random_view: bool,
    wildcam_camera_kick: bool,
    kick_yaw_deg: float,
    render_size: int,
    out_dir: Path,
    enable_reprobe: bool = True,
    record_video: bool = True,
) -> dict:
    from libero.libero import get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix  # type: ignore

    task = suite.get_task(task_id)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=render_size, camera_widths=render_size)
    raw.seed(task_id * 100 + trial)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=render_size)
    env = WildCamWrapper(
        adapter,
        WildCamConfig(
            randomize_view_on_reset=wildcam_random_view,
            azimuth_jitter_deg=20.0,
            elevation_jitter_deg=8.0,
            fov_jitter_deg=5.0,
            enable_camera_kick=wildcam_camera_kick,
            kick_at_step=18,
            kick_cam_name="agentview",
            kick_yaw_deg=kick_yaw_deg,
            seed=task_id * 100 + trial,
        ),
    )

    init_states = suite.get_task_init_states(task_id)
    env.reset(init_state=init_states[trial % len(init_states)])

    ep_dir = out_dir / f"task{task_id:02d}_trial{trial}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    sim = adapter.sim

    def proj_audit(pt3: np.ndarray, cam: str) -> np.ndarray:
        K = get_camera_intrinsic_matrix(sim, cam, render_size, render_size)
        pc = np.linalg.inv(get_camera_extrinsic_matrix(sim, cam)) @ np.append(pt3, 1.0)
        uv = K @ pc[:3]
        return np.array([uv[0] / uv[2], uv[1] / uv[2]])

    mode_tag = "Wiggle-to-Click" if enable_reprobe else "Wiggle2Click (No Re-Probe)"
    if wildcam_camera_kick:
        mode_tag += f" [Kick {kick_yaw_deg:.0f}deg]"
    elif wildcam_random_view:
        mode_tag += " [WildCam]"

    rec: Optional[RolloutVideoRecorder] = None
    tracker_ref: list[Optional[RigidHandFlowTracker]] = [None]

    if record_video:
        rec = RolloutVideoRecorder(
            ep_dir / "rollout.mp4",
            (render_size, render_size),
            fps=18,
            header_text=f"{mode_tag} ({qwen.model}) | Task {task_id}",
        )

    def _on_substep(batch_step: CameraBatch) -> None:
        st_cur = None
        if tracker_ref[0] is not None:
            st_cur = tracker_ref[0].update(batch_step)
        if rec is not None:
            rec.add_frame(batch_step, cursor_4=(st_cur.pixels if st_cur is not None else None))

    adapter.on_substep_callback = _on_substep

    # 1. Zero-Calib 0.2s Self-Discovery
    if rec is not None:
        rec.phase = "1. 0.2s TCP SELF-DISCOVERY"
        rec.add_frame(env.read_cameras(), repeat=8)
    tcp1, tcp2, b0, masks = self_discover_tcp(env, dof=3)
    tcp0_true = adapter._ee_pos().copy()
    disc_err1 = float(np.linalg.norm(tcp1[0] - proj_audit(tcp0_true, "agentview")))
    disc_err2 = float(np.linalg.norm(tcp2[0] - proj_audit(tcp0_true, "sideview")))

    scale = render_size / 384.0
    tracker = RigidHandFlowTracker(
        hand_masks=masks,
        roi_half_width=int(round(42 * scale)),
        roi_up=int(round(58 * scale)),
        roi_down=int(round(12 * scale)),
    )
    tracker.initialize(b0, tcp1, tcp2)
    tracker_ref[0] = tracker

    # 2. Zero-Calib 0.4s Active Jacobian Probing
    if rec is not None:
        rec.phase = "2. 0.4s ACTIVE JACOBIAN PROBING"
        rec.add_frame(b0, cursor_4=tracker._pack().pixels, repeat=10)
    prober = ActiveJacobianProber(dof=3, config=ProbeConfig(delta_trans=0.025, method="central"))
    J, state = prober.probe(env, tracker)

    # 3. Qwen3.5 Clean Native Grounding + Zero-Calib 4x3 SVD Epipolar Matching
    batch = env.read_cameras()
    state = tracker.update(batch)
    plan = qwen.plan_pick_and_place(batch, state, J, task.language, save_dir=ep_dir)

    u_grasp = plan["u_grasp"]
    u_place = plan["u_place"]

    def _set_rec_overlays(pl: dict) -> None:
        if rec is None:
            return
        rec.target_box_v1 = pl["t_box_v1_px"]
        rec.dest_box_v1 = pl["d_box_v1_px"]
        rec.target_box_v2 = pl["t_box_v2_px"]
        rec.dest_box_v2 = pl["d_box_v2_px"]
        rec.target_pt_v1 = pl["u_grasp"][0:2]
        rec.target_pt_v2 = pl["u_grasp"][2:4]
        rec.dest_pt_v1 = pl["u_place"][0:2]
        rec.dest_pt_v2 = pl["u_place"][2:4]
        rec.epipolar_seg = pl["seg_t"]

    if rec is not None:
        _set_rec_overlays(plan)
        rec.phase = f"3. QWEN GROUNDING + SVD EPIPOLAR (r={plan['epi_target']:.2f})"
        rec.add_frame(batch, cursor_4=state.pixels, repeat=26)
        # Clear clutter boxes during servoing, keep crisp target/dest clicks
        rec.target_box_v1 = rec.dest_box_v1 = rec.target_box_v2 = rec.dest_box_v2 = None
        rec.epipolar_seg = None

    # 4. Closed-Loop Weighted Broyden Servoing
    servo = WeightedBroydenServo(
        dof=3,
        prober=prober,
        config=BroydenServoConfig(
            alpha=0.65,
            max_step_trans=0.025,
            pixel_tol=3.0,
            max_servo_steps=42,
            reprobe_residual_thresh=(0.45 if enable_reprobe else 1e9),
            reprobe_streak_thresh=(2 if enable_reprobe else 999),
        ),
    )

    total_reprobes = 0
    total_steps = 0

    if rec is not None:
        rec.phase = "4a. SERVO -> HOVER ABOVE TARGET RIM"
    u_grasp_hover = u_grasp + 0.09 * J[:, 2]
    J, state, out1 = servo.servo_to_target(env, tracker, J, u_grasp_hover, tcp_only=True)
    total_reprobes += out1.reprobe_count
    total_steps += out1.steps_taken

    # Automatic Mid-Episode Camera-Kick Recovery!
    if out1.reprobe_count > 0:
        if rec is not None:
            rec.phase = "!! CAMERA KICK DETECTED -> AUTO RE-DISCOVERY & RE-PROBE !!"
            rec.add_frame(env.read_cameras(), cursor_4=None, repeat=18)
        tracker_ref[0] = None
        tcp1_k, tcp2_k, b_k, masks_k = self_discover_tcp(env, dof=3)
        tracker = RigidHandFlowTracker(
            hand_masks=masks_k,
            roi_half_width=int(round(42 * scale)),
            roi_up=int(round(58 * scale)),
            roi_down=int(round(12 * scale)),
        )
        tracker.initialize(b_k, tcp1_k, tcp2_k)
        tracker_ref[0] = tracker
        J, state = prober.probe(env, tracker)
        b_kick = env.read_cameras()
        state = tracker.update(b_kick)
        kick_dir = ep_dir / "after_kick"
        kick_dir.mkdir(exist_ok=True)
        plan = qwen.plan_pick_and_place(b_kick, state, J, task.language, save_dir=kick_dir)
        u_grasp = plan["u_grasp"]
        u_place = plan["u_place"]
        if rec is not None:
            _set_rec_overlays(plan)
            rec.phase = "RECOVERED: RE-GROUNDED IN KICKED CAMERA"
            rec.add_frame(b_kick, cursor_4=state.pixels, repeat=24)
            rec.target_box_v1 = rec.dest_box_v1 = rec.target_box_v2 = rec.dest_box_v2 = None
            rec.epipolar_seg = None
            rec.phase = "4a'. SERVO -> HOVER (RECOVERED)"
        u_grasp_hover = u_grasp + 0.09 * J[:, 2]
        J, state, out1b = servo.servo_to_target(env, tracker, J, u_grasp_hover, tcp_only=True)
        total_reprobes += out1b.reprobe_count
        total_steps += out1b.steps_taken

    # Hover 0.1s Pure-Twitch Re-Anchor
    if rec is not None:
        rec.phase = "4b. 0.1s HOVER PURE-TWITCH RE-ANCHOR"
    state, reanchor_info = pure_twitch_reanchor(env, tracker)

    # Descend onto bowl rim
    if rec is not None:
        rec.phase = "4c. DESCEND & GRASP BOWL RIM"
    u_grasp_final = u_grasp - 0.032 * J[:, 2]
    J, state, out2 = servo.servo_to_target(env, tracker, J, u_grasp_final, tcp_only=True)
    total_reprobes += out2.reprobe_count
    total_steps += out2.steps_taken

    b_grasp = env.read_cameras()
    state = tracker.update(b_grasp)
    ee_pre = adapter._ee_pos().copy()
    pre_err1 = float(np.linalg.norm(state.pixels[0:2] - proj_audit(ee_pre, "agentview")))
    pre_err2 = float(np.linalg.norm(state.pixels[2:4] - proj_audit(ee_pre, "sideview")))
    sep = np.full((render_size, 4, 3), 240, dtype=np.uint8)
    Image.fromarray(np.concatenate([
        draw_annotated_view(b_grasp.view1, state.pixels[0:2], f"PRE-GRASP V1 (err={pre_err1:.1f}px)", target_pt=u_grasp[0:2]),
        sep,
        draw_annotated_view(b_grasp.view2, state.pixels[2:4], f"PRE-GRASP V2 (err={pre_err2:.1f}px)", target_pt=u_grasp[2:4]),
    ], axis=1)).save(ep_dir / "step2_pregrasp.png")

    env.set_gripper("close")
    state = tracker.update(env.read_cameras())
    if rec is not None:
        rec.add_frame(env.read_cameras(), cursor_4=state.pixels, repeat=8)
        rec.phase = "5. LIFT & CARRY TO DESTINATION"

    u_lift = state.pixels + 0.16 * J[:, 2]
    J, state, out3 = servo.servo_to_target(env, tracker, J, u_lift, tcp_only=True)
    total_reprobes += out3.reprobe_count
    total_steps += out3.steps_taken

    u_place_hi = u_place + 0.16 * J[:, 2]
    J, state, out4 = servo.servo_to_target(env, tracker, J, u_place_hi, tcp_only=True)
    total_reprobes += out4.reprobe_count
    total_steps += out4.steps_taken

    if rec is not None:
        rec.phase = "6. LOWER & RELEASE ON PLATE"
    u_place_lo = u_place + 0.035 * J[:, 2]
    J, state, out5 = servo.servo_to_target(env, tracker, J, u_place_lo, tcp_only=True)
    total_reprobes += out5.reprobe_count
    total_steps += out5.steps_taken

    env.set_gripper("open")
    # Let bowl settle gently before retracting
    env.move_delta(np.zeros(3))
    env.move_delta(np.array([0.0, 0.0, 0.10]))
    env.move_delta(np.zeros(3))
    success = env.is_success()

    b_end = env.read_cameras()
    state = tracker.update(b_end)
    Image.fromarray(np.concatenate([
        draw_annotated_view(b_end.view1, state.pixels[0:2], f"FINAL ({'SUCCESS' if success else 'FAIL'})", dest_pt=u_place[0:2]),
        sep,
        draw_annotated_view(b_end.view2, state.pixels[2:4], "FINAL V2", dest_pt=u_place[2:4]),
    ], axis=1)).save(ep_dir / "step3_final.png")

    if rec is not None:
        rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'}"
        rec.add_frame(b_end, cursor_4=state.pixels, repeat=28)
        rec.close()

    audit = _collect_audit(sim)
    audit["pregrasp_tracker_err_px"] = {"view1": round(pre_err1, 1), "view2": round(pre_err2, 1)}
    env.close()

    res = {
        "method": "wiggle2click" if enable_reprobe else "wiggle2click_no_reprobe",
        "task_id": task_id,
        "trial": trial,
        "instruction": task.language,
        "success": success,
        "wildcam_random_view": wildcam_random_view,
        "wildcam_camera_kick": wildcam_camera_kick,
        "enable_reprobe": enable_reprobe,
        "self_discovery_err_px": {"view1": round(disc_err1, 1), "view2": round(disc_err2, 1)},
        "hover_reanchor": reanchor_info,
        "epipolar_residual": {"target": plan["epi_target"], "dest": plan["epi_dest"], "disambiguated": plan["disambiguated"]},
        "total_servo_steps": total_steps,
        "total_reprobes": total_reprobes,
        "vlm_time_s": plan["vlm_time_s"],
        "total_time_s": round(time.time() - t0, 1),
        "video_path": str(ep_dir / "rollout.mp4") if record_video else None,
        "grounding": {
            "t_box_v1_norm": plan["t_box_v1_norm"],
            "d_box_v1_norm": plan["d_box_v1_norm"],
            "t_box_v2_norm": plan["t_box_v2_norm"],
            "d_box_v2_norm": plan["d_box_v2_norm"],
            "rim_sign": plan["rim_sign"],
        },
        "audit": audit,
    }
    (ep_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def _run_job_worker(job: dict) -> dict:
    """Isolated worker process for parallel multi-task LIBERO evaluation (clean per-process EGL context)."""
    from libero.libero import benchmark  # type: ignore

    suite = benchmark.get_benchmark_dict()[job["suite"]]()
    qwen = QwenDualViewEpipolarAgent(
        base_url=job["base_url"],
        model=job["model"],
        enable_thinking=job["thinking"],
        max_tokens=job["max_tokens"],
    )
    tid = job["task_id"]
    tr = job["trial"]
    out_dir = Path(job["out_dir"])
    try:
        if job["method"] == "direct3d":
            return run_direct3d_baseline_episode(
                suite, tid, tr, qwen,
                wildcam_random_view=job["wildcam_random_view"],
                wildcam_camera_kick=job["wildcam_camera_kick"],
                kick_yaw_deg=job["kick_yaw_deg"],
                render_size=job["render_size"],
                out_dir=out_dir,
                max_turns=job["max_turns"],
                record_video=(not job["no_video"]),
            )
        return run_wiggle2click_episode(
            suite, tid, tr, qwen,
            wildcam_random_view=job["wildcam_random_view"],
            wildcam_camera_kick=job["wildcam_camera_kick"],
            kick_yaw_deg=job["kick_yaw_deg"],
            render_size=job["render_size"],
            out_dir=out_dir,
            enable_reprobe=(not job["no_reprobe"]),
            record_video=(not job["no_video"]),
        )
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return {"method": job["method"], "task_id": tid, "trial": tr, "success": False, "error": str(exc)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Same-Model Validation of Wiggle-to-Click vs Direct-3D on LIBERO-Spatial")
    parser.add_argument("--method", choices=["wiggle2click", "direct3d"], default="wiggle2click")
    parser.add_argument("--suite", default="libero_spatial")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2, 5, 8])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel LIBERO worker processes")
    parser.add_argument("--base-url", default="http://127.0.0.1:18019/v1")
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--thinking", action="store_true", help="Enable Qwen3.5 thinking mode")
    parser.add_argument("--max-tokens", type=int, default=400)
    parser.add_argument("--max-turns", type=int, default=14, help="Max VLM turns for direct3d baseline")
    parser.add_argument("--render-size", type=int, default=512)
    parser.add_argument("--wildcam-random-view", action="store_true")
    parser.add_argument("--wildcam-camera-kick", action="store_true")
    parser.add_argument("--kick-yaw-deg", type=float, default=25.0)
    parser.add_argument("--no-reprobe", action="store_true", help="Ablation: disable Broyden residual auto re-probing")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 video recording")
    parser.add_argument("--out-dir", default="outputs/libero_eval")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.json"

    jobs = [
        {
            "method": args.method,
            "suite": args.suite,
            "task_id": tid,
            "trial": tr,
            "base_url": args.base_url,
            "model": args.model,
            "thinking": args.thinking,
            "max_tokens": args.max_tokens,
            "max_turns": args.max_turns,
            "render_size": args.render_size,
            "wildcam_random_view": args.wildcam_random_view,
            "wildcam_camera_kick": args.wildcam_camera_kick,
            "kick_yaw_deg": args.kick_yaw_deg,
            "no_reprobe": args.no_reprobe,
            "no_video": args.no_video,
            "out_dir": str(out_dir),
        }
        for tid in args.task_ids
        for tr in range(args.trials)
    ]

    results: list[dict] = []

    def _record(res: dict) -> dict:
        results.append(res)
        results_sorted = sorted(results, key=lambda r: (r.get("task_id", 0), r.get("trial", 0)))
        sr = float(np.mean([r["success"] for r in results_sorted])) if results_sorted else 0.0
        summary = {
            "method": args.method,
            "suite": args.suite,
            "model": args.model,
            "enable_thinking": args.thinking,
            "render_size": args.render_size,
            "wildcam_random_view": args.wildcam_random_view,
            "wildcam_camera_kick": args.wildcam_camera_kick,
            "enable_reprobe": not args.no_reprobe,
            "workers": args.workers,
            "success_rate": sr,
            "num_success": sum(1 for r in results_sorted if r["success"]),
            "num_episodes": len(results_sorted),
            "episodes": results_sorted,
        }
        report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(res, ensure_ascii=False), flush=True)
        return summary

    summary = {"num_success": 0, "num_episodes": 0, "success_rate": 0.0}
    if args.workers <= 1:
        for j in jobs:
            print(f"\n--- [{args.method}] {args.suite} Task {j['task_id']} Trial {j['trial']} ---", flush=True)
            summary = _record(_run_job_worker(j))
    else:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        print(f"Running {len(jobs)} jobs in PARALLEL with {args.workers} workers...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futs = {ex.submit(_run_job_worker, j): j for j in jobs}
            for fut in as_completed(futs):
                summary = _record(fut.result())

    print(
        f"\n=== [{args.method}] SUMMARY: {summary['num_success']}/{summary['num_episodes']} ({summary['success_rate']*100:.1f}%) -> {report_path} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
