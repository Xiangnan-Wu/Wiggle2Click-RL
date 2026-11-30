"""Unified Computer-Use Agent (CUA) / VLM prompting, cursor overlay rendering, and model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import io
import json
import re
import time
from typing import Any, Optional
import cv2
import numpy as np
from PIL import Image

from wiggle2click.geometry import (
    compute_epipolar_line_view2,
    epipolar_consistency_check,
    estimate_hand_lever_arms,
    extract_tcp_jacobian_4x3,
    norm1000_to_pixels,
    pixels_to_norm1000,
)
from wiggle2click.types import CameraBatch, GUICommand, TrackingState


SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you receive TWO fixed uncalibrated RGB camera images — Image 1 (VIEW 1) and Image 2 (VIEW 2) — plus an optional Image 3 (WRIST VIEW, close-up eye-in-hand camera looking directly between the two fingers), along with the current gripper TCP cursor coordinates and proprioceptive gripper state (OPEN / CLOSED and finger gap in cm).
- The green crosshair (TCP) marks the gripper center; L and R dots connected by a green bar mark the two parallel fingers (max jaw opening ~8 cm).
- Use WRIST VIEW (when shown) to closely verify pre-grasp alignment and whether an object is truly held between the fingers; use VIEW 1 and VIEW 2 for scene layout and targets.
- You do NOT need 3D coordinates, camera calibration, or Euler angles. Operate the robot strictly through 2D GUI actions!
- For any action that accepts a "target" description, our built-in visual grounder locates its exact 2D bounding box in both clean fixed views and verifies 3D cross-view consistency automatically. Always write clear, unambiguous target descriptions that preserve spatial qualifiers (e.g., "the object between X and Y", "the left container", "the open interior of the container").

Respond with ONE concise JSON object (inside ```json ... ```) matching ONE of these 5 atomic GUI actions (keep "thought" to 1 short sentence):
1. PINCH (4-DoF position + yaw alignment — USE THIS TO GRASP/PICK UP AN OBJECT):
   {"thought": "...", "action": "pinch", "target": "<clear object description>", "approach": "top", "z_offset_cm": 0}
   - Automatically grounds the object in both views, checks its physical size vs the 8 cm jaw, and aligns both fingers onto valid grasp points (across the narrow width of a narrow object, OR straddling one thin side rim wall of a hollow object wider than 8 cm).
   - You may alternatively specify explicit normalized [0..1000] fingertip pairs: "view1": [[uL1, vL1], [uR1, vR1]], "view2": [[uL2, vL2], [uR2, vR2]].
2. CLICK (3-DoF TCP move, orientation locked — USE THIS TO LIFT, CARRY, PLACE, OR FINE-ADJUST):
   - Move above or onto a named target/surface:
     {"thought": "...", "action": "click", "target": "<destination / surface / interior description>", "approach": "top", "z_offset_cm": 8}
   - Lift straight up or lower straight down at the CURRENT gripper position (no re-grounding):
     {"thought": "...", "action": "click", "target": "current", "approach": "direct", "z_offset_cm": 15}
   - Fine-adjust to explicit normalized [0..1000] image coordinates:
     {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2], "approach": "direct", "z_offset_cm": 0}
   - "approach": "top" safely hovers above the target first and then descends vertically to "z_offset_cm".
   - "z_offset_cm": vertical offset in cm relative to the target point (0 = right at the target; positive = above; negative = below).
3. DRAG (linear sweep from start to end, orientation locked):
   {"thought": "...", "action": "drag", "start_target": "...", "end_target": "...", "z_offset_cm": 0}
   (or explicit "start_view1", "start_view2", "end_view1", "end_view2").
4. GRIPPER (open or close parallel fingers; returns finger gap & whether an object is held):
   {"thought": "...", "action": "gripper", "state": "close"}   // or "open"
5. DONE (declare task complete ONLY after visually confirming completion in the latest images):
   {"thought": "...", "action": "done"}

General operating principles:
- Keep your internal reasoning concise (under 150 words) before emitting the JSON.
- Emit ONE atomic action per turn and ALWAYS trust the latest live images and proprioceptive gripper state over earlier history (e.g., if the gripper became CLOSED — EMPTY after moving, the object slipped out: open the gripper and re-grasp!).
- Standard pick-and-place flow:
  (a) Ensure gripper is OPEN (if CLOSED and empty, call gripper "open" first!).
  (b) Call `pinch` on the target object with "approach": "top", "z_offset_cm": 0.
  (c) Visually verify the fingers straddle the object (or its thin rim wall), then call `gripper` "close". Check feedback: if EMPTY GRASP, open the gripper and retry `pinch` slightly lower (e.g. "z_offset_cm": -2).
  (d) Once HOLDING OBJECT is confirmed, lift straight up with `click` ("target": "current", "approach": "direct", "z_offset_cm": 15).
  (e) Carry above the destination with `click` ("target": "<destination>", "approach": "top", "z_offset_cm": 10).
  (f) Inspect the fresh images: verify the HELD OBJECT itself (not only the TCP crosshair — remember a rim-grasped object hangs slightly off-center from TCP!) is directly above the destination. Lower gently if high (e.g. `click` "target": "current", "z_offset_cm": -5, or lateral fine-adjust), then call `gripper` "open".
  (g) Visually confirm the object rests stably at the goal, then call `done`.
"""


def render_cursor_overlay(
    batch: CameraBatch,
    state: TrackingState,
    epipolar_line_v2: Optional[tuple[tuple[int, int], tuple[int, int]]] = None,
    last_click_v1: Optional[np.ndarray] = None,
    draw_grid: bool = False,
) -> np.ndarray:
    """Render side-by-side dual-view image with crisp desktop-like cursor overlay on tracked tip(s)."""
    im1 = batch.view1.copy()
    im2 = batch.view2.copy()

    # Resize view2 height to match view1 if needed
    h1, w1 = im1.shape[:2]
    h2, w2 = im2.shape[:2]
    scale2 = 1.0
    if h2 != h1:
        scale2 = h1 / h2
        im2 = cv2.resize(im2, (int(round(w2 * scale2)), h1), interpolation=cv2.INTER_LINEAR)

    if draw_grid:
        for img in (im1, im2):
            hh, ww = img.shape[:2]
            overlay = img.copy()
            for tick in (200, 400, 600, 800):
                tx = int(round(tick * (ww - 1) / 1000.0))
                ty = int(round(tick * (hh - 1) / 1000.0))
                cv2.line(overlay, (tx, 0), (tx, hh - 1), (255, 255, 255), 1)
                cv2.line(overlay, (0, ty), (ww - 1, ty), (255, 255, 255), 1)
            cv2.addWeighted(overlay, 0.28, img, 0.72, 0, img)
            for tick in (200, 400, 600, 800):
                tx = int(round(tick * (ww - 1) / 1000.0))
                ty = int(round(tick * (hh - 1) / 1000.0))
                cv2.putText(img, str(tick), (tx - 12, hh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, str(tick), (tx - 12, hh - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 120), 1, cv2.LINE_AA)
                cv2.putText(img, str(tick), (3, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
                cv2.putText(img, str(tick), (3, ty + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 120), 1, cv2.LINE_AA)

    def _draw_crosshair(img: np.ndarray, pt: np.ndarray, color: tuple[int, int, int], label: str) -> None:
        x, y = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(img, (x, y), 7, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(img, (x, y), 6, color, 2, cv2.LINE_AA)
        cv2.line(img, (x - 12, y), (x + 12, y), color, 1, cv2.LINE_AA)
        cv2.line(img, (x, y - 12), (x, y + 12), color, 1, cv2.LINE_AA)
        cv2.putText(img, label, (x + 9, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, label, (x + 9, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)

    def _draw_dot(img: np.ndarray, pt: np.ndarray, color: tuple[int, int, int], label: str) -> None:
        x, y = int(round(pt[0])), int(round(pt[1]))
        cv2.circle(img, (x, y), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, (x, y), 3, color, -1, cv2.LINE_AA)
        cv2.putText(img, label, (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, label, (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, color, 1, cv2.LINE_AA)

    m = state.pixels.shape[0]
    if m == 4:
        if state.visibility[0] > 0.2:
            _draw_crosshair(im1, state.pixels[0:2], (40, 235, 90), "TCP")
        if state.visibility[2] > 0.2:
            _draw_crosshair(im2, state.pixels[2:4] * scale2, (40, 235, 90), "TCP")
    elif m in (8, 12):
        v2_off = 4 if m == 8 else 6
        tcp4 = state.tcp_pixels()
        tcp_vis = state.tcp_visibility()
        if state.visibility[0] > 0.2 and state.visibility[2] > 0.2:
            cv2.line(im1, tuple(np.round(state.pixels[0:2]).astype(int)), tuple(np.round(state.pixels[2:4]).astype(int)), (40, 235, 90), 2, cv2.LINE_AA)
        if state.visibility[0] > 0.2:
            _draw_dot(im1, state.pixels[0:2], (40, 235, 90), "L")
        if state.visibility[2] > 0.2:
            _draw_dot(im1, state.pixels[2:4], (40, 200, 255), "R")
        if m == 12 and state.visibility[4] > 0.2:
            _draw_dot(im1, state.pixels[4:6], (255, 220, 40), "W")
        if tcp_vis[0] > 0.15:
            _draw_crosshair(im1, tcp4[0:2], (40, 245, 90), "TCP")

        if state.visibility[v2_off] > 0.2 and state.visibility[v2_off + 2] > 0.2:
            cv2.line(im2, tuple(np.round(state.pixels[v2_off:v2_off + 2] * scale2).astype(int)), tuple(np.round(state.pixels[v2_off + 2:v2_off + 4] * scale2).astype(int)), (40, 235, 90), 2, cv2.LINE_AA)
        if state.visibility[v2_off] > 0.2:
            _draw_dot(im2, state.pixels[v2_off:v2_off + 2] * scale2, (40, 235, 90), "L")
        if state.visibility[v2_off + 2] > 0.2:
            _draw_dot(im2, state.pixels[v2_off + 2:v2_off + 4] * scale2, (40, 200, 255), "R")
        if m == 12 and state.visibility[v2_off + 4] > 0.2:
            _draw_dot(im2, state.pixels[v2_off + 4:v2_off + 6] * scale2, (255, 220, 40), "W")
        if tcp_vis[2] > 0.15:
            _draw_crosshair(im2, tcp4[2:4] * scale2, (40, 245, 90), "TCP")

    # Draw epipolar guidance line on View 2 if previous click was rejected as cross-view hallucination
    if epipolar_line_v2 is not None:
        p0 = (int(round(epipolar_line_v2[0][0] * scale2)), int(round(epipolar_line_v2[0][1] * scale2)))
        p1 = (int(round(epipolar_line_v2[1][0] * scale2)), int(round(epipolar_line_v2[1][1] * scale2)))
        cv2.line(im2, p0, p1, (255, 60, 60), 2, cv2.LINE_AA)
        cv2.putText(im2, "Epipolar Line (click on red line)", (10, h1 - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 60, 60), 1, cv2.LINE_AA)
    if last_click_v1 is not None:
        cx, cy = int(round(last_click_v1[0])), int(round(last_click_v1[1]))
        cv2.circle(im1, (cx, cy), 6, (255, 60, 60), 2, cv2.LINE_AA)

    # View banners
    cv2.rectangle(im1, (0, 0), (110, 22), (20, 35, 60), -1)
    cv2.putText(im1, "VIEW 1 (0..1000)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(im2, (0, 0), (110, 22), (20, 35, 60), -1)
    cv2.putText(im2, "VIEW 2 (0..1000)", (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    sep = np.full((h1, 4, 3), 240, dtype=np.uint8)
    return np.concatenate([im1, sep, im2], axis=1)


def parse_gui_command(text: str, raw_reasoning: str = "") -> GUICommand:
    """Robustly parse a JSON GUICommand emitted by a VLM / CUA (handles markdown fences, <think>, nested dicts)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    thought_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL)
    thought_prefix = thought_match.group(1).strip() if thought_match else ""
    full_reasoning = (raw_reasoning or thought_prefix).strip()

    # Extract last valid JSON object (preferring fenced json blocks)
    data = None
    for blob in (cleaned, text):
        if data is not None:
            break
        for pat in (r"```(?:json)?\s*(\{.*?\})\s*```", r"(\{.*\})"):
            for m in reversed(list(re.finditer(pat, blob, flags=re.DOTALL))):
                cand = re.sub(r",\s*([\}\]])", r"\1", m.group(1))
                try:
                    parsed = json.loads(cand)
                    if isinstance(parsed, dict) and "action" in parsed:
                        data = parsed
                        break
                except Exception:
                    continue
            if data is not None:
                break
    if data is None:
        raise ValueError(f"No valid GUI JSON object found in VLM response: {text[-240:]!r}")

    # Unwrap accidental nested action wrappers like {"thought": "...", "action": {"action": "click", ...}}
    outer_thought = str(data.get("thought", "") or "")
    if isinstance(data.get("action"), dict):
        inner = data["action"]
        merged = dict(data)
        merged.update(inner)
        data = merged

    action = str(data.get("action", "")).lower().strip()
    thought = str(data.get("thought", "") or outer_thought or thought_prefix)
    z_offset_cm = float(np.clip(float(data.get("z_offset_cm", 0.0) or 0.0), -12.0, 25.0))
    target_raw = data.get("target")
    target_str = str(target_raw).strip() if isinstance(target_raw, str) and target_raw.strip() else None

    def _opt_pt(val: Any) -> Optional[list[float]]:
        if isinstance(val, (list, tuple)) and len(val) == 2 and all(isinstance(v, (int, float)) for v in val):
            return [float(val[0]), float(val[1])]
        return None

    def _opt_pt_list(val: Any) -> Optional[list[list[float]]]:
        if (
            isinstance(val, (list, tuple))
            and len(val) >= 2
            and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in val)
        ):
            return [[float(x) for x in pt] for pt in val]
        return None

    if action == "click":
        v1 = _opt_pt(data.get("view1"))
        v2 = _opt_pt(data.get("view2"))
        if target_str is None and (v1 is None or v2 is None):
            raise ValueError(f"click requires either 'target' or both 'view1' and 'view2': {data}")
        approach = str(data.get("approach", "top" if (target_str and target_str.lower() != "current") else "direct")).lower()
        if approach not in ("top", "direct"):
            approach = "direct"
        return GUICommand(
            action="click",
            view1=v1,
            view2=v2,
            target=target_str,
            approach=approach,  # type: ignore[arg-type]
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "pinch":
        pv1 = _opt_pt_list(data.get("view1"))
        pv2 = _opt_pt_list(data.get("view2"))
        if target_str is None and (pv1 is None or pv2 is None):
            raise ValueError(f"pinch requires either 'target' or 2-point 'view1' & 'view2': {data}")
        approach = str(data.get("approach", "top")).lower()
        if approach not in ("top", "direct"):
            approach = "top"
        return GUICommand(
            action="pinch",
            pinch_view1=pv1,
            pinch_view2=pv2,
            target=target_str,
            approach=approach,  # type: ignore[arg-type]
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "drag":
        s_tgt = str(data["start_target"]).strip() if isinstance(data.get("start_target"), str) and data["start_target"].strip() else None
        e_tgt = str(data["end_target"]).strip() if isinstance(data.get("end_target"), str) and data["end_target"].strip() else None
        sv1 = _opt_pt(data.get("start_view1"))
        sv2 = _opt_pt(data.get("start_view2"))
        ev1 = _opt_pt(data.get("end_view1"))
        ev2 = _opt_pt(data.get("end_view2"))
        if (s_tgt is None and (sv1 is None or sv2 is None)) or (e_tgt is None and (ev1 is None or ev2 is None)):
            raise ValueError(f"drag requires start/end targets or coordinates: {data}")
        return GUICommand(
            action="drag",
            start_view1=sv1,
            start_view2=sv2,
            end_view1=ev1,
            end_view2=ev2,
            start_target=s_tgt,
            end_target=e_tgt,
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "gripper":
        state = str(data.get("state", "close")).lower()
        return GUICommand(
            action="gripper",
            gripper_state=("open" if "open" in state else "close"),
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "done":
        return GUICommand(action="done", thought=thought, raw_reasoning=full_reasoning, raw_text=text)
    raise ValueError(f"Unknown GUI action {action!r} in response: {data}")


def _encode_image_b64(img_rgb: np.ndarray, fmt: str = "PNG") -> str:
    pil = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _extract_bbox_from_parsed(parsed: Any) -> Optional[list[float]]:
    """Extract normalized [x1, y1, x2, y2] in [0..1000] from Qwen-VL dict or detection list."""
    def _valid(b: Any) -> bool:
        return isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)

    raw_box = None
    if isinstance(parsed, dict):
        for k in ("bbox_2d", "bbox", "box_2d", "box", "bbox_v1", "bbox_v2"):
            if _valid(parsed.get(k)):
                raw_box = parsed[k]
                break
        if raw_box is None:
            for v in parsed.values():
                if _valid(v):
                    raw_box = v
                    break
    elif isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, dict):
                cand = _extract_bbox_from_parsed(item)
                if cand is not None:
                    return cand
            elif _valid(item):
                raw_box = item
                break

    if raw_box is None:
        return None
    x1, y1, x2, y2 = [float(np.clip(float(v), 0.0, 1000.0)) for v in raw_box]
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


class BaseGUIAgent(ABC):
    """Abstract interface for any Computer-Use Agent / VLM producing 2D GUICommands."""

    @abstractmethod
    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
        gripper_status: Optional[str] = None,
    ) -> GUICommand:
        """Produce the next 2D GUI command given the cursor-annotated dual-view image."""


class OpenAICompatibleGUIAgent(BaseGUIAgent):
    """Works out-of-the-box with:
    - Local vLLM / SGLang serving Qwen3.5-VL, Qwen3.8, Qwen2.5-VL, UI-TARS, InternVL
    - OpenAI API (GPT-4o / GPT-5 / GPT-6)
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        temperature: float = 0.6,
        top_p: float = 0.95,
        presence_penalty: float = 0.5,
        repetition_penalty: float = 1.08,
        max_tokens: int = 2048,
        grounding_max_tokens: int = 1024,
        enable_thinking: Optional[bool] = None,
        extra_body: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        timeout: float = 180.0,
    ):
        from openai import OpenAI  # type: ignore

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.grounding_max_tokens = grounding_max_tokens
        self.enable_thinking = enable_thinking
        self.extra_body = extra_body
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.timeout = timeout
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self.last_vlm_time_s: float = 0.0
        self.last_prompt_text: str = ""
        self.last_raw_reasoning: str = ""
        self.last_raw_content: str = ""
        self.last_closeup_img: Optional[np.ndarray] = None

    @staticmethod
    def _extract_reasoning(msg) -> str:
        extra = getattr(msg, "model_extra", None) or {}
        return str(
            getattr(msg, "reasoning", None)
            or getattr(msg, "reasoning_content", None)
            or extra.get("reasoning")
            or extra.get("reasoning_content")
            or ""
        ).strip()

    def _build_completion_kwargs(
        self,
        messages: list[dict],
        think_flag: Optional[bool],
        max_tokens: int,
    ) -> dict:
        # Qwen3.5 thinking mode requires non-zero sampling (temp=0.6, top_p=0.95) to prevent CoT repetition loops;
        # non-thinking fallback stays crisp with temperature=0.0.
        use_think_sampling = (think_flag is not False) and (self.temperature > 0.0)
        kwargs: dict[str, Any] = dict(
            model=self.model,
            temperature=(self.temperature if use_think_sampling else 0.0),
            top_p=(self.top_p if use_think_sampling else 1.0),
            max_tokens=(max_tokens if think_flag is not False else min(512, max_tokens)),
            messages=messages,
            timeout=self.timeout,
        )
        if use_think_sampling and self.presence_penalty != 0.0:
            kwargs["presence_penalty"] = self.presence_penalty
        eb = dict(self.extra_body) if self.extra_body else {}
        if use_think_sampling and self.repetition_penalty > 1.0:
            eb.setdefault("repetition_penalty", self.repetition_penalty)
        if think_flag is not None:
            ctk = dict(eb.get("chat_template_kwargs", {}))
            ctk["enable_thinking"] = think_flag
            eb["chat_template_kwargs"] = ctk
        if eb:
            kwargs["extra_body"] = eb
        return kwargs

    def _call_json_single_image(
        self,
        img_rgb: np.ndarray,
        prompt: str,
        max_tokens: Optional[int] = None,
    ) -> tuple[Any, str, float]:
        """Query the SAME VLM on ONE clean un-annotated RGB image and parse JSON (bbox_2d / contact points)."""
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(img_rgb)}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        attempts = [self.enable_thinking, False] if self.enable_thinking is True else [self.enable_thinking]
        t0 = time.time()
        saved_reasoning = ""
        last_err: Optional[Exception] = None
        last_txt = ""
        tok_cap = max_tokens or self.grounding_max_tokens

        for think_flag in attempts:
            try:
                kwargs = self._build_completion_kwargs(messages, think_flag, max_tokens=tok_cap)
                resp = self.client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = (msg.content or "").strip()
                reasoning = self._extract_reasoning(msg)
                if reasoning and not saved_reasoning:
                    saved_reasoning = reasoning
                last_txt = content or reasoning
                cleaned = re.sub(r"<think>.*?</think>", "", last_txt, flags=re.DOTALL).strip()

                for blob in (cleaned, last_txt):
                    for pat in (
                        r"```(?:json)?\s*([\[\{].*?[\]\}])\s*```",
                        r"(\[[^\[\]]*\{.*?\}[^\[\]]*\])",
                        r"(\{.*\})",
                    ):
                        for m in reversed(list(re.finditer(pat, blob, flags=re.DOTALL))):
                            cand = re.sub(r",\s*([\}\]])", r"\1", m.group(1))
                            try:
                                return json.loads(cand), (saved_reasoning or reasoning), (time.time() - t0)
                            except Exception:
                                continue

                # Last-resort regex fallback for native Qwen-VL bbox_2d formatting
                bbox_m = re.findall(
                    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
                    cleaned or last_txt,
                )
                if bbox_m:
                    a, b, c, d = bbox_m[-1]
                    return (
                        {"bbox_2d": [float(a), float(b), float(c), float(d)]},
                        (saved_reasoning or reasoning),
                        (time.time() - t0),
                    )
            except Exception as exc:
                last_err = exc
                continue
        raise ValueError(f"Single-image JSON grounding failed ({last_err}): {last_txt[-200:]!r}")

    def ground_target_dual_view(
        self,
        query: str,
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        tau_epi: float = 0.22,
    ) -> dict[str, Any]:
        """100% generic dual-view native `bbox_2d` grounding + Proposition 3 SVD epipolar verification.

        Runs the EXACT SAME model on clean single camera frames (no gridlines, no cursor clutter)
        to preserve native Qwen-VL <5 px grounding accuracy, then checks 3D cross-view consistency
        using the probed Jacobian's SVD left nullspace. If inconsistent (e.g., visually identical
        duplicate objects), renders the green SVD epipolar line on clean View 2 and disambiguates.
        """
        q_clean = query.replace('"', "'").strip()
        p_single = (
            f'Locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000) of: "{q_clean}".\n'
            "Rules:\n"
            "- Strictly respect any spatial relation in the description (e.g., between two items, left/right, front/back).\n"
            "- If the description refers to the inside/interior of an open container, box the open top interior opening rather than the outer side walls.\n"
            "- If the description refers to a top surface, box the flat top surface.\n"
            'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
        )
        d1, r1, t1 = self._call_json_single_image(batch.view1, p_single)
        bbox1 = _extract_bbox_from_parsed(d1)
        if bbox1 is None:
            raise ValueError(f"View-1 grounding returned no valid bbox_2d for {query!r}: {d1!r}")

        d2, r2, t2 = self._call_json_single_image(batch.view2, p_single)
        bbox2 = _extract_bbox_from_parsed(d2)
        if bbox2 is None:
            raise ValueError(f"View-2 grounding returned no valid bbox_2d for {query!r}: {d2!r}")

        c1_px = norm1000_to_pixels([0.5 * (bbox1[0] + bbox1[2]), 0.5 * (bbox1[1] + bbox1[3])], batch.shape1)
        c2_px = norm1000_to_pixels([0.5 * (bbox2[0] + bbox2[2]), 0.5 * (bbox2[1] + bbox2[3])], batch.shape2)
        u0_tcp = state.tcp_pixels()
        epi = epipolar_consistency_check(J, np.concatenate([c1_px, c2_px]) - u0_tcp, tau_epi=tau_epi)

        disambig = False
        epi_seg = None
        t3 = 0.0
        r3 = ""
        if not epi.is_consistent:
            epi_seg = compute_epipolar_line_view2(u0_tcp, c1_px, epi.null_vector, batch.shape2)
            if epi_seg is not None:
                ann2 = batch.view2.copy()
                cv2.line(ann2, epi_seg[0], epi_seg[1], (30, 255, 60), 2, cv2.LINE_AA)
                p_epi = (
                    f'The bright green line passes directly through the exact 3D target "{q_clean}" in this view.\n'
                    f'There may be multiple similar objects; locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000) '
                    f'of ONLY the "{q_clean}" that lies ON or closest to the green line.\n'
                    'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
                )
                try:
                    d2_alt, r3, t3 = self._call_json_single_image(ann2, p_epi)
                    bbox2_alt = _extract_bbox_from_parsed(d2_alt)
                    if bbox2_alt is not None:
                        c2_alt = norm1000_to_pixels(
                            [0.5 * (bbox2_alt[0] + bbox2_alt[2]), 0.5 * (bbox2_alt[1] + bbox2_alt[3])],
                            batch.shape2,
                        )
                        epi_alt = epipolar_consistency_check(
                            J, np.concatenate([c1_px, c2_alt]) - u0_tcp, tau_epi=tau_epi
                        )
                        if epi_alt.residual < epi.residual:
                            bbox2, c2_px, epi, disambig = bbox2_alt, c2_alt, epi_alt, True
                except Exception:
                    pass

        return {
            "query": query,
            "bbox_v1": [round(v, 1) for v in bbox1],
            "bbox_v2": [round(v, 1) for v in bbox2],
            "center_v1_px": c1_px,
            "center_v2_px": c2_px,
            "center_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(c1_px, batch.shape1)],
            "center_v2_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(c2_px, batch.shape2)],
            "epipolar_residual": round(float(epi.residual), 4),
            "epipolar_consistent": bool(epi.is_consistent),
            "epipolar_disambiguated": bool(disambig),
            "epipolar_line_v2": (
                [[int(epi_seg[0][0]), int(epi_seg[0][1])], [int(epi_seg[1][0]), int(epi_seg[1][1])]]
                if epi_seg is not None
                else None
            ),
            "ground_time_s": round(float(t1 + t2 + t3), 2),
            "v1_reasoning": r1,
            "v2_reasoning": r2 + (f"\n[Epipolar Disambiguation]\n{r3}" if r3 else ""),
        }

    @staticmethod
    def build_som_grasp_candidates_and_sheet(
        view1_rgb: np.ndarray,
        bbox_v1: list[float],
        state: TrackingState,
        J: np.ndarray,
        tile_sz: int = 256,
    ) -> tuple[dict[str, dict[str, Any]], np.ndarray, dict[str, Any]]:
        """Generate 6 physically scale-accurate open-jaw grasp candidates (A..F) and a 2x3 visual sheet.

        100% zero-calibration & zero object-name hacks:
        - Uses only the grounded target `bbox_v1`, probed translation Jacobian `J_tcp`, and
          self-discovered fingertip half-span `L_f` to project exact physical open-finger landing
          positions `(L, R)` into View 1 pixels:
            A: center horizontal (across_body)
            B: center vertical   (across_body)
            C: left outer rim    (rim_wall, strictly radial: L outside, R inside)
            D: right outer rim   (rim_wall, strictly radial: L inside,  R outside)
            E: front/bottom rim  (rim_wall, strictly radial: one inside, one outside)
            F: back/top rim      (rim_wall, strictly radial: one inside, one outside)
        """
        h1, w1 = view1_rgb.shape[:2]
        bx1 = float(bbox_v1[0]) * (w1 - 1) / 1000.0
        by1 = float(bbox_v1[1]) * (h1 - 1) / 1000.0
        bx2 = float(bbox_v1[2]) * (w1 - 1) / 1000.0
        by2 = float(bbox_v1[3]) * (h1 - 1) / 1000.0
        c1_px = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float64)
        bw_px = max(bx2 - bx1, 12.0)
        bh_px = max(by2 - by1, 12.0)
        rx, ry = 0.5 * bw_px, 0.5 * bh_px

        J_tcp = extract_tcp_jacobian_4x3(J)
        J_xy = J_tcp[0:2, 0:2]
        L_f, _ = estimate_hand_lever_arms(J_tcp, state)
        jaw_m = 2.0 * L_f
        px_per_m_v1 = 0.5 * (
            float(np.linalg.norm(J_tcp[0:2, 0])) + float(np.linalg.norm(J_tcp[0:2, 1]))
        )
        jaw_half_px = max(L_f * max(px_per_m_v1, 10.0), 16.0)

        crop_r = int(
            np.clip(
                round(max(68.0, 0.72 * max(bw_px, bh_px) + 1.35 * jaw_half_px)),
                64,
                min(h1, w1) // 2 - 4,
            )
        )
        cx0 = int(np.clip(round(c1_px[0]) - crop_r, 0, w1 - 2 * crop_r))
        cy0 = int(np.clip(round(c1_px[1]) - crop_r, 0, h1 - 2 * crop_r))
        crop_side = 2 * crop_r
        base_tile = cv2.resize(
            view1_rgb[cy0:cy0 + crop_side, cx0:cx0 + crop_side],
            (tile_sz, tile_sz),
            interpolation=cv2.INTER_CUBIC,
        )

        scale = float(tile_sz) / float(crop_side)

        def _to_tile(pt_v1: np.ndarray) -> tuple[int, int]:
            return (
                int(round((float(pt_v1[0]) - cx0) * scale)),
                int(round((float(pt_v1[1]) - cy0) * scale)),
            )

        def _make_candidate(
            key: str,
            label: str,
            grasp_type: str,
            center_v1: np.ndarray,
            axis_v1: np.ndarray,
        ) -> dict[str, Any]:
            dxy_u = np.linalg.solve(J_xy, axis_v1)
            dxy_u = dxy_u / (float(np.linalg.norm(dxy_u)) + 1e-9)
            half_span_v1 = J_xy @ (L_f * dxy_u)
            if float(np.dot(half_span_v1, axis_v1)) < 0.0:
                dxy_u = -dxy_u
                half_span_v1 = -half_span_v1
            pL = center_v1 - half_span_v1
            pR = center_v1 + half_span_v1
            dxy_shift = np.linalg.solve(J_xy, center_v1 - c1_px)
            return {
                "key": key,
                "label": label,
                "grasp_type": grasp_type,
                "center_v1_px": center_v1.astype(np.float64),
                "pt1_v1_px": pL.astype(np.float64),
                "pt2_v1_px": pR.astype(np.float64),
                "dxy_unit": dxy_u.astype(np.float64),
                "dxy_shift": dxy_shift.astype(np.float64),
            }

        specs = [
            ("A", "A: CENTER HORIZ", "across_body", c1_px.copy(), np.array([1.0, 0.0])),
            ("B", "B: CENTER VERT", "across_body", c1_px.copy(), np.array([0.0, 1.0])),
            ("C", "C: LEFT RIM", "rim_wall", np.array([c1_px[0] - 0.90 * rx, c1_px[1] - 0.05 * ry]), np.array([1.0, 0.0])),
            ("D", "D: RIGHT RIM", "rim_wall", np.array([c1_px[0] + 0.90 * rx, c1_px[1] - 0.05 * ry]), np.array([1.0, 0.0])),
            ("E", "E: FRONT RIM", "rim_wall", np.array([c1_px[0], c1_px[1] + 0.58 * ry]), np.array([0.0, 1.0])),
            ("F", "F: BACK RIM", "rim_wall", np.array([c1_px[0], c1_px[1] - 0.72 * ry]), np.array([0.0, 1.0])),
        ]
        candidates: dict[str, dict[str, Any]] = {}
        tiles: list[np.ndarray] = []

        t_bx1, t_by1 = _to_tile(np.array([bx1, by1]))
        t_bx2, t_by2 = _to_tile(np.array([bx2, by2]))

        for key, label, gtype, c_v1, ax_v1 in specs:
            cand = _make_candidate(key, label, gtype, c_v1, ax_v1)
            candidates[key] = cand

            tile = base_tile.copy()
            # Thin cyan target box so the exact grounded object is unmistakable
            cv2.rectangle(tile, (t_bx1, t_by1), (t_bx2, t_by2), (40, 220, 255), 1, cv2.LINE_AA)

            pL_t = _to_tile(cand["pt1_v1_px"])
            pR_t = _to_tile(cand["pt2_v1_px"])
            c_t = _to_tile(cand["center_v1_px"])

            # High-contrast physical open-jaw L--R bar + midpoint X
            cv2.line(tile, pL_t, pR_t, (15, 15, 15), 5, cv2.LINE_AA)
            cv2.line(tile, pL_t, pR_t, (255, 55, 55), 3, cv2.LINE_AA)
            # Midpoint X marker (where fingers close together)
            cv2.line(tile, (c_t[0] - 5, c_t[1] - 5), (c_t[0] + 5, c_t[1] + 5), (255, 235, 60), 2, cv2.LINE_AA)
            cv2.line(tile, (c_t[0] - 5, c_t[1] + 5), (c_t[0] + 5, c_t[1] - 5), (255, 235, 60), 2, cv2.LINE_AA)
            for pt_t, flbl in ((pL_t, "L"), (pR_t, "R")):
                cv2.circle(tile, pt_t, 8, (15, 15, 15), -1, cv2.LINE_AA)
                cv2.circle(tile, pt_t, 6, (255, 55, 55), -1, cv2.LINE_AA)
                cv2.circle(tile, pt_t, 6, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(
                    tile,
                    flbl,
                    (pt_t[0] - 4, pt_t[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            # Bold panel header badge
            cv2.rectangle(tile, (0, 0), (tile_sz, 24), (16, 22, 34), -1)
            badge_col = (120, 240, 255) if gtype == "across_body" else (255, 210, 100)
            cv2.putText(tile, label, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, badge_col, 1, cv2.LINE_AA)
            tiles.append(tile)

        sep = 4
        sheet_h = 2 * tile_sz + sep
        sheet_w = 3 * tile_sz + 2 * sep
        sheet = np.full((sheet_h, sheet_w, 3), 24, dtype=np.uint8)
        for idx, tile in enumerate(tiles):
            r_i, c_i = divmod(idx, 3)
            y0 = r_i * (tile_sz + sep)
            x0 = c_i * (tile_sz + sep)
            sheet[y0:y0 + tile_sz, x0:x0 + tile_sz] = tile

        obj_w_cm = bw_px / max(px_per_m_v1, 10.0) * 100.0
        obj_h_cm = bh_px / max(px_per_m_v1, 10.0) * 100.0
        meta = {
            "crop_box_v1_px": [cx0, cy0, cx0 + crop_side, cy0 + crop_side],
            "jaw_open_cm": round(jaw_m * 100.0, 2),
            "obj_footprint_cm": [round(obj_w_cm, 1), round(obj_h_cm, 1)],
        }
        return candidates, sheet, meta

    def ground_pinch_contacts_closeup(
        self,
        query: str,
        bbox_v1: list[float],
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
    ) -> dict[str, Any]:
        """Option B (Free Open-Jaw VLM Grounding): show ONE tight close-up with ONLY the thin cyan
        target box + self-calibrated cyan `MAX JAW OPENING` ruler (zero pre-drawn candidates), and ask
        the VLM to freely output full-span open-jaw fingertip positions `(pt1, pt2)`.
        """
        h1, w1 = batch.shape1
        bx1 = float(bbox_v1[0]) * (w1 - 1) / 1000.0
        by1 = float(bbox_v1[1]) * (h1 - 1) / 1000.0
        bx2 = float(bbox_v1[2]) * (w1 - 1) / 1000.0
        by2 = float(bbox_v1[3]) * (h1 - 1) / 1000.0
        c1_px = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float64)
        bw_px = max(bx2 - bx1, 12.0)
        bh_px = max(by2 - by1, 12.0)

        J_tcp = extract_tcp_jacobian_4x3(J)
        L_f, _ = estimate_hand_lever_arms(J_tcp, state)
        jaw_m = 2.0 * L_f
        px_per_m_v1 = 0.5 * (
            float(np.linalg.norm(J_tcp[0:2, 0])) + float(np.linalg.norm(J_tcp[0:2, 1]))
        )
        jaw_half_px = max(L_f * max(px_per_m_v1, 10.0), 16.0)

        # Tight target-centered crop that still leaves room for outer fingertip on rim grasps
        crop_r = int(
            np.clip(
                round(max(68.0, 0.72 * max(bw_px, bh_px) + 1.30 * jaw_half_px)),
                64,
                min(h1, w1) // 2 - 4,
            )
        )
        cx0 = int(np.clip(round(c1_px[0]) - crop_r, 0, w1 - 2 * crop_r))
        cy0 = int(np.clip(round(c1_px[1]) - crop_r, 0, h1 - 2 * crop_r))
        crop_side = 2 * crop_r
        crop_sz = 384
        crop_hi = cv2.resize(
            batch.view1[cy0:cy0 + crop_side, cx0:cx0 + crop_side],
            (crop_sz, crop_sz),
            interpolation=cv2.INTER_CUBIC,
        )

        # Highlight ONLY the already-grounded target bbox in thin cyan (prevents jumping to duplicate neighbors)
        sc = float(crop_sz) / float(crop_side)
        cv2.rectangle(
            crop_hi,
            (int(round((bx1 - cx0) * sc)), int(round((by1 - cy0) * sc))),
            (int(round((bx2 - cx0) * sc)), int(round((by2 - cy0) * sc))),
            (40, 220, 255),
            2,
            cv2.LINE_AA,
        )

        # Self-calibrated physical max jaw opening ruler (purely from probed J_tcp & L_f)
        jaw_px_crop = int(np.clip(round(jaw_m * max(px_per_m_v1, 10.0) * sc), 18, 280))
        jaw_norm_crop = int(round(jaw_px_crop * 1000.0 / float(crop_sz)))
        pill_w = min(crop_sz - 12, max(jaw_px_crop + 24, 185))
        cv2.rectangle(crop_hi, (6, 6), (6 + pill_w, 44), (16, 24, 38), -1)
        cv2.rectangle(crop_hi, (6, 6), (6 + pill_w, 44), (60, 220, 255), 1)
        x_bar0, x_bar1, y_bar = 14, 14 + jaw_px_crop, 20
        cv2.line(crop_hi, (x_bar0, y_bar), (x_bar1, y_bar), (60, 240, 255), 3, cv2.LINE_AA)
        cv2.line(crop_hi, (x_bar0, y_bar - 5), (x_bar0, y_bar + 5), (60, 240, 255), 2, cv2.LINE_AA)
        cv2.line(crop_hi, (x_bar1, y_bar - 5), (x_bar1, y_bar + 5), (60, 240, 255), 2, cv2.LINE_AA)
        cv2.putText(
            crop_hi,
            f"MAX JAW OPENING ({jaw_m * 100:.1f} cm)",
            (12, 39),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 245, 255),
            1,
            cv2.LINE_AA,
        )
        self.last_closeup_img = crop_hi

        q_clean = query.replace('"', "'").strip()
        J_xy = J_tcp[0:2, 0:2]
        obj_w_cm = float(np.linalg.norm(np.linalg.lstsq(J_xy, np.array([bw_px, 0.0]), rcond=None)[0])) * 100.0
        obj_h_cm = float(np.linalg.norm(np.linalg.lstsq(J_xy, np.array([0.0, bh_px]), rcond=None)[0])) * 100.0
        min_dim_cm = min(obj_w_cm, obj_h_cm)
        max_dim_cm = max(obj_w_cm, obj_h_cm)
        aspect = max_dim_cm / max(min_dim_cm, 0.1)
        jaw_cm = jaw_m * 100.0
        fits_narrow = (min_dim_cm <= jaw_cm + 0.8) or (aspect >= 1.65 and min_dim_cm <= 1.25 * jaw_cm)

        if fits_narrow:
            geom_hint = (
                f'Because the narrowest dimension (~{min_dim_cm:.1f} cm) fits across the open jaw (~{jaw_cm:.1f} cm, '
                f'cyan bar length ≈ {jaw_norm_crop}/1000), choose grasp_type="across_body" and place "pt1" and "pt2" '
                f'at the TWO OPEN FINGERTIP LANDING POSITIONS on opposite outer sides across that narrowest width '
                f'(midpoint at the object center, distance between pt1 and pt2 ≈ {jaw_norm_crop}/1000).'
            )
        else:
            geom_hint = (
                f'Because BOTH width (~{obj_w_cm:.1f} cm) AND height (~{obj_h_cm:.1f} cm) exceed the open jaw '
                f'(~{jaw_cm:.1f} cm), the cyan-boxed object CANNOT fit across its middle — choose grasp_type="rim_wall".\n'
                f'Pick ONE unobstructed outer rim wall of ONLY the cyan-boxed object (preferring left, right, or front '
                f'rim away from neighboring objects and the robot arm), and place "pt1" and "pt2" as the TWO OPEN '
                f'FINGERTIP LANDING POSITIONS spaced ~{jaw_norm_crop}/1000 apart:\n'
                f'- Place "pt1" clearly INSIDE the hollow interior of the cyan-boxed object;\n'
                f'- Place "pt2" clearly OUTSIDE that same outer rim wall in empty open space;\n'
                f'- The line pt1->pt2 MUST cross that rim wall PERPENDICULARLY (radially, NEVER tangentially along the rim), '
                f'so the midpoint (pt1+pt2)/2 lies right on the thin rim wall.'
            )

        p_free = (
            f'This close-up highlights the target "{q_clean}" with a cyan bounding box. Ignore similar objects outside '
            f'the cyan box (only avoid colliding with them).\n'
            f'Measured scale from robot Jacobian: cyan box ≈ {obj_w_cm:.1f} cm wide x {obj_h_cm:.1f} cm tall; '
            f'top-left cyan bar = OPEN JAW SPAN ({jaw_cm:.1f} cm ≈ {jaw_norm_crop} units in 0..1000).\n'
            f'Geometry guidance: {geom_hint}\n'
            f'Reason concisely in under 100 words, then output ONLY JSON with the two OPEN fingertip positions '
            f'(integers 0..1000 inside this close-up):\n'
            '{"grasp_type": "across_body"|"rim_wall", "pt1": [x1, y1], "pt2": [x2, y2]}'
        )
        d_crop, r_crop, t_crop = self._call_json_single_image(crop_hi, p_free)

        grasp_type = "across_body" if fits_narrow else "rim_wall"
        pa, pb = [350.0, 500.0], [650.0, 500.0]
        if isinstance(d_crop, dict):
            raw_gt = str(d_crop.get("grasp_type", "")).lower().strip()
            if raw_gt in ("across_body", "rim_wall"):
                grasp_type = raw_gt
            c_a = d_crop.get("pt1") or d_crop.get("L") or d_crop.get("p1") or d_crop.get("point1")
            c_b = d_crop.get("pt2") or d_crop.get("R") or d_crop.get("p2") or d_crop.get("point2")
            if isinstance(c_a, (list, tuple)) and len(c_a) == 2 and isinstance(c_b, (list, tuple)) and len(c_b) == 2:
                pa = [float(c_a[0]), float(c_a[1])]
                pb = [float(c_b[0]), float(c_b[1])]

        p1_v1 = np.array([
            cx0 + np.clip(pa[0], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
            cy0 + np.clip(pa[1], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
        ], dtype=np.float64)
        p2_v1 = np.array([
            cx0 + np.clip(pb[0], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
            cy0 + np.clip(pb[1], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
        ], dtype=np.float64)

        return {
            "pinch_mode": "free",
            "grasp_type": grasp_type,
            "fits_narrow_geom": bool(fits_narrow),
            "pt1_v1_px": p1_v1,
            "pt2_v1_px": p2_v1,
            "pt1_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(p1_v1, (h1, w1))],
            "pt2_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(p2_v1, (h1, w1))],
            "crop_box_v1_px": [cx0, cy0, cx0 + crop_side, cy0 + crop_side],
            "jaw_bar_px_crop": jaw_px_crop,
            "jaw_open_cm": round(jaw_cm, 2),
            "obj_footprint_cm": [round(obj_w_cm, 1), round(obj_h_cm, 1)],
            "closeup_time_s": round(float(t_crop), 2),
            "closeup_reasoning": r_crop,
        }

    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
        gripper_status: Optional[str] = None,
    ) -> GUICommand:
        hist_str = "\n".join(f"- {h}" for h in history[-10:]) if history else "(none yet — initial observation)"

        cursor_info = ""
        if batch is not None and state is not None:
            tcp4 = state.tcp_pixels()
            c1 = pixels_to_norm1000(tcp4[0:2], batch.shape1)
            c2 = pixels_to_norm1000(tcp4[2:4], batch.shape2)
            cursor_info = (
                f"Current gripper TCP cursor: VIEW 1 = [{int(round(c1[0]))}, {int(round(c1[1]))}], "
                f"VIEW 2 = [{int(round(c2[0]))}, {int(round(c2[1]))}] (in [0..1000]).\n"
            )
        grip_line = f"Current gripper state: {gripper_status}\n" if gripper_status else ""

        user_text = (
            f"Task instruction: {instruction}\n"
            f"{cursor_info}"
            f"{grip_line}"
            f"Execution history:\n{hist_str}\n"
            "Look carefully at the latest dual-view images and gripper state, then emit the single next 2D GUI JSON action."
        )
        self.last_prompt_text = user_text

        # Split side-by-side prompt_image cleanly into TWO separate native images (VIEW 1 & VIEW 2)
        if batch is not None and prompt_image.shape[1] >= batch.shape1[1] * 2:
            w1 = batch.shape1[1]
            sep_w = max(0, prompt_image.shape[1] - w1 - batch.shape2[1])
            im1_rgb = prompt_image[:, :w1]
            im2_rgb = prompt_image[:, w1 + sep_w:]
            user_content = [
                {"type": "text", "text": "Image 1 — VIEW 1 (front view):"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(im1_rgb)}"}},
                {"type": "text", "text": "Image 2 — VIEW 2 (side view):"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(im2_rgb)}"}},
            ]
            if batch.wrist is not None:
                user_content.extend([
                    {"type": "text", "text": "Image 3 — WRIST VIEW (close-up eye-in-hand camera looking directly between the fingers):"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(batch.wrist)}"}},
                ])
            user_content.append({"type": "text", "text": user_text})
        else:
            b64 = _encode_image_b64(prompt_image)
            user_content = [
                {"type": "text", "text": user_text},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]

        attempts = [self.enable_thinking, False] if self.enable_thinking is True else [self.enable_thinking]
        t0 = time.time()
        saved_reasoning = ""
        last_err: Optional[Exception] = None
        last_content = ""

        for think_flag in attempts:
            req_msgs = messages
            # If thinking hit token limit before emitting JSON, carry the model's OWN partial reasoning
            # into the non-thinking completion so its visual conclusions are never discarded!
            if think_flag is False and saved_reasoning:
                req_msgs = list(messages) + [
                    {"role": "assistant", "content": f"Reasoning summary:\n{saved_reasoning[-1400:]}"},
                    {"role": "user", "content": "Now output ONLY the single valid JSON action object matching your reasoning above."},
                ]
            kwargs = self._build_completion_kwargs(req_msgs, think_flag, max_tokens=self.max_tokens)
            resp = self.client.chat.completions.create(**kwargs)
            msg = resp.choices[0].message
            content = (msg.content or "").strip()
            reasoning = self._extract_reasoning(msg)
            if reasoning and not saved_reasoning:
                saved_reasoning = reasoning
            last_content = content

            try:
                cmd = parse_gui_command(content or reasoning, raw_reasoning=saved_reasoning or reasoning)
                self.last_vlm_time_s = time.time() - t0
                self.last_raw_reasoning = cmd.raw_reasoning
                self.last_raw_content = content
                return cmd
            except Exception as exc:
                last_err = exc
                continue

        self.last_vlm_time_s = time.time() - t0
        self.last_raw_reasoning = saved_reasoning
        self.last_raw_content = last_content
        raise ValueError(f"Failed to parse GUI command ({last_err}); raw_content={last_content[-200:]!r}")


class AnthropicGUIAgent(BaseGUIAgent):
    """Claude Computer-Use / Claude Vision backend."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        max_tokens: int = 512,
    ):
        import anthropic  # type: ignore

        self.model = model
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(api_key=api_key)

    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
        gripper_status: Optional[str] = None,
    ) -> GUICommand:
        b64 = _encode_image_b64(prompt_image)
        hist_str = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none yet)"
        grip_line = f"Gripper: {gripper_status}\n" if gripper_status else ""
        user_text = f"Task: {instruction}\n{grip_line}History:\n{hist_str}\nEmit the next JSON GUI command."
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        {"type": "text", "text": user_text},
                    ],
                }
            ],
        )
        text = "".join(block.text for block in resp.content if getattr(block, "type", "") == "text")
        return parse_gui_command(text)


class ScriptedNoisyGUIAgent(BaseGUIAgent):
    """Deterministic / noisy GUI agent for simulation unit tests & Theorem 2 / Prop 3 benchmarks.

    Queries the simulator ONLY for target object 2D pixel locations (simulating a CUA with
    configurable click noise `click_noise_px` and optional deliberate cross-view hallucination!).
    """

    def __init__(
        self,
        env,
        script: list[dict],
        click_noise_px: float = 0.0,
        seed: int = 42,
    ):
        self.env = env
        self.script = script
        self.click_noise_px = click_noise_px
        self.rng = np.random.default_rng(seed)
        self._idx = 0

    def _noisy_norm(self, pt_px: np.ndarray, shape: tuple[int, int]) -> list[float]:
        noisy = pt_px + self.rng.normal(0.0, self.click_noise_px, size=2)
        return pixels_to_norm1000(noisy, shape).tolist()

    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
        gripper_status: Optional[str] = None,
    ) -> GUICommand:
        if self._idx >= len(self.script):
            return GUICommand(action="done", thought="Script completed.")
        step = self.script[self._idx]
        self._idx += 1

        assert batch is not None
        act = step["action"]
        if act == "click":
            p1, p2 = self.env.project_point_both_views(step["target_3d"])
            # Optional deliberate hallucination in View 2 to test SVD epipolar rejection!
            if "hallucinate_v2_offset_px" in step:
                p2 = p2 + np.asarray(step["hallucinate_v2_offset_px"], dtype=np.float64)
            return GUICommand(
                action="click",
                view1=self._noisy_norm(p1, batch.shape1),
                view2=self._noisy_norm(p2, batch.shape2),
                thought=step.get("thought", "Click 2D projection of target."),
            )
        if act == "pinch":
            pts_3d = step["grasp_points_3d"]  # [left_3d, right_3d]
            l1, l2 = self.env.project_point_both_views(pts_3d[0])
            r1, r2 = self.env.project_point_both_views(pts_3d[1])
            return GUICommand(
                action="pinch",
                pinch_view1=[self._noisy_norm(l1, batch.shape1), self._noisy_norm(r1, batch.shape1)],
                pinch_view2=[self._noisy_norm(l2, batch.shape2), self._noisy_norm(r2, batch.shape2)],
                approach=step.get("approach", "top"),
                thought=step.get("thought", "Pinch target object."),
            )
        if act == "drag":
            s1, s2 = self.env.project_point_both_views(step["start_3d"])
            e1, e2 = self.env.project_point_both_views(step["end_3d"])
            return GUICommand(
                action="drag",
                start_view1=self._noisy_norm(s1, batch.shape1),
                start_view2=self._noisy_norm(s2, batch.shape2),
                end_view1=self._noisy_norm(e1, batch.shape1),
                end_view2=self._noisy_norm(e2, batch.shape2),
                thought=step.get("thought", "Drag from start to end."),
            )
        if act == "gripper":
            return GUICommand(action="gripper", gripper_state=step["state"], thought="Toggle gripper.")
        return GUICommand(action="done", thought="Done.")
