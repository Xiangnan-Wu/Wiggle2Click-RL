"""Unified Computer-Use Agent (CUA) / VLM prompting, cursor overlay rendering, and model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import io
import json
import re
import time
from typing import Optional
import cv2
import numpy as np
from PIL import Image

from wiggle2click.geometry import pixels_to_norm1000
from wiggle2click.types import CameraBatch, GUICommand, TrackingState


SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you are shown TWO separate uncalibrated RGB camera images: Image 1 (VIEW 1) and Image 2 (VIEW 2).
- Coordinates in EACH image independently use normalized integers in [0, 1000] x [0, 1000]:
  (0, 0) is top-left of that image; (1000, 1000) is bottom-right of that image. Grid lines mark 200, 400, 600, 800.
- The green crosshair (TCP) marks the robot gripper's current tip center; L and R dots mark the two parallel fingers (max jaw opening ~8 cm).
- You do NOT need 3D coordinates, camera calibration, or Euler angles. Operate the robot strictly with 2D screen coordinates!

Respond with a single concise JSON object (inside ```json ... ```) matching ONE of these 5 atomic GUI actions (keep "thought" to 1 short sentence):
1. Move gripper center (TCP) to the 3D point seen at [u1, v1] in VIEW 1 and [u2, v2] in VIEW 2 (orientation locked):
   {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2], "approach": "top", "z_offset_cm": 0}
   - "approach": "top" AUTOMATICALLY hovers safely above the point first and then descends vertically onto the point.
   - "z_offset_cm": vertical offset in cm relative to the clicked point. Use 0 to reach directly onto an object to grasp it! Use positive values (e.g. 14) ONLY when you want to stay lifted in mid-air (lifting a held object up or carrying it above a target).
2. Align both parallel fingers (4-DoF position + yaw rotation) onto two 2D contact points in each view:
   {"thought": "...", "action": "pinch", "view1": [[uL1, vL1], [uR1, vR1]], "view2": [[uL2, vL2], [uR2, vR2]], "approach": "top", "z_offset_cm": 0}
3. Drag linearly from a start point to an end point (orientation locked):
   {"thought": "...", "action": "drag", "start_view1": [u1, v1], "start_view2": [u2, v2], "end_view1": [u1, v1], "end_view2": [u2, v2], "z_offset_cm": 0}
4. Open or close the gripper (returns finger gap & whether an object is held):
   {"thought": "...", "action": "gripper", "state": "open"}   // or "close"
5. Declare task complete (ONLY after visually verifying completion in the latest images):
   {"thought": "...", "action": "done"}

General operating principles:
- Ensure your VIEW 1 and VIEW 2 coordinates point to the SAME physical 3D spot. If rejected by the epipolar check, a red line appears in VIEW 2: re-click along that red line.
- To pick up an object: (a) with gripper OPEN, click or pinch directly onto a graspable part with "approach": "top" and "z_offset_cm": 0 (if an object is wider than 8 cm, click/pinch one thin side wall/rim rather than its hollow center); (b) call gripper "close" and CHECK the feedback — if it says EMPTY GRASP, open the gripper, re-align lower/closer at z_offset_cm=0 (or -2), and retry; (c) once OBJECT GRASPED is confirmed, lift with click(..., z_offset_cm=14), carry above destination with click(..., z_offset_cm=10), lower if needed, and call gripper "open".
- Each turn you receive fresh images after execution: trust the visual evidence and gripper feedback rather than assuming a step succeeded.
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
        if state.visibility[0] > 0.2:
            _draw_dot(im1, state.pixels[0:2], (40, 235, 90), "L")
        if state.visibility[2] > 0.2:
            _draw_dot(im1, state.pixels[2:4], (40, 200, 255), "R")
        if m == 12 and state.visibility[4] > 0.2:
            _draw_dot(im1, state.pixels[4:6], (255, 220, 40), "W")
        if tcp_vis[0] > 0.15:
            _draw_crosshair(im1, tcp4[0:2], (40, 245, 90), "TCP")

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
    """Robustly parse a JSON GUICommand emitted by a VLM / CUA (handles markdown fences & <think>)."""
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

    action = str(data.get("action", "")).lower().strip()
    thought = str(data.get("thought", "") or thought_prefix)
    z_offset_cm = float(np.clip(float(data.get("z_offset_cm", 0.0) or 0.0), -10.0, 25.0))

    if action == "click":
        return GUICommand(
            action="click",
            view1=[float(v) for v in data["view1"]],
            view2=[float(v) for v in data["view2"]],
            approach=str(data.get("approach", "direct")).lower(),  # type: ignore[arg-type]
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "pinch":
        return GUICommand(
            action="pinch",
            pinch_view1=[[float(x) for x in pt] for pt in data["view1"]],
            pinch_view2=[[float(x) for x in pt] for pt in data["view2"]],
            approach=str(data.get("approach", "top")).lower(),  # type: ignore[arg-type]
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action == "drag":
        return GUICommand(
            action="drag",
            start_view1=[float(v) for v in data["start_view1"]],
            start_view2=[float(v) for v in data["start_view2"]],
            end_view1=[float(v) for v in data["end_view1"]],
            end_view2=[float(v) for v in data["end_view2"]],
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
        temperature: float = 0.0,
        max_tokens: int = 2048,
        enable_thinking: Optional[bool] = None,
        extra_body: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        timeout: float = 180.0,
    ):
        from openai import OpenAI  # type: ignore

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.extra_body = extra_body
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.timeout = timeout
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self.last_vlm_time_s: float = 0.0
        self.last_prompt_text: str = ""
        self.last_raw_reasoning: str = ""
        self.last_raw_content: str = ""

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

    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
    ) -> GUICommand:
        b64 = _encode_image_b64(prompt_image)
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

        user_text = (
            f"Task instruction: {instruction}\n"
            f"{cursor_info}"
            f"Execution history:\n{hist_str}\n"
            "Look carefully at the latest dual-view image and emit the single next 2D GUI JSON action."
        )
        self.last_prompt_text = user_text

        # Split side-by-side prompt_image cleanly into TWO separate native images (VIEW 1 & VIEW 2)
        # so VLMs pre-trained with per-image [0..1000] grounding (e.g. Qwen3.5-VL) retain full accuracy!
        if batch is not None and prompt_image.shape[1] >= batch.shape1[1] * 2:
            w1 = batch.shape1[1]
            sep_w = max(0, prompt_image.shape[1] - w1 - batch.shape2[1])
            im1_rgb = prompt_image[:, :w1]
            im2_rgb = prompt_image[:, w1 + sep_w:]
            user_content = [
                {"type": "text", "text": "Image 1 — VIEW 1 (coordinates [0..1000] x [0..1000]):"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(im1_rgb)}"}},
                {"type": "text", "text": "Image 2 — VIEW 2 (coordinates [0..1000] x [0..1000]):"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(im2_rgb)}"}},
                {"type": "text", "text": user_text},
            ]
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
            kwargs: dict = dict(
                model=self.model,
                temperature=self.temperature,
                max_tokens=(self.max_tokens if think_flag is not False else min(512, self.max_tokens)),
                messages=messages,
                timeout=self.timeout,
            )
            eb = dict(self.extra_body) if self.extra_body else {}
            if think_flag is not None:
                ctk = dict(eb.get("chat_template_kwargs", {}))
                ctk["enable_thinking"] = think_flag
                eb["chat_template_kwargs"] = ctk
            if eb:
                kwargs["extra_body"] = eb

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
    ) -> GUICommand:
        b64 = _encode_image_b64(prompt_image)
        hist_str = "\n".join(f"- {h}" for h in history[-8:]) if history else "(none yet)"
        user_text = f"Task: {instruction}\nHistory:\n{hist_str}\nEmit the next JSON GUI command."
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
