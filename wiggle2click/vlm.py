"""Unified Computer-Use Agent (CUA) / VLM prompting, cursor overlay rendering, and model backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from concurrent.futures import ThreadPoolExecutor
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
from wiggle2click.planner_format import PlannerFormatError, parse_planner_output
from wiggle2click.types import CameraBatch, GUICommand, TrackingState


SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you receive TWO fixed uncalibrated RGB camera images — Image 1 (VIEW 1) and Image 2 (VIEW 2) — plus an optional Image 3 (WRIST VIEW, close-up eye-in-hand camera looking directly between the two fingers), along with the current gripper TCP cursor coordinates and proprioceptive gripper state (OPEN / CLOSED and finger gap in cm).
- The green crosshair (TCP) marks the gripper center; L and R dots connected by a green bar mark the two parallel fingers (max jaw opening ~8 cm); the yellow dot W connected to TCP by a yellow stem marks the wrist handle (showing which side the wrist sits on relative to the fingertips).
- Use WRIST VIEW (when shown) to closely verify pre-grasp alignment and whether an object is truly held between the fingers; use VIEW 1 and VIEW 2 for scene layout and targets.
- You do NOT need 3D coordinates, camera calibration, or Euler angles. Operate the robot strictly through 2D GUI actions!
- For any action that accepts a "target" description, our built-in visual grounder locates its exact 2D bounding box in both clean fixed views and verifies 3D cross-view consistency automatically. Always write clear, unambiguous target descriptions that preserve spatial qualifiers (e.g., "the object between X and Y", "the left container", "the open interior of the container").

Respond with ONE concise JSON object (inside ```json ... ```) matching ONE of these 5 atomic GUI actions (keep "thought" to 1 short sentence):
1. PINCH (4-DoF top-down position + yaw alignment — USE THIS TO GRASP TABLETOP OBJECTS FROM ABOVE):
   {"thought": "...", "action": "pinch", "target": "<clear object description>", "approach": "top", "z_offset_cm": 0}
   - Automatically grounds the object in both views, checks its physical size vs the 8 cm jaw, and aligns both fingers onto valid grasp points (across the narrow width of a narrow object, OR straddling one thin side rim wall of a hollow object wider than 8 cm).
   - You may alternatively specify explicit normalized [0..1000] fingertip pairs: "view1": [[uL1, vL1], [uR1, vR1]], "view2": [[uL2, vL2], [uR2, vR2]].
2. CLICK (3-DoF TCP translation, current gripper orientation LOCKED — USE THIS TO APPROACH, LIFT, CARRY, PLACE, OR FINE-ADJUST):
   - Move onto or above a named target/handle/surface (when `"approach": "top"`, automatically pre-stages 11 cm back along the current wrist handle W ray before sliding straight in — so when W is above TCP it approaches from above, and when W is tilted to the right of TCP it approaches horizontally from the right!):
     {"thought": "...", "action": "click", "target": "<destination / handle / surface description>", "approach": "top", "z_offset_cm": 0}
   - Lift straight up or lower straight down at the CURRENT gripper position (no re-grounding):
     {"thought": "...", "action": "click", "target": "current", "approach": "direct", "z_offset_cm": 15}
   - Fine-adjust to explicit normalized [0..1000] image coordinates:
     {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2], "approach": "direct", "z_offset_cm": 0}
   - "z_offset_cm": vertical offset in cm relative to the target point (0 = right at the target; positive = above; negative = below).
3. DRAG (strictly atomic 2D GUI handle drag OR contact-tolerant linear TCP sweep — does NOT auto-close or auto-open the gripper!):
   - (a) DRAG THE YELLOW WRIST HANDLE `W` (pure in-place 6-DoF tilt/re-orientation around pinned TCP, just like dragging a control handle in a 2D vector editor!):
     {"thought": "...", "action": "drag", "start_target": "W", "direction_v1": [dx, dy]}
     (or explicit 2D pixel destination of W in both views: `{"action": "drag", "start_target": "W", "end_view1": [uW1, vW1], "end_view2": [uW2, vW2]}`).
     * `direction_v1` specifies where to drag the yellow W handle relative to TCP in VIEW 1: e.g. `[1, 0]` drags W to the RIGHT of TCP (tilting fingers horizontally to point LEFT toward a handle/surface on the left); `[-1, 0]` drags W to the LEFT of TCP (pointing RIGHT); `[1, -1]` tilts 45°; `[0, -1]` drags W straight back ABOVE TCP (returning to vertical top-down!).
     * This ONLY rotates the gripper in place — you still use `click`, `gripper`, and linear `drag` in subsequent turns!
   - (b) LINEAR CONTACT-TOLERANT TCP DRAG (moves TCP smoothly from start to end without stopping on friction/contact, keeping current orientation and gripper state):
     {"thought": "...", "action": "drag", "start_target": "current", "direction_v1": [dx, dy], "distance_cm": 20}
     (or `start_target` + `end_target`, or explicit `start_view1/2` + `end_view1/2`).
4. GRIPPER (open or close parallel fingers; returns finger gap & whether an object/handle is held):
   {"thought": "...", "action": "gripper", "state": "close"}   // or "open"
   Opening or closing changes only the fingers. Moving the hand clear requires a separate action.
5. DONE (declare task complete ONLY after visually confirming completion in the latest images):
   {"thought": "...", "action": "done"}

General operating principles:
- Keep your internal reasoning concise (under 150 words) before emitting the JSON.
- Emit ONE atomic action per turn and ALWAYS trust the latest live images and proprioceptive gripper state over earlier history (e.g., if the gripper became CLOSED — EMPTY after moving, the object slipped out: open the gripper and re-grasp!).
- Standard tabletop pick-and-place flow (with yellow W above TCP):
  (a) Ensure gripper is OPEN (if CLOSED and empty, call gripper "open" first!).
  (b) To grasp a tabletop object from above, call `pinch` DIRECTLY on the target object with "approach": "top", "z_offset_cm": 0 (do NOT call `click` above a small object before `pinch`).
  (c) Visually verify the fingers straddle the object (or its thin rim wall), then call `gripper` "close". If EMPTY GRASP, open and retry `pinch` at `z_offset_cm`: -2.
  (d) Once HOLDING OBJECT is confirmed, carry to destination with `click` ("target": "<destination>", "approach": "top", "z_offset_cm": 10), verify alignment, lower gently, `gripper` "open", then `done`.
- Side/horizontal handle or articulated pull flow (pure atomic multi-turn using yellow W handle):
  (a) IMPORTANT — DO THIS FIRST ON TURN 1 WHILE IN OPEN AIR (before clicking the handle!): ensure gripper is OPEN, then drag the yellow wrist handle `W` to the OPEN/PULL SIDE in front of the handle. Remember: `W` is the BACK (wrist) of the hand, so the fingers point OPPOSITE to `W` (along `-W`)! For a handle on the LEFT side of VIEW 1 that pulls RIGHT, drag `W` to the RIGHT (`"start_target": "W"`, `"direction_v1": [1, 0]`) so the fingers point LEFT straight into the handle!
  (b) Once you visually see the gripper tilted horizontally toward the handle, call `click` with `"target": "<exact narrow handle bar only>"`, `"approach": "top"`, `"z_offset_cm": 0` (this automatically pre-stages along the wrist W ray in front of the handle and slides straight onto the handle bar!).
  (c) Visually verify alignment on the handle, then call `gripper` `"close"` and check that finger gap confirms a grasp (> 0.5 cm).
  (d) Once gripping the handle, pull it straight out using linear `drag` (`"start_target": "current"`, `"direction_v1": [dx, dy]`, `"distance_cm": 20`), then release with `gripper` `"open"`, confirm completion visually, and call `done` (if more tabletop tasks remain, drag `W` back to `[0, -1]` to return top-down!).
"""


PURE_SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you receive TWO fixed uncalibrated RGB camera images — Image 1 (VIEW 1) and Image 2 (VIEW 2) — plus an optional Image 3 (WRIST VIEW, close-up eye-in-hand camera looking directly between the two fingers), along with the current gripper TCP cursor coordinates and proprioceptive gripper state (OPEN / CLOSED and finger gap in cm).
- Visual markers: the green crosshair (TCP) marks the gripper center; L and R dots connected by a green bar mark the two parallel fingers; the yellow dot W connected to TCP by a yellow stem marks the wrist handle (on the wrist/back side of the hand, opposite to the finger pointing direction).
- You do NOT need 3D coordinates, camera calibration, or Euler angles. Operate the robot strictly through 2D GUI actions.
- Any action accepting a "target" description uses a built-in dual-view visual grounder with cross-view geometric verification; write clear, unambiguous descriptions preserving spatial relations (including specific graspable parts, rims, walls, or edges when an object is wider than the open fingers).

Respond with ONE concise JSON object (inside ```json ... ```) matching ONE of these 5 orthogonal atomic GUI actions (keep "thought" to 1 short sentence):
1. CLICK (3-DoF free-space TCP translation ONLY, wrist orientation locked — the ONLY free-space position movement action: approaching, hovering above an object, positioning onto a rim/edge, lowering, lifting, carrying, and placing):
   - Move to or above a named target, graspable edge/rim, or destination ("approach": "top" automatically lifts clear along the wrist axis during transit to avoid obstacles; "approach": "direct" moves straight to the target):
     {"thought": "...", "action": "click", "target": "<clear target, edge/rim, or destination description>", "approach": "top", "z_offset_cm": 0}
   - Translate purely vertically at the current XY position (e.g., lower down onto an object or lift straight up, no re-grounding):
     {"thought": "...", "action": "click", "target": "current", "approach": "direct", "z_offset_cm": -8}
   - Fine 2D position adjustment to explicit normalized [0..1000] coordinates (useful for nudging onto a thin edge/rim or correcting a small offset):
     {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2], "approach": "direct", "z_offset_cm": 0}
   - "z_offset_cm": vertical offset in cm relative to the target (0 = at target; positive = above, useful for hovering to verify alignment in WRIST VIEW before lowering; negative = below).
2. ROTATE (ALL 3-DoF in-place wrist rotation around pinned TCP — Yaw + Roll/Pitch; ZERO translation, NEVER opens or closes the gripper):
   - (a) Spin wrist YAW in-place around the wrist axis:
     - Relative angle in degrees (positive = counter-clockwise, negative = clockwise looking down WRIST VIEW):
       {"thought": "...", "action": "rotate", "angle_deg": 45}
     - OR align the green L-R finger bar along a 2D direction [dx, dy] in VIEW 1 (+x right, +y down):
       {"thought": "...", "action": "rotate", "finger_direction_v1": [0, 1]}
     - OR auto-align finger yaw in-place to match a graspable orientation of a named target (TCP stays fixed):
       {"thought": "...", "action": "rotate", "target": "<clear target description>"}
   - (b) Tilt the wrist in one selected view around the fixed TCP. Give the target unit direction from TCP to W (right +x, down +y). Fingers point opposite W.
     {"thought": "...", "action": "rotate", "wrist_direction_v1": [dx, dy]}
     OR {"thought": "...", "action": "rotate", "wrist_direction_v2": [dx, dy]}
     Choose exactly one view per turn. To adjust another view or yaw, observe the result and issue a separate rotate action.
3. DRAG (ONLY for linear contact-tolerant TCP push/pull sweeps along a surface or track — does NOT stop on friction/contact):
   - `drag` NEVER opens or closes the gripper, NEVER rotates the wrist, and NEVER lifts clear of obstacles — do NOT use `drag` to grasp or carry held objects through free space (use `click` + `rotate` + `gripper` instead).
   - Push or pull straight along a 2D direction in VIEW 1 (+x right, +y down) from current TCP:
     {"thought": "...", "action": "drag", "start_target": "current", "direction_v1": [dx, dy], "distance_cm": 20}
     (or "start_target" + "end_target", or explicit "start_view1/2" + "end_view1/2").
4. GRIPPER (the ONLY action that opens or closes the parallel fingers; returns finger gap and grasp status):
   {"thought": "...", "action": "gripper", "state": "close"}   // or "open"
   Opening or closing changes only the fingers. Moving the hand clear requires a separate action.
5. DONE (declare the task complete ONLY after visually confirming the goal state in the latest live images):
   {"thought": "...", "action": "done"}

General principles:
- Keep internal reasoning concise (under 150 words) before outputting the JSON.
- Emit ONE atomic action per turn; always trust the latest live images (especially WRIST VIEW for fine finger alignment) and proprioceptive gripper status (`OPEN`, `HOLDING OBJECT`, or `CLOSED — EMPTY`) over earlier turns (if closed and empty, open the gripper before attempting another grasp).
- The primitives are strictly orthogonal: `click` moves position (orientation locked), `rotate` controls ALL wrist rotations in-place (both yaw spin and W-axis tilt; position locked), `drag` pushes/pulls linearly under physical contact, and `gripper` opens or closes the fingers. Use `"approach": "top"` for obstacle-free transit, hover with a positive `"z_offset_cm"` when helpful to inspect and align position/orientation in WRIST VIEW before lowering, and only close or open the gripper once aligned.
"""


PURE_RL_SYSTEM_PROMPT = (
    PURE_SYSTEM_PROMPT.rstrip()
    + """

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the next atomic GUI action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}
"""
)


PURE_AIR_SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you receive TWO fixed uncalibrated RGB camera images — Image 1 (VIEW 1) and Image 2 (VIEW 2) — plus an optional Image 3 (WRIST VIEW, close-up eye-in-hand camera looking directly between the two fingers), along with the current gripper TCP cursor coordinates and proprioceptive gripper state (OPEN / CLOSED and finger gap in cm).
- Visual markers: the green crosshair (TCP) marks the gripper center; L and R dots connected by a green bar mark the two parallel fingers; the yellow dot W connected to TCP by a yellow stem marks the wrist handle (on the wrist/back side of the hand, opposite to the finger pointing direction).
- You do NOT use 3D coordinates, centimeter offsets, camera calibration, or Euler angles. Operate the robot strictly through 2D GUI actions.
- Any semantic target uses a built-in dual-view visual grounder with cross-view geometric verification: solid objects/surfaces are grounded via tight 2D bounding boxes (`bbox_2d`) for exact center alignment, while elevated free-space air waypoints are grounded via native 2D points (`point_2d`).

Respond with ONE concise JSON object (inside ```json ... ```) matching ONE of these 5 orthogonal atomic GUI actions (keep "thought" to 1 short sentence):
1. CLICK (3-DoF straight-line TCP translation ONLY, wrist orientation locked — NO automatic hover or obstacle-avoidance lift!):
   - Move straight to a solid object, graspable edge/rim, or flat surface:
     {"thought": "...", "action": "click", "target": "<clear object, edge/rim, or surface description>"}
   - Move straight to an ELEVATED POINT IN EMPTY AIR (to lift vertically, clear tall rims/obstacles while carrying an object, or pre-stage above a container before descending):
     {"thought": "...", "action": "click", "air_target": "<elevated point in empty air, e.g. 'empty air well above the opening of the woven basket' or 'empty air directly above the current gripper position'>"}
   - Fine 2D position adjustment to explicit normalized [0..1000] coordinates (for small nudges onto a thin rim/edge):
     {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2]}
   - IMPORTANT: Every `click` moves the gripper IN A STRAIGHT LINE directly from its current position to the grounded 3D point. Always use `"air_target"` first whenever you need to lift clear of obstacles, tall rims, or neighboring items!
2. ROTATE (ALL 3-DoF in-place wrist rotation around pinned TCP — Yaw + Roll/Pitch; ZERO translation, NEVER opens or closes the gripper):
   - (a) Spin wrist YAW in-place around the wrist axis:
     - Relative angle in degrees (positive = counter-clockwise, negative = clockwise looking down WRIST VIEW):
       {"thought": "...", "action": "rotate", "angle_deg": 45}
     - OR align the green L-R finger bar along a 2D direction [dx, dy] in VIEW 1 (+x right, +y down):
       {"thought": "...", "action": "rotate", "finger_direction_v1": [0, 1]}
     - OR auto-align finger yaw in-place to match a graspable orientation of a named target (TCP stays fixed):
       {"thought": "...", "action": "rotate", "target": "<clear target description>"}
   - (b) Tilt the wrist in one selected view around the fixed TCP. Give the target unit direction from TCP to W (right +x, down +y). Fingers point opposite W.
     {"thought": "...", "action": "rotate", "wrist_direction_v1": [dx, dy]}
     OR {"thought": "...", "action": "rotate", "wrist_direction_v2": [dx, dy]}
     Choose exactly one view per turn. To adjust another view or yaw, observe the result and issue a separate rotate action.
3. DRAG (ONLY for linear contact-tolerant TCP push/pull sweeps along a surface or track — does NOT stop on friction/contact):
   - `drag` NEVER opens or closes the gripper, NEVER rotates the wrist, and NEVER lifts clear of obstacles — do NOT use `drag` to grasp or carry held objects through free space (use `click` + `rotate` + `gripper` instead).
   - Push or pull straight along a 2D direction in VIEW 1 (+x right, +y down) from current TCP:
     {"thought": "...", "action": "drag", "start_target": "current", "direction_v1": [dx, dy], "distance_cm": 20}
     (or "start_target" + "end_target", or explicit "start_view1/2" + "end_view1/2").
4. GRIPPER (the ONLY action that opens or closes the parallel fingers; returns finger gap and grasp status):
   {"thought": "...", "action": "gripper", "state": "close"}   // or "open"
   Opening or closing changes only the fingers. Moving the hand clear requires a separate action.
5. DONE (declare the task complete ONLY after visually confirming the goal state in the latest live images):
   {"thought": "...", "action": "done"}

General principles:
- Keep internal reasoning concise (under 150 words) before outputting the JSON.
- Emit ONE atomic action per turn; always trust the latest live images (especially WRIST VIEW for fine finger alignment) and proprioceptive gripper status (`OPEN`, `HOLDING OBJECT`, or `CLOSED — EMPTY`) over earlier turns (if closed and empty, open the gripper before attempting another grasp).
- Plan collision-free straight-line paths: AFTER grasping an object, if obstacles or raised container walls (like a basket rim, bowl rim, or stove) lie along the straight line to the destination, FIRST click an elevated `air_target` (e.g., `"empty air well above the current object"` or `"empty air well above the opening of the basket"`) to lift cleanly over them, then descend onto the destination and open the gripper once squarely aligned!
"""


_AIR_SPACE_QUERY_RE = re.compile(
    r"\b("
    r"empty\s+air|mid-?air|in\s+the\s+air|open\s+air|"
    r"air\s+(?:directly\s+|well\s+|high\s+|straight\s+)?above|"
    r"empty\s+space\s+above|free\s+space\s+above|space\s+directly\s+above|"
    r"(?:directly|well|high|straight)\s+above\s+the\b|"
    r"above\s+the\s+(?:current|gripper|tcp|opening|rim|top|center)\b"
    r")",
    flags=re.IGNORECASE,
)


def is_air_space_query(query: Optional[str]) -> bool:
    """Return True when a semantic click description targets an elevated empty-air / free-space waypoint."""
    if not query:
        return False
    return bool(_AIR_SPACE_QUERY_RE.search(str(query).strip()))


PURE_RL_DIRECT_COORDS_SYSTEM_PROMPT = """You are a general-purpose Robot-Use Agent operating a robot arm through a 2D Computer-Use GUI.
Every turn you receive TWO fixed uncalibrated RGB camera images — [VIEW 1] and [VIEW 2] — plus [WRIST VIEW] (close-up eye-in-hand camera looking directly between the two fingers), along with the current gripper TCP cursor coordinates and proprioceptive gripper state (OPEN / CLOSED and finger gap in cm).
- Visual markers: the green crosshair (TCP) marks the gripper center; L and R dots connected by a green bar mark the two parallel fingers; the yellow dot W connected to TCP by a yellow stem marks the wrist handle (on the wrist/back side of the hand, opposite to the finger pointing direction).
- You do NOT need 3D coordinates, camera calibration, or Euler angles. Operate the robot strictly through explicit 2D normalized [0..1000] GUI coordinates.

Respond with ONE concise JSON object (inside ```json ... ```) matching ONE of these 5 orthogonal atomic GUI actions:
1. CLICK (3-DoF free-space TCP translation ONLY, wrist orientation locked):
   - Move to or above explicit normalized [0..1000] coordinates in both fixed views ("approach": "top" automatically lifts clear along the wrist axis during transit; "approach": "direct" moves straight):
     {"thought": "...", "action": "click", "view1": [u1, v1], "view2": [u2, v2], "approach": "top", "z_offset_cm": 0}
   - Translate purely vertically at the current XY position (e.g., lower down onto an object or lift straight up):
     {"thought": "...", "action": "click", "target": "current", "approach": "direct", "z_offset_cm": -8}
2. ROTATE (ALL 3-DoF in-place wrist rotation around pinned TCP — Yaw + Roll/Pitch; ZERO translation, NEVER opens or closes the gripper):
   - Spin wrist YAW by relative degrees (+ CCW, - CW in WRIST VIEW):
     {"thought": "...", "action": "rotate", "angle_deg": 45}
   - OR align the green L-R finger bar along a 2D direction [dx, dy] in VIEW 1 (+x right, +y down):
     {"thought": "...", "action": "rotate", "finger_direction_v1": [0, 1]}
   - OR tilt in a single view using the desired unit direction from the fixed TCP to W (+x right, +y down):
     {"thought": "...", "action": "rotate", "wrist_direction_v1": [dx, dy]}
     OR {"thought": "...", "action": "rotate", "wrist_direction_v2": [dx, dy]}
     Give only one direction. Use separate turns for the other view or yaw.
3. DRAG (ONLY for linear contact-tolerant TCP push/pull sweeps along a surface or track — does NOT stop on friction/contact):
   {"thought": "...", "action": "drag", "start_target": "current", "direction_v1": [dx, dy], "distance_cm": 20}
4. GRIPPER (the ONLY action that opens or closes the parallel fingers):
   {"thought": "...", "action": "gripper", "state": "close"}
   Opening or closing changes only the fingers. Moving the hand clear requires a separate action.
5. DONE (declare task complete ONLY after visually confirming the goal state in the latest live images):
   {"thought": "...", "action": "done"}

## RESPONSE FORMAT

End your response with exactly one fenced json block containing the next atomic GUI action, and nothing after it:

```json
<action>
```

{environment}## TASK

{instruction}
"""


def render_cursor_overlay_views(
    batch: CameraBatch,
    state: TrackingState,
    epipolar_line_v2: Optional[tuple[tuple[int, int], tuple[int, int]]] = None,
    last_click_v1: Optional[np.ndarray] = None,
    draw_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render annotated (VIEW 1, VIEW 2) RGB frames separately (zero concatenation/reslicing)."""
    combined = render_cursor_overlay(
        batch,
        state,
        epipolar_line_v2=epipolar_line_v2,
        last_click_v1=last_click_v1,
        draw_grid=draw_grid,
    )
    w1 = batch.shape1[1]
    sep_w = max(0, combined.shape[1] - w1 - batch.shape2[1])
    im1 = np.ascontiguousarray(combined[:, :w1])
    im2 = np.ascontiguousarray(combined[:, w1 + sep_w:])
    return im1, im2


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
        if m == 12 and state.visibility[4] > 0.2 and tcp_vis[0] > 0.15:
            cv2.line(im1, tuple(np.round(tcp4[0:2]).astype(int)), tuple(np.round(state.pixels[4:6]).astype(int)), (255, 220, 40), 2, cv2.LINE_AA)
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
        if m == 12 and state.visibility[v2_off + 4] > 0.2 and tcp_vis[2] > 0.15:
            cv2.line(im2, tuple(np.round(tcp4[2:4] * scale2).astype(int)), tuple(np.round(state.pixels[v2_off + 4:v2_off + 6] * scale2).astype(int)), (255, 220, 40), 2, cv2.LINE_AA)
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

    return gui_command_from_action(data, text, full_reasoning, thought_prefix)


def gui_command_from_action(data, text="", full_reasoning="", thought_prefix="") -> GUICommand:
    """Validate and convert a decoded action without re-extracting JSON from text."""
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
        air_raw = data.get("air_target") if data.get("air_target") is not None else data.get("air_point")
        air_str = str(air_raw).strip() if isinstance(air_raw, str) and air_raw.strip() else None
        eff_target = air_str if air_str is not None else target_str
        g_mode: Optional[str] = None
        if data.get("grounder_mode") in ("air", "object"):
            from wiggle2click.semantic import adapter
            adapter(data)
            g_mode = data["grounder_mode"]
        elif air_str is not None or is_air_space_query(eff_target):
            g_mode = "point_2d"
        elif isinstance(data.get("grounder_mode"), str) and data["grounder_mode"].strip().lower() in ("bbox_2d", "point_2d"):
            g_mode = data["grounder_mode"].strip().lower()
        v1 = _opt_pt(data.get("view1"))
        v2 = _opt_pt(data.get("view2"))
        if eff_target is None and (v1 is None or v2 is None):
            raise ValueError(f"click requires 'target', 'air_target', or both 'view1' and 'view2': {data}")
        approach = str(data.get("approach", "top" if (eff_target and eff_target.lower() != "current") else "direct")).lower()
        if approach not in ("top", "direct"):
            approach = "direct"
        return GUICommand(
            action="click",
            view1=v1,
            view2=v2,
            target=eff_target,
            grounder_mode=g_mode,
            approach=approach,  # type: ignore[arg-type]
            z_offset_cm=z_offset_cm,
            thought=thought,
            raw_reasoning=full_reasoning,
            raw_text=text,
        )
    if action in ("rotate", "rotate_yaw", "yaw", "twist", "tilt"):
        raw_ang = data.get("angle_deg")
        if raw_ang is None:
            raw_ang = data.get("delta_deg")
        if raw_ang is None:
            raw_ang = data.get("angle")
        ang_val: Optional[float] = None
        if raw_ang is not None:
            try:
                ang_val = float(np.clip(float(raw_ang), -180.0, 180.0))
            except (TypeError, ValueError):
                ang_val = None

        def _parse_dir2(raw_v: Any) -> Optional[list[float]]:
            if isinstance(raw_v, (list, tuple)) and len(raw_v) == 2:
                try:
                    dx_r, dy_r = float(raw_v[0]), float(raw_v[1])
                    if (dx_r * dx_r + dy_r * dy_r) > 1e-6:
                        return [dx_r, dy_r]
                except (TypeError, ValueError):
                    return None
            return None

        raw_fdir = (
            data.get("finger_direction_v1")
            if data.get("finger_direction_v1") is not None
            else (data.get("direction_v1") if data.get("direction_v1") is not None else data.get("direction"))
        )
        wrist_keys = [key for key in ("wrist_direction_v1", "wrist_dir_v1", "wrist_direction_v2", "wrist_dir_v2")
                      if key in data]
        if "end_view1" in data or "end_view2" in data:
            raise ValueError("rotate requires a single wrist direction instead of endpoint coordinates")
        if wrist_keys:
            if len(wrist_keys) != 1 or any(k in data for k in (
                "angle_deg", "delta_deg", "angle", "finger_direction_v1", "direction_v1",
                "direction", "target", "view1", "view2",
            )):
                raise ValueError("Use exactly one wrist direction, without yaw or another view")
            key = wrist_keys[0]
            raw = data[key]
            if (not isinstance(raw, list) or len(raw) != 2
                    or not all(type(v) in (int, float) and np.isfinite(float(v)) for v in raw)
                    or _parse_dir2(raw) is None):
                raise ValueError(f"{key} requires a finite nonzero 2D direction")
            return GUICommand(
                action="rotate",
                **{f"wrist_direction_v{key[-1]}": [float(v) for v in raw]},
                thought=thought, raw_reasoning=full_reasoning, raw_text=text,
            )
        dir_v1_rot = _parse_dir2(raw_fdir)
        if ang_val is None and dir_v1_rot is None and target_str is None:
            raise ValueError("rotate requires yaw, wrist_direction_v1 or wrist_direction_v2")
        return GUICommand(
            action="rotate",
            angle_deg=ang_val,
            direction_v1=dir_v1_rot,
            target=target_str,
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
        raw_dir = data.get("direction_v1") if data.get("direction_v1") is not None else data.get("direction")
        dir_v1: Optional[list[float]] = None
        if isinstance(raw_dir, (list, tuple)) and len(raw_dir) == 2:
            try:
                dx_d, dy_d = float(raw_dir[0]), float(raw_dir[1])
                if (dx_d * dx_d + dy_d * dy_d) > 1e-6:
                    dir_v1 = [dx_d, dy_d]
            except (TypeError, ValueError):
                dir_v1 = None
        dist_cm = 22.0
        if data.get("distance_cm") is not None:
            try:
                dist_cm = float(np.clip(float(data["distance_cm"]), 5.0, 35.0))
            except (TypeError, ValueError):
                dist_cm = 22.0
        hold_val = True
        if "hold" in data:
            hv = data["hold"]
            hold_val = bool(hv) if isinstance(hv, bool) else (str(hv).strip().lower() not in ("false", "0", "no", "push"))
        has_start = (s_tgt is not None) or (sv1 is not None and sv2 is not None)
        has_end_or_dir = (dir_v1 is not None) or (e_tgt is not None) or (ev1 is not None and ev2 is not None)
        if not has_start or not has_end_or_dir:
            raise ValueError(f"drag requires start and (direction_v1 or end target/coordinates): {data}")
        return GUICommand(
            action="drag",
            start_view1=sv1,
            start_view2=sv2,
            end_view1=ev1,
            end_view2=ev2,
            direction_v1=dir_v1,
            distance_cm=dist_cm,
            hold=hold_val,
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


def parse_planner_command(text, *, thinking, finish_reason=None, split_reasoning=None, reported_reasoning=""):
    action, body, thought = parse_planner_output(
        text, thinking=thinking, finish_reason=finish_reason, split_reasoning=split_reasoning,
        reported_reasoning=reported_reasoning,
    )
    try:
        if any(key.startswith("_grounder_") for key in action):
            raise ValueError("Internal Grounder keys are not Planner actions")
        cmd = gui_command_from_action(action, body, thought)
        if cmd.action == "pinch":
            raise ValueError("pinch is not part of the five-primitive LIBERO action space")
    except (ValueError, TypeError, OverflowError) as exc:
        raise PlannerFormatError("invalid_action") from exc
    return action, cmd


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


def _extract_point_from_parsed(parsed: Any) -> Optional[list[float]]:
    """Extract a normalized [x, y] in [0..1000] from Qwen3.5 native `point_2d` JSON (falls back to bbox center)."""

    def _valid_pt(v: Any) -> bool:
        return isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)

    raw_pt = None
    if isinstance(parsed, dict):
        for k in ("point_2d", "point", "pt", "coord", "xy"):
            if _valid_pt(parsed.get(k)):
                raw_pt = parsed[k]
                break
        if raw_pt is None:
            for v in parsed.values():
                if isinstance(v, (dict, list)):
                    cand = _extract_point_from_parsed(v)
                    if cand is not None:
                        return cand
    elif isinstance(parsed, list):
        if _valid_pt(parsed):
            raw_pt = parsed
        else:
            for item in parsed:
                if isinstance(item, dict):
                    cand = _extract_point_from_parsed(item)
                    if cand is not None:
                        return cand
                elif _valid_pt(item):
                    raw_pt = item
                    break

    if raw_pt is not None:
        return [float(np.clip(float(raw_pt[0]), 0.0, 1000.0)), float(np.clip(float(raw_pt[1]), 0.0, 1000.0))]

    # Graceful fallback if the model emits a bbox_2d instead of point_2d
    bb = _extract_bbox_from_parsed(parsed)
    if bb is not None:
        return [0.5 * (bb[0] + bb[2]), 0.5 * (bb[1] + bb[3])]
    return None


def _extract_two_points_from_parsed(parsed: Any) -> Optional[tuple[list[float], list[float]]]:
    """Extract TWO [x, y] points from either Qwen3.5 native `[{"point_2d": ...}, {"point_2d": ...}]` or `{"pt1": ..., "pt2": ...}`."""

    def _valid_pt(v: Any) -> bool:
        return isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v)

    if isinstance(parsed, list):
        pts: list[list[float]] = []
        for item in parsed:
            p = _extract_point_from_parsed(item)
            if p is not None:
                pts.append(p)
            if len(pts) >= 2:
                return pts[0], pts[1]
    elif isinstance(parsed, dict):
        c_a = parsed.get("pt1") or parsed.get("L") or parsed.get("p1") or parsed.get("point1") or parsed.get("point_1")
        c_b = parsed.get("pt2") or parsed.get("R") or parsed.get("p2") or parsed.get("point2") or parsed.get("point_2")
        if _valid_pt(c_a) and _valid_pt(c_b):
            return (
                [float(np.clip(float(c_a[0]), 0.0, 1000.0)), float(np.clip(float(c_a[1]), 0.0, 1000.0))],
                [float(np.clip(float(c_b[0]), 0.0, 1000.0)), float(np.clip(float(c_b[1]), 0.0, 1000.0))],
            )
        for k in ("points", "fingertips", "contacts"):
            if isinstance(parsed.get(k), list):
                res = _extract_two_points_from_parsed(parsed[k])
                if res is not None:
                    return res
    return None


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
        grounding_max_tokens: int = 512,
        grounding_temperature: Optional[float] = None,
        enable_thinking: Optional[bool] = None,
        grounding_enable_thinking: bool = False,
        extra_body: Optional[dict] = None,
        system_prompt: Optional[str] = None,
        prompt_mode: str = "pure",
        timeout: float = 180.0,
        grounder_format: str = "hybrid",
        planner_output_mode: str | None = None,
    ):
        from openai import OpenAI  # type: ignore

        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.presence_penalty = presence_penalty
        self.repetition_penalty = repetition_penalty
        self.max_tokens = max_tokens
        self.grounding_max_tokens = grounding_max_tokens
        self.grounding_temperature = grounding_temperature
        self.enable_thinking = enable_thinking
        self.planner_output_mode = planner_output_mode
        self.last_planner_format_events: list[tuple[tuple[str, ...], str | None, bool]] = []
        self.grounding_enable_thinking = grounding_enable_thinking
        self.extra_body = extra_body
        self.prompt_mode = str(prompt_mode).strip().lower()
        self.last_semantic_action = None
        if self.semantic_click:
            from wiggle2click.semantic import SYS
            self.planner_output_mode = "strict"
            system_prompt = SYS
        default_sp = PURE_SYSTEM_PROMPT if self.prompt_mode == "pure" else SYSTEM_PROMPT
        self.system_prompt = system_prompt or default_sp
        self.timeout = timeout
        self.client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
        self._joint_base_url: Optional[str] = None
        self._extra_request_headers: Optional[dict[str, str]] = None
        self.disable_epipolar_overlay: bool = False
        gf = str(grounder_format or "hybrid").strip().lower()
        self.grounder_format: str = gf if gf in ("hybrid", "point_2d", "bbox_2d") else "hybrid"
        self.last_vlm_time_s: float = 0.0
        self.last_prompt_text: str = ""
        self.last_raw_reasoning: str = ""
        self.last_raw_content: str = ""
        self.last_closeup_img: Optional[np.ndarray] = None

    @property
    def semantic_click(self):
        return getattr(self, "prompt_mode", "pure") == "semantic_click"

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
        extra_headers: Optional[dict[str, str]] = None,
    ) -> dict:
        # Qwen3.5 thinking mode requires non-zero sampling (temp=0.6, top_p=0.95) to prevent CoT repetition loops;
        # non-thinking grounding defaults to temperature=0.0 unless grounding_temperature > 0 is explicitly set (e.g. RL exploration).
        use_think_sampling = (think_flag is not False) and (self.temperature > 0.0)
        if use_think_sampling:
            eff_temp = float(self.temperature)
            eff_top_p = float(self.top_p)
        elif (
            think_flag is False
            and self.grounding_temperature is not None
            and float(self.grounding_temperature) > 0.0
        ):
            eff_temp = float(self.grounding_temperature)
            eff_top_p = float(self.top_p)
        else:
            eff_temp = 0.0
            eff_top_p = 1.0
        kwargs: dict[str, Any] = dict(
            model=self.model,
            temperature=eff_temp,
            top_p=eff_top_p,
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
        if self._extra_request_headers or extra_headers:
            merged_headers = dict(self._extra_request_headers or {})
            if extra_headers:
                merged_headers.update(extra_headers)
            kwargs["extra_headers"] = merged_headers
        return kwargs

    def _report_epipolar_feedback(
        self,
        pair_id: str,
        epipolar_residual: float,
        epipolar_consistent: bool,
        tau_epi: float,
    ) -> None:
        """Send per-pair zero-calibration SVD epipolar residual to JointGrounderProxy (non-fatal, localhost)."""
        ep_uid = (getattr(self, "_extra_request_headers", None) or {}).get("X-Wiggle-Episode-Uid", "")
        base_url = (getattr(self, "_joint_base_url", None) or "").rstrip("/")
        if not base_url or not ep_uid or not pair_id:
            return
        try:
            import urllib.request

            url = f"{base_url}/epipolar_feedback"
            payload = json.dumps(
                {
                    "episode_uid": str(ep_uid),
                    "pair_id": str(pair_id),
                    "epipolar_residual": float(epipolar_residual),
                    "epipolar_consistent": bool(epipolar_consistent),
                    "tau_epi": float(tau_epi),
                }
            ).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=2.0) as resp:
                resp.read()
        except Exception:
            pass

    def _call_json_single_image_tagged(
        self,
        img_rgb: np.ndarray,
        prompt: str,
        max_tokens: Optional[int] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> tuple[Any, str, float]:
        """Wrapper around _call_json_single_image that stays compatible with 2-arg and 3-arg test mocks."""
        try:
            return self._call_json_single_image(img_rgb, prompt, max_tokens, extra_headers)
        except TypeError:
            try:
                return self._call_json_single_image(img_rgb, prompt, max_tokens)
            except TypeError:
                return self._call_json_single_image(img_rgb, prompt)

    def _call_json_single_image(
        self,
        img_rgb: np.ndarray,
        prompt: str,
        max_tokens: Optional[int] = None,
        extra_headers: Optional[dict[str, str]] = None,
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
        attempts = [True, False] if self.grounding_enable_thinking else [False]
        t0 = time.time()
        saved_reasoning = ""
        last_err: Optional[Exception] = None
        last_txt = ""
        tok_cap = max_tokens or self.grounding_max_tokens

        for think_flag in attempts:
            try:
                kwargs = self._build_completion_kwargs(
                    messages, think_flag, max_tokens=tok_cap, extra_headers=extra_headers
                )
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

                # Last-resort regex fallback for native Qwen-VL point_2d / bbox_2d formatting
                pt_m = re.findall(
                    r'"point_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]',
                    cleaned or last_txt,
                )
                if pt_m:
                    if len(pt_m) >= 2:
                        return (
                            [{"point_2d": [float(a), float(b)]} for a, b in pt_m],
                            (saved_reasoning or reasoning),
                            (time.time() - t0),
                        )
                    a, b = pt_m[-1]
                    return (
                        {"point_2d": [float(a), float(b)]},
                        (saved_reasoning or reasoning),
                        (time.time() - t0),
                    )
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

    def _ground_semantic_pair(self, query, mode, batch, state, J, tau_epi):
        """One completion on the two raw images. Never read points from reasoning."""
        from wiggle2click.semantic import grounder_question, parse_points

        started = time.monotonic()
        content = []
        for i, image in enumerate((batch.view1, batch.view2), 1):
            url = "data:image/png;base64," + _encode_image_b64(image)
            content.extend([{"type": "text", "text": f"VIEW {i}:"},
                            {"type": "image_url", "image_url": {"url": url}}])
        content.append({"type": "text", "text": grounder_question(mode, query)})
        kwargs = self._build_completion_kwargs(
            [{"role": "user", "content": content}], False, self.grounding_max_tokens,
        )
        choice = self.client.chat.completions.create(**kwargs).choices[0]
        if choice.finish_reason != "stop":
            raise ValueError("Incomplete dual-view grounding")
        p1, p2 = parse_points(choice.message.content or "")
        c1 = norm1000_to_pixels(p1, batch.shape1)
        c2 = norm1000_to_pixels(p2, batch.shape2)
        epi = epipolar_consistency_check(J, np.concatenate([c1, c2]) - state.tcp_pixels(), tau_epi=tau_epi)
        return dict(query=query, grounder_mode=mode, grounder_format="point_2d",
                    point_v1=p1, point_v2=p2, center_v1_px=c1, center_v2_px=c2,
                    epipolar_consistent=bool(epi.is_consistent), epipolar_residual=float(epi.residual),
                    epipolar_disambiguated=False, ground_time_s=time.monotonic()-started)

    def ground_target_dual_view(
        self,
        query: str,
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        tau_epi: float = 0.22,
        grounder_format_override: Optional[str] = None,
    ) -> dict[str, Any]:
        """100% generic dual-view grounding (hybrid bbox_2d for entities / point_2d for air space) + SVD epipolar check.

        Runs the EXACT SAME model on clean single camera frames (no gridlines, no cursor clutter)
        to preserve native Qwen-VL <5 px grounding accuracy, then checks 3D cross-view consistency
        using the probed Jacobian's SVD left nullspace. If inconsistent (e.g., visually identical
        duplicate objects), renders the green SVD epipolar line on clean View 2 and disambiguates.
        """
        if grounder_format_override in ("air", "object"):
            return self._ground_semantic_pair(query, grounder_format_override, batch, state, J, tau_epi)
        q_clean = query.replace('"', "'").strip()
        ovr = str(grounder_format_override or "").strip().lower()
        base_fmt = str(getattr(self, "grounder_format", "hybrid")).strip().lower()
        if ovr in ("point_2d", "bbox_2d"):
            use_point = (ovr == "point_2d")
        elif base_fmt == "point_2d":
            use_point = True
        elif base_fmt == "bbox_2d":
            use_point = False
        else:
            # Hybrid mode: native bbox_2d for solid entities (exact geometric center + height),
            # native point_2d for elevated free-space / empty-air waypoints!
            use_point = is_air_space_query(q_clean)
        if use_point:
            p_single = (
                f'Locate the exact 2D point [x, y] (integers 0..1000) of: "{q_clean}".\n'
                'Output ONLY JSON: {"point_2d": [x, y]}'
            )
        elif self.prompt_mode == "pure":
            p_single = (
                f'Locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000) of the exact region described by: "{q_clean}".\n'
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
            )
        else:
            p_single = (
                f'Locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000) of: "{q_clean}".\n'
                "Rules:\n"
                "- Strictly respect any spatial relation in the description (e.g., between two items, left/right, front/back).\n"
                "- If the description refers to the inside/interior of an open container, box the open top interior opening rather than the outer side walls.\n"
                "- If the description refers to a top surface, box the flat top surface.\n"
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
            )
        import uuid as _uuid

        pair_id = _uuid.uuid4().hex[:12]
        expected_fmt = "point_2d" if use_point else "bbox_2d"
        t_par0 = time.time()
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(
                self._call_json_single_image_tagged,
                batch.view1,
                p_single,
                None,
                {
                    "X-Wiggle-Pair-Id": pair_id,
                    "X-Wiggle-View": "v1",
                    "X-Wiggle-Record": "1",
                    "X-Wiggle-Expected-Format": expected_fmt,
                },
            )
            f2 = pool.submit(
                self._call_json_single_image_tagged,
                batch.view2,
                p_single,
                None,
                {
                    "X-Wiggle-Pair-Id": pair_id,
                    "X-Wiggle-View": "v2",
                    "X-Wiggle-Record": "1",
                    "X-Wiggle-Expected-Format": expected_fmt,
                },
            )
            d1, r1, _ = f1.result()
            d2, r2, _ = f2.result()
        t_pair = time.time() - t_par0

        bbox1: Optional[list[float]] = None
        bbox2: Optional[list[float]] = None
        if use_point:
            pt1 = _extract_point_from_parsed(d1)
            if pt1 is None:
                raise ValueError(f"View-1 grounding returned no valid point_2d for {query!r}: {d1!r}")
            pt2 = _extract_point_from_parsed(d2)
            if pt2 is None:
                raise ValueError(f"View-2 grounding returned no valid point_2d for {query!r}: {d2!r}")
            c1_px = norm1000_to_pixels(pt1, batch.shape1)
            c2_px = norm1000_to_pixels(pt2, batch.shape2)
        else:
            bbox1 = _extract_bbox_from_parsed(d1)
            if bbox1 is None:
                raise ValueError(f"View-1 grounding returned no valid bbox_2d for {query!r}: {d1!r}")
            bbox2 = _extract_bbox_from_parsed(d2)
            if bbox2 is None:
                raise ValueError(f"View-2 grounding returned no valid bbox_2d for {query!r}: {d2!r}")
            c1_px = norm1000_to_pixels([0.5 * (bbox1[0] + bbox1[2]), 0.5 * (bbox1[1] + bbox1[3])], batch.shape1)
            c2_px = norm1000_to_pixels([0.5 * (bbox2[0] + bbox2[2]), 0.5 * (bbox2[1] + bbox2[3])], batch.shape2)

        u0_tcp = state.tcp_pixels()
        epi = epipolar_consistency_check(J, np.concatenate([c1_px, c2_px]) - u0_tcp, tau_epi=tau_epi)
        # Report raw un-annotated dual-view SVD epipolar residual for P1 implicit epipolar-gated Grounder RL
        from wiggle2click.execution import log_pair
        log_pair(pair_id, "target", c1_px, c2_px, epi, tau_epi)
        self._report_epipolar_feedback(pair_id, float(epi.residual), bool(epi.is_consistent), float(tau_epi))

        disambig = False
        epi_seg = None
        t3 = 0.0
        r3 = ""
        if (not epi.is_consistent) and (not getattr(self, "disable_epipolar_overlay", False)):
            epi_seg = compute_epipolar_line_view2(u0_tcp, c1_px, epi.null_vector, batch.shape2)
            if epi_seg is not None:
                ann2 = batch.view2.copy()
                cv2.line(ann2, epi_seg[0], epi_seg[1], (30, 255, 60), 2, cv2.LINE_AA)
                if use_point:
                    p_epi = (
                        f'The bright green line passes directly through the exact 3D target "{q_clean}" in this view.\n'
                        f'There may be multiple similar objects; locate the exact 2D point [x, y] (integers 0..1000) '
                        f'of ONLY the "{q_clean}" that lies ON or closest to the green line.\n'
                        'Output ONLY JSON: {"point_2d": [x, y]}'
                    )
                else:
                    p_epi = (
                        f'The bright green line passes directly through the exact 3D target "{q_clean}" in this view.\n'
                        f'There may be multiple similar objects; locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000) '
                        f'of ONLY the "{q_clean}" that lies ON or closest to the green line.\n'
                        'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
                    )
                try:
                    # Never record green-line overlay calls into clean single-image RL training trajectories!
                    d2_alt, r3, t3 = self._call_json_single_image_tagged(
                        ann2, p_epi, None, {"X-Wiggle-Record": "0"}
                    )
                    if use_point:
                        pt2_alt = _extract_point_from_parsed(d2_alt)
                        if pt2_alt is not None:
                            c2_alt = norm1000_to_pixels(pt2_alt, batch.shape2)
                            epi_alt = epipolar_consistency_check(
                                J, np.concatenate([c1_px, c2_alt]) - u0_tcp, tau_epi=tau_epi
                            )
                            if epi_alt.residual < epi.residual:
                                c2_px, epi, disambig = c2_alt, epi_alt, True
                    else:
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

        c1_n = [round(float(v), 1) for v in pixels_to_norm1000(c1_px, batch.shape1)]
        c2_n = [round(float(v), 1) for v in pixels_to_norm1000(c2_px, batch.shape2)]
        return {
            "query": query,
            "grounder_format": "point_2d" if use_point else "bbox_2d",
            "bbox_v1": [round(v, 1) for v in bbox1] if bbox1 is not None else None,
            "bbox_v2": [round(v, 1) for v in bbox2] if bbox2 is not None else None,
            "point_v1": c1_n,
            "point_v2": c2_n,
            "center_v1_px": c1_px,
            "center_v2_px": c2_px,
            "center_v1_norm1000": c1_n,
            "center_v2_norm1000": c2_n,
            "epipolar_residual": round(float(epi.residual), 4),
            "epipolar_consistent": bool(epi.is_consistent),
            "epipolar_disambiguated": bool(disambig),
            "epipolar_line_v2": (
                [[int(epi_seg[0][0]), int(epi_seg[0][1])], [int(epi_seg[1][0]), int(epi_seg[1][1])]]
                if epi_seg is not None
                else None
            ),
            "ground_time_s": round(float(t_pair + t3), 2),
            "v1_reasoning": r1,
            "v2_reasoning": r2 + (f"\n[Epipolar Disambiguation]\n{r3}" if r3 else ""),
        }

    def ground_held_object_dual_view(
        self,
        held_desc: Optional[str],
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        tau_epi: float = 0.28,
        crop_span_px: float = 0.0,
    ) -> dict[str, Any]:
        """Option A held-object grounder: crops BOTH fixed views tightly around tracked TCP `u_tcp4`
        (naturally excluding upper robot arm/wrist and distant duplicate objects on the table),
        grounds ONLY the held object in each clean TCP crop, maps back to full-image coords, and
        applies bidirectional Proposition 3 SVD epipolar disambiguation if the two views disagree."""
        u0_tcp = state.tcp_pixels()
        h1, w1 = batch.shape1
        h2, w2 = batch.shape2
        crop_sz = 384

        def _make_tcp_crop(img: np.ndarray, tc: np.ndarray, span_px: float) -> tuple[np.ndarray, int, int, int]:
            hh, ww = img.shape[:2]
            s_min = min(hh, ww)
            r = int(np.clip(round(max(0.29 * s_min, 2.0 * span_px)), int(round(0.25 * s_min)), s_min // 2 - 4))
            x0 = int(np.clip(round(float(tc[0])) - r, 0, ww - 2 * r))
            y0 = int(np.clip(round(float(tc[1])) - r, 0, hh - 2 * r))
            side = 2 * r
            crop = cv2.resize(img[y0:y0 + side, x0:x0 + side], (crop_sz, crop_sz), interpolation=cv2.INTER_CUBIC)
            return crop, x0, y0, side

        def _crop_bbox_to_full(
            bbox_crop: list[float], x0: int, y0: int, side: int, shape: tuple[int, int]
        ) -> tuple[list[float], np.ndarray]:
            hh, ww = shape
            fx1 = x0 + np.clip(float(bbox_crop[0]), 0.0, 1000.0) * (side - 1) / 1000.0
            fy1 = y0 + np.clip(float(bbox_crop[1]), 0.0, 1000.0) * (side - 1) / 1000.0
            fx2 = x0 + np.clip(float(bbox_crop[2]), 0.0, 1000.0) * (side - 1) / 1000.0
            fy2 = y0 + np.clip(float(bbox_crop[3]), 0.0, 1000.0) * (side - 1) / 1000.0
            c_px = np.array([0.5 * (fx1 + fx2), 0.5 * (fy1 + fy2)], dtype=np.float64)
            bn = [
                round(fx1 * 1000.0 / max(ww - 1, 1), 1),
                round(fy1 * 1000.0 / max(hh - 1, 1), 1),
                round(fx2 * 1000.0 / max(ww - 1, 1), 1),
                round(fy2 * 1000.0 / max(hh - 1, 1), 1),
            ]
            return bn, c_px

        crop1, x0_1, y0_1, side1 = _make_tcp_crop(batch.view1, u0_tcp[0:2], crop_span_px)
        crop2, x0_2, y0_2, side2 = _make_tcp_crop(batch.view2, u0_tcp[2:4], crop_span_px)

        held_clean = (held_desc or "").replace('"', "'").strip()
        desc_hint = f' ("{held_clean}", ignoring any earlier table location in that name)' if held_clean else ""
        use_point = str(getattr(self, "grounder_format", "bbox_2d")).strip().lower() == "point_2d"
        if use_point:
            p_held = (
                f'This close-up is centered on the robot gripper fingertips, which are currently holding an object{desc_hint}.\n'
                'Locate the 2D center point [x, y] (integers 0..1000 inside this close-up) of ONLY the held object itself — '
                'strictly EXCLUDE the robot gripper body, wrist, and fingers.\n'
                'Output ONLY JSON: {"point_2d": [x, y]}'
            )
        else:
            p_held = (
                f'This close-up is centered on the robot gripper fingertips, which are currently holding an object{desc_hint}.\n'
                'Locate the tight 2D bounding box [x1, y1, x2, y2] (integers 0..1000 inside this close-up) of ONLY the held object itself — '
                'strictly EXCLUDE the robot gripper body, wrist, and fingers.\n'
                'Output ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
            )

        def _crop_pt_to_full(pt_crop: list[float], x0: int, y0: int, side: int) -> np.ndarray:
            fx = x0 + np.clip(float(pt_crop[0]), 0.0, 1000.0) * (side - 1) / 1000.0
            fy = y0 + np.clip(float(pt_crop[1]), 0.0, 1000.0) * (side - 1) / 1000.0
            return np.array([fx, fy], dtype=np.float64)

        import uuid as _uuid

        pair_id = _uuid.uuid4().hex[:12]
        expected_fmt = "point_2d" if use_point else "bbox_2d"
        t_h0 = time.time()
        with ThreadPoolExecutor(max_workers=2) as pool:
            fh1 = pool.submit(
                self._call_json_single_image_tagged,
                crop1,
                p_held,
                None,
                {
                    "X-Wiggle-Pair-Id": pair_id,
                    "X-Wiggle-View": "v1_held",
                    "X-Wiggle-Record": "1",
                    "X-Wiggle-Expected-Format": expected_fmt,
                },
            )
            fh2 = pool.submit(
                self._call_json_single_image_tagged,
                crop2,
                p_held,
                None,
                {
                    "X-Wiggle-Pair-Id": pair_id,
                    "X-Wiggle-View": "v2_held",
                    "X-Wiggle-Record": "1",
                    "X-Wiggle-Expected-Format": expected_fmt,
                },
            )
            d1, r1, _ = fh1.result()
            d2, r2, _ = fh2.result()
        t_hpair = time.time() - t_h0

        bbox1: Optional[list[float]] = None
        bbox2: Optional[list[float]] = None
        if use_point:
            pc1 = _extract_point_from_parsed(d1)
            if pc1 is None:
                raise ValueError(f"Held-object View-1 crop point grounding failed: {d1!r}")
            pc2 = _extract_point_from_parsed(d2)
            if pc2 is None:
                raise ValueError(f"Held-object View-2 crop point grounding failed: {d2!r}")
            c1_px = _crop_pt_to_full(pc1, x0_1, y0_1, side1)
            c2_px = _crop_pt_to_full(pc2, x0_2, y0_2, side2)
        else:
            bc1 = _extract_bbox_from_parsed(d1)
            if bc1 is None:
                raise ValueError(f"Held-object View-1 crop grounding failed: {d1!r}")
            bc2 = _extract_bbox_from_parsed(d2)
            if bc2 is None:
                raise ValueError(f"Held-object View-2 crop grounding failed: {d2!r}")
            bbox1, c1_px = _crop_bbox_to_full(bc1, x0_1, y0_1, side1, (h1, w1))
            bbox2, c2_px = _crop_bbox_to_full(bc2, x0_2, y0_2, side2, (h2, w2))
        epi = epipolar_consistency_check(J, np.concatenate([c1_px, c2_px]) - u0_tcp, tau_epi=tau_epi)
        from wiggle2click.execution import log_pair
        log_pair(pair_id, "held_object", c1_px, c2_px, epi, tau_epi)
        self._report_epipolar_feedback(pair_id, float(epi.residual), bool(epi.is_consistent), float(tau_epi))

        disambig = False
        t3 = 0.0
        r3 = ""
        if (not epi.is_consistent) and (not getattr(self, "disable_epipolar_overlay", False)):
            J_tcp = extract_tcp_jacobian_4x3(J)
            cands: list[tuple[bool, float, float, Optional[list[float]], np.ndarray, Optional[list[float]], np.ndarray, Any, str]] = []

            # Direction A: trust V1 -> draw green epipolar line on V2 crop
            seg2 = compute_epipolar_line_view2(u0_tcp, c1_px, epi.null_vector, (h2, w2))
            if seg2 is not None:
                ann2 = crop2.copy()
                sc2 = float(crop_sz) / float(side2)
                p0 = (int(round((seg2[0][0] - x0_2) * sc2)), int(round((seg2[0][1] - y0_2) * sc2)))
                p1 = (int(round((seg2[1][0] - x0_2) * sc2)), int(round((seg2[1][1] - y0_2) * sc2)))
                cv2.line(ann2, p0, p1, (30, 255, 60), 2, cv2.LINE_AA)
                p_epi2 = (
                    f'The bright green line passes through the held object{desc_hint}.\n'
                    + (
                        'Locate the 2D center point [x, y] (0..1000) of ONLY the held object lying ON the green line '
                        '(strictly EXCLUDE the robot gripper and fingers).\nOutput ONLY JSON: {"point_2d": [x, y]}'
                        if use_point
                        else 'Locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY the held object lying ON the green line '
                        '(strictly EXCLUDE the robot gripper and fingers).\nOutput ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
                    )
                )
                try:
                    d2_alt, r_a, t_a = self._call_json_single_image_tagged(ann2, p_epi2, None, {"X-Wiggle-Record": "0"})
                    t3 += t_a
                    if use_point:
                        pc2_alt = _extract_point_from_parsed(d2_alt)
                        if pc2_alt is not None:
                            c2_alt = _crop_pt_to_full(pc2_alt, x0_2, y0_2, side2)
                            du_a = np.concatenate([c1_px, c2_alt]) - u0_tcp
                            epi_a = epipolar_consistency_check(J, du_a, tau_epi=tau_epi)
                            dist_a = float(np.linalg.norm(np.linalg.lstsq(J_tcp, du_a, rcond=None)[0]))
                            cands.append((epi_a.is_consistent, dist_a, epi_a.residual, None, c1_px, None, c2_alt, epi_a, r_a))
                    else:
                        bc2_alt = _extract_bbox_from_parsed(d2_alt)
                        if bc2_alt is not None:
                            b2_alt, c2_alt = _crop_bbox_to_full(bc2_alt, x0_2, y0_2, side2, (h2, w2))
                            du_a = np.concatenate([c1_px, c2_alt]) - u0_tcp
                            epi_a = epipolar_consistency_check(J, du_a, tau_epi=tau_epi)
                            dist_a = float(np.linalg.norm(np.linalg.lstsq(J_tcp, du_a, rcond=None)[0]))
                            cands.append((epi_a.is_consistent, dist_a, epi_a.residual, bbox1, c1_px, b2_alt, c2_alt, epi_a, r_a))
                except Exception:
                    pass

            # Direction B: trust V2 -> draw symmetric epipolar line on V1 crop
            u0_sw = np.concatenate([u0_tcp[2:4], u0_tcp[0:2]])
            nv_sw = np.concatenate([epi.null_vector[2:4], epi.null_vector[0:2]])
            seg1 = compute_epipolar_line_view2(u0_sw, c2_px, nv_sw, (h1, w1))
            if seg1 is not None:
                ann1 = crop1.copy()
                sc1 = float(crop_sz) / float(side1)
                p0 = (int(round((seg1[0][0] - x0_1) * sc1)), int(round((seg1[0][1] - y0_1) * sc1)))
                p1 = (int(round((seg1[1][0] - x0_1) * sc1)), int(round((seg1[1][1] - y0_1) * sc1)))
                cv2.line(ann1, p0, p1, (30, 255, 60), 2, cv2.LINE_AA)
                p_epi1 = (
                    f'The bright green line passes through the held object{desc_hint}.\n'
                    + (
                        'Locate the 2D center point [x, y] (0..1000) of ONLY the held object lying ON the green line '
                        '(strictly EXCLUDE the robot gripper and fingers).\nOutput ONLY JSON: {"point_2d": [x, y]}'
                        if use_point
                        else 'Locate the tight 2D bounding box [x1, y1, x2, y2] (0..1000) of ONLY the held object lying ON the green line '
                        '(strictly EXCLUDE the robot gripper and fingers).\nOutput ONLY JSON: {"bbox_2d": [x1, y1, x2, y2]}'
                    )
                )
                try:
                    d1_alt, r_b, t_b = self._call_json_single_image_tagged(ann1, p_epi1, None, {"X-Wiggle-Record": "0"})
                    t3 += t_b
                    if use_point:
                        pc1_alt = _extract_point_from_parsed(d1_alt)
                        if pc1_alt is not None:
                            c1_alt = _crop_pt_to_full(pc1_alt, x0_1, y0_1, side1)
                            du_b = np.concatenate([c1_alt, c2_px]) - u0_tcp
                            epi_b = epipolar_consistency_check(J, du_b, tau_epi=tau_epi)
                            dist_b = float(np.linalg.norm(np.linalg.lstsq(J_tcp, du_b, rcond=None)[0]))
                            cands.append((epi_b.is_consistent, dist_b, epi_b.residual, None, c1_alt, None, c2_px, epi_b, r_b))
                    else:
                        bc1_alt = _extract_bbox_from_parsed(d1_alt)
                        if bc1_alt is not None:
                            b1_alt, c1_alt = _crop_bbox_to_full(bc1_alt, x0_1, y0_1, side1, (h1, w1))
                            du_b = np.concatenate([c1_alt, c2_px]) - u0_tcp
                            epi_b = epipolar_consistency_check(J, du_b, tau_epi=tau_epi)
                            dist_b = float(np.linalg.norm(np.linalg.lstsq(J_tcp, du_b, rcond=None)[0]))
                            cands.append((epi_b.is_consistent, dist_b, epi_b.residual, b1_alt, c1_alt, bbox2, c2_px, epi_b, r_b))
                except Exception:
                    pass

            if cands:
                cands.sort(key=lambda c: (0 if c[0] else 1, c[1] if c[0] else c[2]))
                best = cands[0]
                if best[0] or best[2] < epi.residual:
                    bbox1, c1_px, bbox2, c2_px, epi, r3 = best[3], best[4], best[5], best[6], best[7], best[8]
                    disambig = True

        return {
            "query": f"held_tcp_crop({held_clean or 'object'})",
            "grounder_format": "point_2d" if use_point else "bbox_2d",
            "bbox_v1": bbox1,
            "bbox_v2": bbox2,
            "center_v1_px": c1_px,
            "center_v2_px": c2_px,
            "center_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(c1_px, (h1, w1))],
            "center_v2_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(c2_px, (h2, w2))],
            "epipolar_residual": round(float(epi.residual), 4),
            "epipolar_consistent": bool(epi.is_consistent),
            "epipolar_disambiguated": bool(disambig),
            "epipolar_line_v2": None,
            "ground_time_s": round(float(t_hpair + t3), 2),
            "v1_reasoning": r1,
            "v2_reasoning": r2 + (f"\n[Epipolar Disambiguation]\n{r3}" if r3 else ""),
        }

    def ground_pinch_contacts_closeup(
        self,
        query: str,
        bbox_v1: Optional[list[float]],
        batch: CameraBatch,
        state: TrackingState,
        J: np.ndarray,
        gripper_width_m: Optional[float] = None,
        center_v1_px: Optional[np.ndarray] = None,
    ) -> dict[str, Any]:
        """Zero-calibration 2-point fingertip grounding for tilted objects & wide rims.

        Works seamlessly with EITHER a `bbox_v1` crop OR a pure `point_2d` `center_v1_px`
        using a constant physical radius (±11 cm calibrated via probed `J_tcp`) and native
        Qwen3.5 dual `point_2d` output (`[{"point_2d": [x1, y1]}, {"point_2d": [x2, y2]}]`).
        """
        h1, w1 = batch.shape1
        J_tcp = extract_tcp_jacobian_4x3(J)
        L_f, _ = estimate_hand_lever_arms(J_tcp, state, gripper_width_m=gripper_width_m)
        jaw_m = 2.0 * L_f
        px_per_m_v1 = 0.5 * (
            float(np.linalg.norm(J_tcp[0:2, 0])) + float(np.linalg.norm(J_tcp[0:2, 1]))
        )

        has_bbox = bbox_v1 is not None and len(bbox_v1) == 4
        if has_bbox:
            assert bbox_v1 is not None
            bx1 = float(bbox_v1[0]) * (w1 - 1) / 1000.0
            by1 = float(bbox_v1[1]) * (h1 - 1) / 1000.0
            bx2 = float(bbox_v1[2]) * (w1 - 1) / 1000.0
            by2 = float(bbox_v1[3]) * (h1 - 1) / 1000.0
            c1_px = np.array([0.5 * (bx1 + bx2), 0.5 * (by1 + by2)], dtype=np.float64)
            bw_px = max(bx2 - bx1, 12.0)
            bh_px = max(by2 - by1, 12.0)
            crop_r = int(np.clip(round(max(bw_px, bh_px)), 64, min(h1, w1) // 2 - 4))
        else:
            if center_v1_px is None:
                raise ValueError("ground_pinch_contacts_closeup requires either bbox_v1 or center_v1_px.")
            c1_px = np.asarray(center_v1_px, dtype=np.float64).ravel()[:2]
            bw_px = 0.0
            bh_px = 0.0
            # Constant Jacobian-calibrated ±11 cm physical field-of-view around the grounded point
            crop_r = int(np.clip(round(0.11 * max(px_per_m_v1, 100.0)), 64, min(h1, w1) // 2 - 4))

        cx0 = int(np.clip(round(c1_px[0]) - crop_r, 0, w1 - 2 * crop_r))
        cy0 = int(np.clip(round(c1_px[1]) - crop_r, 0, h1 - 2 * crop_r))
        crop_side = 2 * crop_r
        crop_sz = 384
        crop_hi = cv2.resize(
            batch.view1[cy0:cy0 + crop_side, cx0:cx0 + crop_side],
            (crop_sz, crop_sz),
            interpolation=cv2.INTER_CUBIC,
        )

        sc = float(crop_sz) / float(crop_side)
        if has_bbox:
            cv2.rectangle(
                crop_hi,
                (int(round((bx1 - cx0) * sc)), int(round((by1 - cy0) * sc))),
                (int(round((bx2 - cx0) * sc)), int(round((by2 - cy0) * sc))),
                (40, 220, 255),
                2,
                cv2.LINE_AA,
            )
        else:
            tx = int(round((c1_px[0] - cx0) * sc))
            ty = int(round((c1_px[1] - cy0) * sc))
            cv2.circle(crop_hi, (tx, ty), 7, (40, 220, 255), 2, cv2.LINE_AA)
            cv2.line(crop_hi, (tx - 11, ty), (tx + 11, ty), (40, 220, 255), 1, cv2.LINE_AA)
            cv2.line(crop_hi, (tx, ty - 11), (tx, ty + 11), (40, 220, 255), 1, cv2.LINE_AA)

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
        jaw_cm = jaw_m * 100.0
        J_xy = J_tcp[0:2, 0:2]
        jz1 = J_tcp[0:2, 2]
        jz1_norm = float(np.linalg.norm(jz1))
        if jz1_norm > 1e-3:
            n_z = jz1 / jz1_norm
            t_h = np.array([-float(n_z[1]), float(n_z[0])], dtype=np.float64)
            sens_h = float(np.linalg.norm(t_h @ J_xy))
        else:
            sens_h = px_per_m_v1
        if has_bbox and sens_h > 10.0:
            obj_w_cm = (bw_px / sens_h) * 100.0
            scale_line = (
                f'Cyan bar at top-left = exact OPEN JAW WIDTH ({jaw_cm:.1f} cm ≈ {jaw_norm_crop} units in 0..1000); '
                f'cyan box horizontal width ≈ {obj_w_cm:.1f} cm.\n'
            )
        else:
            obj_w_cm = 0.0
            scale_line = (
                f'Cyan bar at top-left = exact OPEN JAW WIDTH ({jaw_cm:.1f} cm ≈ {jaw_norm_crop} units in 0..1000).\n'
            )
        use_point = str(getattr(self, "grounder_format", "bbox_2d")).strip().lower() == "point_2d"
        target_cue = (
            f'This close-up shows the target "{q_clean}" inside the cyan box (ignore objects outside the cyan box).\n'
            if has_bbox
            else f'This close-up is centered on the target "{q_clean}" marked by the cyan crosshair.\n'
        )
        if use_point:
            p_free = (
                f'{target_cue}'
                f'{scale_line}'
                f'A parallel-jaw gripper can only clamp solid material narrower than the cyan bar with free space on both sides for the fingers: '
                f'if the target fits within the cyan bar, place the two fingertip points on opposite outer sides across its narrowest graspable section; '
                f'if the target is wider than the cyan bar, place them across ONE unobstructed solid wall, rim, or edge thinner than the cyan bar.\n'
                f'Output the TWO open fingertip landing points (integers 0..1000 inside this close-up, spaced ~{jaw_norm_crop} units apart) as JSON:\n'
                f'[{{"point_2d": [x1, y1], "label": "fingertip 1"}}, {{"point_2d": [x2, y2], "label": "fingertip 2"}}]'
            )
        elif self.prompt_mode == "pure":
            p_free = (
                f'{target_cue}'
                f'{scale_line}'
                f'A parallel-jaw gripper can only clamp solid material narrower than the cyan bar with free space on both sides for the fingers: '
                f'if the target fits within the cyan bar, place "pt1" and "pt2" on opposite outer sides across its narrowest graspable section; '
                f'if the target is wider than the cyan bar, place "pt1" and "pt2" across ONE unobstructed solid wall, rim, or edge thinner than the cyan bar '
                f'(never spanning across empty space wider than the jaw).\n'
                f'Output the TWO open fingertip landing points "pt1" and "pt2" (integers 0..1000 inside this close-up, spaced ~{jaw_norm_crop} units apart).\n'
                f'Output ONLY JSON: {{"pt1": [x1, y1], "pt2": [x2, y2]}}'
            )
        else:
            p_free = (
                f'{target_cue}'
                f'{scale_line}'
                f'First classify the cyan-boxed target into "shape":\n'
                f'- "hollow_wide_rim": ONLY an open-top hollow container (bowl, pot, cup, basket) whose open rim diameter is wider than the cyan bar.\n'
                f'- "solid_or_narrow": ANY solid/closed object (bottle, box, block, can, carton, tool) OR any object narrow enough to fit inside the cyan bar.\n'
                f'Then output the TWO OPEN FINGERTIP landing points "pt1" and "pt2" (integers 0..1000 inside this close-up, '
                f'spaced ~{jaw_norm_crop} units apart):\n'
                f'- If "shape" is "hollow_wide_rim": pick ONE unobstructed outer rim wall (preferring a side facing clear empty space) '
                f'and place "pt1" clearly INSIDE the hollow cavity and "pt2" clearly OUTSIDE that rim wall, crossing the wall perpendicularly '
                f'(midpoint squarely on the rim wall, NEVER across the hollow middle).\n'
                f'- If "shape" is "solid_or_narrow": place "pt1" and "pt2" on opposite outer sides across its NARROWEST body width '
                f'(midpoint at the center of the object).\n'
                f'Output ONLY JSON: {{"shape": "hollow_wide_rim"|"solid_or_narrow", "pt1": [x1, y1], "pt2": [x2, y2]}}'
            )
        # Never record annotated close-up ruler images into clean single-image RL training trajectories!
        d_crop, r_crop, t_crop = self._call_json_single_image_tagged(
            crop_hi, p_free, None, {"X-Wiggle-Record": "0"}
        )

        pa, pb = [350.0, 500.0], [650.0, 500.0]
        two_pts = _extract_two_points_from_parsed(d_crop)
        if two_pts is not None:
            pa, pb = two_pts

        p1_v1 = np.array([
            cx0 + np.clip(pa[0], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
            cy0 + np.clip(pa[1], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
        ], dtype=np.float64)
        p2_v1 = np.array([
            cx0 + np.clip(pb[0], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
            cy0 + np.clip(pb[1], 0.0, 1000.0) * (crop_side - 1) / 1000.0,
        ], dtype=np.float64)

        return {
            "pinch_mode": "minimal_free_point_2d" if use_point else "minimal_free",
            "pt1_v1_px": p1_v1,
            "pt2_v1_px": p2_v1,
            "pt1_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(p1_v1, (h1, w1))],
            "pt2_v1_norm1000": [round(float(v), 1) for v in pixels_to_norm1000(p2_v1, (h1, w1))],
            "crop_box_v1_px": [cx0, cy0, cx0 + crop_side, cy0 + crop_side],
            "jaw_bar_px_crop": jaw_px_crop,
            "jaw_open_cm": round(jaw_cm, 2),
            "obj_width_cm": round(obj_w_cm, 1),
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
        hist_str = "\n".join(f"- {h}" for h in history) if history else "(none yet — initial observation)"

        cursor_info = ""
        if batch is not None and state is not None:
            tcp4 = state.tcp_pixels()
            c1 = pixels_to_norm1000(tcp4[0:2], batch.shape1)
            c2 = pixels_to_norm1000(tcp4[2:4], batch.shape2)
            cursor_info = (
                f"Current gripper TCP cursor: VIEW 1 = [{int(round(c1[0]))}, {int(round(c1[1]))}], "
                f"VIEW 2 = [{int(round(c2[0]))}, {int(round(c2[1]))}] (in [0..1000]).\n"
            )
            if state.pixels.shape[0] == 12:
                w1 = pixels_to_norm1000(state.pixels[4:6], batch.shape1)
                w2 = pixels_to_norm1000(state.pixels[10:12], batch.shape2)
                w_hint = (
                    "(use rotate with wrist_direction_v1 or wrist_direction_v2, one view per turn)."
                    if self.prompt_mode in ("pure", "semantic_click")
                    else "(drag start_target='W' to tilt/re-orient the gripper in 6-DoF around TCP)."
                )
                cursor_info += (
                    f"Current yellow wrist handle W: VIEW 1 = [{int(round(w1[0]))}, {int(round(w1[1]))}], "
                    f"VIEW 2 = [{int(round(w2[0]))}, {int(round(w2[1]))}] "
                    f"{w_hint}\n"
                )
        grip_line = f"Current gripper state: {gripper_status}\n" if gripper_status else ""

        user_text = (
            f"Task instruction: {instruction}\n"
            f"{cursor_info}"
            f"{grip_line}"
            f"Execution history:\n{hist_str}\n"
            "Look carefully at the latest dual-view images and gripper state, then emit the single next 2D GUI JSON action."
        )
        if self.semantic_click:
            from wiggle2click.semantic import planner_text
            self.last_semantic_action = None
            if batch is None or batch.wrist is None or state is None or prompt_image.shape[1] < batch.shape1[1]*2:
                raise ValueError("semantic_click requires two calibrated views and a wrist image")
            user_text = planner_text(instruction, cursor_info + grip_line, history)
        self.last_prompt_text = user_text

        # Split side-by-side prompt_image cleanly into TWO separate native images (VIEW 1 & VIEW 2)
        if batch is not None and prompt_image.shape[1] >= batch.shape1[1] * 2:
            w1 = batch.shape1[1]
            sep_w = max(0, prompt_image.shape[1] - w1 - batch.shape2[1])
            im1_rgb = prompt_image[:, :w1]
            im2_rgb = prompt_image[:, w1 + sep_w:]
            user_content = [
                {"type": "text", "text": "Image 1 — VIEW 1:"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_image_b64(im1_rgb)}"}},
                {"type": "text", "text": "Image 2 — VIEW 2:"},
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

        strict = self.planner_output_mode == "strict"
        self.last_planner_format_events = []
        attempts = [self.enable_thinking]
        if not strict and self.enable_thinking is True:
            attempts.append(False)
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
            if strict:
                # The strict fixed evaluator uses the raw, non-split vLLM endpoint.
                kwargs.setdefault("extra_body", {})["skip_special_tokens"] = False
            resp = self.client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            msg = choice.message
            content = (msg.content or "").strip()
            reasoning = self._extract_reasoning(msg)
            if reasoning and not saved_reasoning:
                saved_reasoning = reasoning
            last_content = content

            if self.planner_output_mode is not None:
                finish_reason = getattr(choice, "finish_reason", None)
                split = None
                if (not strict or (self.semantic_click and reasoning)) and think_flag and "<think>" not in content and "</think>" not in content:
                    # The compatibility server may already have split channels. Do not claim a
                    # missing delimiter when the raw stream isn't available.
                    split = reasoning
                try:
                    action, strict_cmd = parse_planner_command(
                        content, thinking=bool(think_flag), finish_reason=finish_reason, split_reasoning=split,
                        reported_reasoning=reasoning,
                    )
                    if self.semantic_click:
                        from wiggle2click.semantic import adapter
                        try:
                            adapter(action)
                        except (ValueError, TypeError, OverflowError) as exc:
                            raise PlannerFormatError("invalid_action") from exc
                        self.last_semantic_action = action
                except PlannerFormatError as exc:
                    self.last_planner_format_events.append((exc.reasons, finish_reason, bool(think_flag) and split is None))
                    if strict:
                        raise
                else:
                    self.last_planner_format_events.append(((), finish_reason, bool(think_flag) and split is None))
                    if strict:
                        self.last_vlm_time_s = time.time() - t0
                        self.last_raw_reasoning = strict_cmd.raw_reasoning
                        self.last_raw_content = strict_cmd.raw_text
                        return strict_cmd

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


class GrounderOnlyBackend(OpenAICompatibleGUIAgent):
    """Frozen single-view non-thinking Grounder client for RL rollouts (PEAR Planner + Frozen Grounder).

    Exposes `ground_target_dual_view`, `ground_held_object_dual_view`, and `ground_pinch_contacts_closeup`
    against a dedicated OpenAI-compatible vLLM Grounder server while forbidding `predict()` (which is
    served by PEAR's trained policy rollout engine).
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: Optional[str] = None,
        grounding_max_tokens: int = 512,
        temperature: float = 0.0,
        prompt_mode: str = "pure",
        timeout: float = 60.0,
        max_retries: int = 2,
        disable_epipolar_overlay: bool = False,
        grounder_format: str = "hybrid",
    ):
        eff_temp = float(temperature)
        super().__init__(
            model=model,
            base_url=base_url,
            api_key=api_key,
            temperature=eff_temp,
            grounding_temperature=eff_temp,
            top_p=1.0,
            presence_penalty=0.0,
            repetition_penalty=1.0,
            max_tokens=grounding_max_tokens,
            grounding_max_tokens=grounding_max_tokens,
            enable_thinking=False,
            grounding_enable_thinking=False,
            prompt_mode=prompt_mode,
            timeout=timeout,
            grounder_format=grounder_format,
        )
        self.grounder_max_retries = max(0, int(max_retries))
        self._joint_base_url: Optional[str] = str(base_url or "")
        self._joint_http_client: Any = None
        self.disable_epipolar_overlay = bool(disable_epipolar_overlay)

    def set_joint_grounder(self, base_url: str, episode_uid: str) -> None:
        """Route single-view Grounder calls to the live RL AgentLoopWorkerTQ proxy for Phase B.1 joint GRPO."""
        from openai import OpenAI  # type: ignore

        clean_url = str(base_url).rstrip("/")
        if clean_url and clean_url != (self._joint_base_url or "").rstrip("/"):
            prev_http = getattr(self, "_joint_http_client", None)
            if prev_http is not None:
                try:
                    prev_http.close()
                except Exception:
                    pass
                self._joint_http_client = None
            client_kwargs: dict[str, Any] = {
                "base_url": clean_url,
                "api_key": "EMPTY",
                "timeout": self.timeout,
            }
            # Bypass cluster HTTP_PROXY / HTTPS_PROXY env vars so cross-node private-IP proxy URLs
            # (e.g. http://10.x.x.x:<port>/v1 on 2x8xB300) always connect directly.
            try:
                import httpx  # type: ignore

                http_client = httpx.Client(trust_env=False, timeout=self.timeout)
                client_kwargs["http_client"] = http_client
                self._joint_http_client = http_client
            except Exception:
                pass
            self.client = OpenAI(**client_kwargs)
            self._joint_base_url = clean_url
        self._extra_request_headers = {"X-Wiggle-Episode-Uid": str(episode_uid)} if episode_uid else None

    def _call_json_single_image(
        self,
        img_rgb: np.ndarray,
        prompt: str,
        max_tokens: Optional[int] = None,
        extra_headers: Optional[dict[str, str]] = None,
    ) -> tuple[Any, str, float]:
        last_exc: Optional[Exception] = None
        for attempt in range(self.grounder_max_retries + 1):
            try:
                return super()._call_json_single_image(
                    img_rgb, prompt, max_tokens=max_tokens, extra_headers=extra_headers
                )
            except ValueError as exc:
                msg = str(exc)
                is_transport = any(
                    tok in msg
                    for tok in (
                        "Connection",
                        "Timeout",
                        "Timed out",
                        "timed out",
                        "502",
                        "503",
                        "504",
                        "ConnectionRefused",
                        "APIConnectionError",
                        "APITimeoutError",
                        "InternalServerError",
                    )
                )
                if not is_transport:
                    raise
                last_exc = exc
                if attempt < self.grounder_max_retries:
                    time.sleep(0.35 * (attempt + 1))
                    continue
                raise ConnectionError(f"Frozen Grounder HTTP error after {attempt + 1} attempts: {exc}") from exc
            except Exception as exc:
                last_exc = exc
                if attempt < self.grounder_max_retries:
                    time.sleep(0.35 * (attempt + 1))
                    continue
                raise ConnectionError(f"Frozen Grounder HTTP error after {attempt + 1} attempts: {exc}") from exc
        raise ConnectionError(f"Frozen Grounder unreachable: {last_exc}")

    def predict(
        self,
        prompt_image: np.ndarray,
        instruction: str,
        history: list[str],
        batch: Optional[CameraBatch] = None,
        state: Optional[TrackingState] = None,
        gripper_status: Optional[str] = None,
    ) -> GUICommand:
        raise RuntimeError("GrounderOnlyBackend does not run Planner predict(); external RL policy supplies actions.")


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
        hist_str = "\n".join(f"- {h}" for h in history) if history else "(none yet)"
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
