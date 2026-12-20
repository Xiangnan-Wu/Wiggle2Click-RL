"""One-pass click annotation. Demonstration labels are visible only to the offline teacher."""

import io
import json
import math
import re

VERSION = "midpoint-v3"


def _name(body):
    # Strip simulator instance indices. Never use action.target or the reviewed label.
    return re.sub(r"\s+", " ", re.sub(r"_(?:\d+|main)(?=_|$)", "", body or "").replace("_", " ")).strip()


def _offset(state, body):
    p = state.get("objects", {}).get(body)
    if p is None:
        return None
    return math.dist(state["xyz_m"][:2], p[:2])


def phase_for(facts, ev, pre):
    if facts["grounder_mode"] == "object":
        return {"place": "place", "handle": "grasp", "grasp": "grasp"}.get(facts["role"], "contact")
    carrying = (
        any({"left", "right"} <= set(v) for v in ev["before"].get("contacts", {}).values())
        or "HOLDING" in pre.splitlines()[0]
    )
    if carrying:
        return "lift" if facts["up_mm"] > max(0, facts["xy_travel_mm"]) else "transfer"
    if facts["up_mm"] > 25 and facts["xy_travel_mm"] < 30:
        return "retreat"
    return "approach"


def prompt(instruction, pre, facts, ev, marked=True, *, progress=None):
    phase = phase_for(facts, ev, pre)
    ref = facts.get("reference")
    anchor = (
        _name(ref).replace("akita ", "").replace("cabinet cabinet middle", "cabinet middle drawer handle")
    )
    held = next((b for b, v in ev["before"].get("contacts", {}).items() if {"left", "right"} <= set(v)), None)
    offset = _offset(ev["before"], held)
    off = offset is not None and offset > 0.022
    notes = {
        "approach": "Pre-grasp approach. Specify empty air well above the precise gripping region of the visible object, clear of its surface. Use a landmark to identify the correct object. Avoid touching it.",
        "lift": "Straight upward lift. Name the clear air high directly above the current gripping point of the held object. Preserve the horizontal alignment of this grasp. Omit unrelated objects from line 1.",
        "retreat": "The fingers are already open. This click moves the hand clear. Locate the recorded empty-air midpoint directly above the open fingertips using the visible landmark below and the indicated height. Describe only this movement.",
        "transfer": "Sideways transport. Specify a high point in the empty air above the destination, with clearance over its rim. Describe where to arrive. Do not target the starting position.",
        "place": "Controlled downward placement. Locate the fingertips at the final placement height with the held item resting inside the destination. Keep holding throughout this click.",
        "grasp": "Final approach with open fingers. Specify the exact grasp region and which side using a visible neighboring landmark. For an edge, locate the segment closest to that landmark. Maintain the jaw state.",
        "contact": "Contact approach. Specify where to make contact on the object. Use a visible part of the object as the anchor.",
    }
    if phase == "approach" and abs(ev["before"]["rotmat"][2][2]) < 0.7:
        notes[phase] = (
            "Frontal approach. Locate empty air in front of and level with the specific grasp region. Leave a visible gap before contact."
        )
    if facts["role"] == "handle":
        notes[phase] = (
            "Final approach to a handle. Name its central grasp region and select the correct handle by position. Use the handle itself as the contact point. Keep jaws open."
        )
    if (
        phase in ("approach", "grasp")
        and facts["role"] != "handle"
        and abs(ev["before"]["rotmat"][2][2]) >= 0.7
    ):
        notes[phase] += (
            " Identify the feature that fits BETWEEN the fingers. For a bottle identify the narrow grasp band below the lid if the tips straddle it there. For a rim use the nearest visible object to identify the segment. Describe the grasp feature even when hovering."
        )
    if phase in ("transfer", "place") and off:
        item = _name(held).replace("akita ", "")
        notes[phase] += (
            f" Recorded grasp: {item}, held off center. Line 1 MUST mention both the grasp feature on the held item and the destination. Describe the fingertip position by the resulting alignment of the ITEM center with the destination center while maintaining that grip. Keep the fingertips on the same grasp feature. No left/right directions or guessed side. Do not center the fingers themselves."
        )
    if phase == "place" and not off:
        notes[phase] += (
            " Center the placement within the opening. Identify the object being lowered and the destination."
        )
    marknote = (
        "Only the two BEFORE external images have a hollow pink target ring. Its center is the intended fingertip midpoint. Infer the local relation to the destination at that spot. Keep this annotation invisible in the text."
        if marked
        else ""
    )
    if progress is None:
        raise ValueError("offline teacher needs the pre-action progress")
    progress_note = "\n- Before-action task progress for the offline annotator only: " + json.dumps(progress)
    paragraph = "a first-person explanation of this action in your own words"
    return (
        phase,
        f"""You are writing a training annotation for ONE recorded robot click. The record fixes the command. Do not choose a different action, change the command parameters, predict coordinates, or combine actions.

Inputs:
- Three BEFORE views and three AFTER views, in the order external view 1, external view 2, and wrist. {marknote}
- Task: {instruction}
- Pre-action gripper state and prior execution feedback available to the planner: {pre}{progress_note}
- Offline transition record, for verification only: {json.dumps(facts)}

Use the AFTER images and transition record to identify what actually moved. Write the annotation from the state immediately BEFORE the action. Only mention facts visible in the BEFORE images or stated in the pre-action context. Do not report the outcome, a future step, or hidden deliberation. Never copy simulator identifiers, measurements, numbers, pixel coordinates, camera names or image overlay colors.

Return exactly TWO lines of English plain text. Do not output JSON, headings, tags, or code fences.

Line 1: A short spatial noun phrase locating the intended midpoint of the fingertips using visible landmarks. A separate localizer sees this phrase and two clean images alone. Name the point on or relative to the destination. Avoid commands, the verb click, pronouns, explanations and references to annotations. The fingertip midpoint may differ from the object center. Check the marked height in both views. Distinguish the grasp band below a lid from the lid itself. For free space, relate the height to a visible landmark, such as a rim or the top of the held item. Do not guess a direction or height that the views do not support.

Line 2: Write {paragraph}. Identify the immediate subgoal, the relevant visible landmarks and the current jaw state. Describe only the spatial constraint that matters for this movement. If a visual check is useful, put it before the final sentence. Use observations that constrain the current action. Do not add generic safety advice or a checklist to fill space. Keep all descriptions consistent across views. Avoid unsupported scene details.

End with one explicit sentence stating the exact action I will execute NOW. The final sentence alone should distinguish the primitive, its target or direction, and its relevant parameters. Use natural wording. Do not end with a plan to check, observe, or verify. Keep the action sentence consistent with line 1 and the recorded command.

ONLY ACTION FOR THIS RECORD: CLICK {facts["grounder_mode"].upper()}. Visual anchor: {anchor or "infer from the images"}. {notes[phase]}
Write the standalone target phrase on line 1, including the distinguishing physical relation. Use the verb click and explicitly name the location again in the final sentence of line 2.""",
    )


def marked_input(path, xy):
    """Compute teacher-only visual features in memory. Never change the SFT files."""
    from PIL import Image, ImageDraw

    if len(xy) != 2 or not all(0 <= v <= 1000 for v in xy):
        raise ValueError("expected a normalized demonstration point")
    with Image.open(path) as im:
        img = im.convert("RGB")
    w, h = img.size
    x, y = [min(n - 1, round(q * n / 1000)) for q, n in zip(xy, (w, h))]
    draw = ImageDraw.Draw(img)
    for rad, color, border in [(10, "black", 1), (9, "#ff23cf", 3), (6, "white", 1)]:
        draw.ellipse((x - rad, y - rad, x + rad, y + rad), outline=color, width=border)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def click_input(instruction, pre, facts, ev, images, txt, vis, marked=True, *, progress=None):
    assert len(images) == 6 and facts["primitive"] == "click"
    phase, system = prompt(instruction, pre, facts, ev, marked, progress=progress)
    pairs = facts["commanded_pixels_normalized"]
    if len(pairs) != 2:
        raise ValueError("expected one point per camera")
    content = []
    for i, img in enumerate(images):
        part = ("BEFORE" if i < 3 else "AFTER") + " " + ("v1_ov", "v2_ov", "wrist")[i % 3]
        content.extend([txt(part), vis(marked_input(img, pairs[i]) if marked and i < 2 else img)])
    return [dict(role="system", content=system), dict(role="user", content=content)], system, phase
