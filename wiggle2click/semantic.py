"""Shared five-primitive contract for SFT and inference."""

import json
import math
import re

SYS = """You control a robot arm with one action per turn. Use the current two calibrated external views, wrist view, gripper state and execution history. The fingertip markers and TCP cursor indicate the current hand, not the next target. Give a short grounded description of the current observation and intended action in <think>...</think>, then one fenced JSON object.
For a translation use {"action":"click","target":"describe the desired fingertip midpoint in English","grounder_mode":"air"} or use "object" in the same field. Use air for free-space approaches, lifts, transfers and retreats. Use object for a precise grasp or placement at a physical object or receptacle. The grounder locates a point in each view. Never emit point coordinates, boxes or a separate air_target. Clicking preserves the jaw command.
For a jaw change use {"action":"gripper","state":"close"} or {"action":"gripper","state":"open"}. The hand stays in place when the jaws open or close. If clearance is needed, issue a separate air click.
For signed yaw when upright use {"action":"rotate","angle_deg":15}. For an in-place tilt, choose exactly one view and specify a unit direction from the fixed TCP toward the wrist W. Use {"action":"rotate","wrist_direction_v1":[1,0]} for VIEW 1 or {"action":"rotate","wrist_direction_v2":[1,0]} for VIEW 2. Each tilt changes only the selected plane. To adjust the other view or yaw, observe the result and send a separate rotate command.
For contact push or pull, use {"action":"drag","start_target":"current","direction_v1":[1,0],"distance_cm":17}. Keep the jaw state. Specify the travel direction as a unit vector in VIEW 1 and the distance as an integer from 5 to 35 cm. Image axes are right and down. Only click calls the grounder.
Use {"action":"done"} to finish. Do not combine actions."""


def _scalar(x):
    return type(x) in (int, float) and math.isfinite(x)


def _direction(v):
    return (
        isinstance(v, list) and len(v) == 2 and all(_scalar(x) for x in v) and abs(math.hypot(*v) - 1) <= 0.01
    )


def adapter(cmd):
    """Validate the semantic wire format. Only clicks consume a pair of demo labels."""
    if not isinstance(cmd, dict):
        raise ValueError("expected a single action")
    action = cmd.get("action")
    keys = set(cmd) - {"action"}
    if action == "click":
        if (
            keys == {"target", "grounder_mode"}
            and cmd["grounder_mode"] in ("air", "object")
            and isinstance(cmd["target"], str)
            and cmd["target"].strip().lower() not in ("", "current", "current_tcp", "here", "self")
        ):
            return dict(cmd, grounder_mode="point_2d")
    elif action == "rotate":
        if (keys == {"angle_deg"} and _scalar(cmd["angle_deg"])) or any(
            keys == {k} and _direction(cmd[k]) for k in ("wrist_direction_v1", "wrist_direction_v2")
        ):
            return cmd
    elif action == "drag":
        if (
            keys == {"start_target", "direction_v1", "distance_cm"}
            and cmd["start_target"] == "current"
            and _direction(cmd["direction_v1"])
            and type(cmd["distance_cm"]) is int
            and 5 <= cmd["distance_cm"] <= 35
        ):
            return cmd
    elif action == "gripper" and keys == {"state"} and cmd["state"] in ("open", "close"):
        return cmd
    elif action == "done" and not keys:
        return cmd
    raise ValueError(f"Invalid semantic command: {cmd!r}")


def parse_points(answer):
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer.strip(), flags=re.S)

    def unique(pairs):
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate key")
        return dict(pairs)

    obj = json.loads(match[1] if match else answer, object_pairs_hook=unique)
    if not isinstance(obj, dict) or set(obj) != {"v1", "v2"}:
        raise ValueError("two keyed views required")
    pair = []
    for label in ("v1", "v2"):
        d = obj[label]
        if not isinstance(d, dict) or set(d) != {"point_2d"}:
            raise ValueError("point_2d required")
        p = d["point_2d"]
        pair.append(p)
    return validate_pair(pair)


def validate_pair(pair):
    if len(pair) != 2:
        raise ValueError("two points required")
    for point in pair:
        if (
            type(point) != list
            or len(point) != 2
            or not all(type(v) == int and 0 <= v <= 1000 for v in point)
        ):
            raise ValueError("expected integers in [0,1000]")
    return pair


def grounder_question(m, q):
    return (
        f"Grounder mode: {m}\nTarget: {q}\nLocate the same desired fingertip midpoint in both views. "
        "Report one [x,y] per view, in integers independently normalized to 0..1000 from the top left. "
        'Return only {"v1":{"point_2d":[x1,y1]},"v2":{"point_2d":[x2,y2]}}.'
    )


def planner_text(instruction, cursor, history):
    # The two alternative rotate formats are already specified in the system prompt.
    cursor = re.sub(r" \(use rotate with wrist_direction_v1[^\n]*", ".", cursor.rstrip())
    hist = "\n".join(history) or "(none yet — initial observation)"
    return (
        f"Task instruction: {instruction}\n{cursor}\nExecution history:\n"
        f"{hist}\nReturn exactly one next action."
    )


def history_line(turn, command, message):
    adapter(command)
    text = message.split(" [grounded")[0].replace("\n", " ").strip()
    return f"{turn:02d}. {json.dumps(command, ensure_ascii=False)} -> {text}"
