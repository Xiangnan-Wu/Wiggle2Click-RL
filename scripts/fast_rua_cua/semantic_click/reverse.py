"""Annotate demonstrated transitions on the local Fast-RUA service. No new point prediction."""

import re
from math import dist

import dual as dual
from dual import txt as txt
from dual import vis as vis
from replay_semantic import check
from replay_semantic import lines as lines
from replay_semantic import read as read


def mode(ev, prev):
    a = ev["action"]
    if a["action"] != "click":
        return None
    if ev["label"]["kind"] == "air":
        return "air"
    if ev["label"]["kind"] in ("grasp", "place", "push", "handle", "switch"):
        return "object"
    b = ev["before"]["xyz_m"]
    z = ev["after"]["xyz_m"]
    if z[2] - b[2] > 0.025 and dist(z[:2], b[:2]) < 0.03:
        return "air"
    # Clear, empty-handed traverse between objects, e.g. after basket retreat.
    if (
        not ev["before"]["contacts"]
        and not ev["after"]["contacts"]
        and min(ev["before"]["width_m"], ev["after"]["width_m"]) > 0.07
        and min(b[2], z[2]) - max(p[2] for p in ev["before"]["objects"].values()) > 0.1
        and not ev["contact_triggered"]
        and dist(z[:2], b[:2]) > 0.08
    ):
        return "air"
    raise ValueError(f"Requires inspection: unassigned click {ev['turn'] + 1}")


def pair(ev):
    a = ev["action"]
    if a["action"] != "click":
        return None
    p = ev["targets"] if ev["targets"][0] is not None else [a["view1"], a["view2"]]
    check(
        all(len(z) == 2 and all(type(k) == int and 0 <= k <= 1000 for k in z) for z in p),
        "invalid demo points",
    )
    return p


def obs(st):
    pt = st["xyz_m"]
    return dict(
        gap_mm=round(st["width_m"] * 1000),
        contacts=st["contacts"],
        nearby={
            obj: dict(
                horizontal_mm=round(1000 * dist(pt[:2], other[:2])), below_mm=round(1000 * (pt[2] - other[2]))
            )
            for obj, other in st["objects"].items()
            if dist(pt[:2], other[:2]) <= 0.07
        },
    )


def facts(ev, prev):
    b, z = ev["before"], ev["after"]
    move = [round(1000 * (y - x), 1) for x, y in zip(b["xyz_m"], z["xyz_m"])]
    return dict(
        primitive=ev["action"]["action"],
        grounder_mode=mode(ev, prev),
        role=ev["label"].get("kind"),
        **{k: ev["action"][k] for k in ("wrist_direction_v1", "wrist_direction_v2") if k in ev["action"]},
        drag_direction_v1=ev["action"].get("direction_v1"),
        distance_cm=ev["action"].get("distance_cm"),
        reference=ev["label"].get("body"),
        jaw=ev["action"].get("state"),
        yaw=ev["action"].get("angle_deg"),
        xy_travel_mm=round(dist(move[:2], [0, 0]), 2),
        up_mm=move[2],
        commanded_pixels_normalized=pair(ev),
        before=obs(b),
        after=obs(z),
        contact_stop=ev["contact_triggered"],
        slip=ev["slip"],
    )


def count(s):
    return len(re.findall(r"[a-zA-Z0-9]+(?:['’-][a-zA-Z0-9]+)*", s))
