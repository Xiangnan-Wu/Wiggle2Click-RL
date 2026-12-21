"""Turn backed-up point commands into semantic CUA supervision; require a fresh reset."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from inspect_replay import candidate, reset
from physical import PLATE_RIGHT_REGION, check, digest, dump, lines, run_step, stable, write_rows
from replay import Pool

NAMES = {
    "alphabet_soup_1_main": "the alphabet soup can",
    "cream_cheese_1_main": "the cream cheese box",
    "butter_1_main": "the butter box",
    "white_yellow_mug_1_main": "the yellow and white mug",
    "porcelain_mug_1_main": "the white mug",
    "akita_black_bowl_1_main": "the black bowl",
    "wine_bottle_1_main": "the wine bottle",
    "flat_stove_1_button": "the stove knob",
    "wooden_cabinet_1_cabinet_top": "the top drawer handle",
    "plate_1_main": "the left plate",
    "plate_2_main": "the right plate",
    "basket_1_main": "the basket",
    "wine_rack_1_main": "the wine rack",
}


# All-suite manipulation goals. Treat the sliding plate separately.
NAMES.update(
    {
        v + "_1_main": "the " + n
        for v, n in {
            "bbq_sauce": "barbecue sauce bottle",
            "salad_dressing": "salad dressing bottle",
            "chocolate_pudding": "chocolate pudding",
            "ketchup": "ketchup bottle",
            "milk": "milk carton",
            "orange_juice": "orange juice",
            "tomato_sauce": "tomato sauce",
            "black_book": "black book",
            "moka_pot": "moka pot",
            "microwave": "microwave",
        }.items()
    }
)
NAMES.update(
    {
        "moka_pot_2_main": "the second moka pot",
        "plate_1_main": "the plate",
        "flat_stove_1_main": "the stove",
        "wooden_cabinet_1_main": "the cabinet top",
        "wooden_cabinet_1_cabinet_top": "the top drawer",
        "white_cabinet_1_cabinet_bottom": "the bottom drawer",
        "desk_caddy_1_main": "the back compartment of the caddy",
        "living_room_table_plate_right_region_main": "the space to the right of the plate",
    }
)


def expected(rows):
    """Map the BDDL manipulation goals to the actual dynamic object bodies."""
    pairs = {}
    for g in rows[0]["before"]["goals"]:
        tokens = g.split()
        if len(tokens) == 3 and tokens[0] in ("in", "on"):
            if tokens[1:] == ["plate_1", "main_table_stove_front_region"]:
                continue
            special = {
                "flat_stove_1_cook_region": "flat_stove_1_main",
                "wooden_cabinet_1_top_side": "wooden_cabinet_1_main",
                "white_cabinet_1_bottom_region": "white_cabinet_1_cabinet_bottom",
                "microwave_1_heating_region": "microwave_1_main",
                "desk_caddy_1_back_contain_region": "desk_caddy_1_main",
            }
            if tokens[2] in special:
                pairs[tokens[1] + "_main"] = special[tokens[2]]
                continue
            dst = tokens[2].replace("_contain_region", "").replace("_top_region", "")
            pairs[tokens[1] + "_main"] = dst + ("_cabinet_top" if "cabinet" in dst else "_main")
    return pairs


def assess(rows):
    check(rows[-1]["success"] and all(rows[-1]["after"]["goals"].values()), "incomplete task")
    objects = expected(rows)
    lifted = {}
    for i, r in enumerate(rows):
        if r["action"].get("state") != "close":
            continue
        subsequent = next(
            (j for j in range(i + 1, len(rows)) if rows[j]["action"].get("state") == "open"), len(rows)
        )
        for body in objects:
            start = r["before"]["objects"][body]
            for j in range(i, subsequent):
                after = rows[j]["after"]
                dz = after["objects"][body][2] - start[2]
                if len(after["contacts"].get(body, [])) == 2 and dz > 0.035 and after["width_m"] > 0.002:
                    lifted[body] = {"close": i, "lift": j, "height_m": round(dz, 5), "release": subsequent}
                    break
    check(set(objects) == set(lifted), f"not all targets lifted independently: {lifted}")
    check(len({x["close"] for x in lifted.values()}) == len(lifted), "ambiguous pickup")
    for dst in set(objects.values()):
        if dst == "basket_1_main" or dst.startswith(("plate_", "wine_rack_")):
            start = np.asarray(rows[0]["before"]["objects"][dst])
            check(
                max(np.linalg.norm(np.asarray(r["after"]["objects"][dst]) - start) for r in rows) < 0.05,
                "container displacement",
            )
    return lifted


def intentions(rows):
    """Conservative conversion for teacher grasps, lifts, placements and the stove knob."""
    mapping = expected(rows)
    picks = assess(rows)
    labels = {}
    stove_closes = set()
    stove_releases = []
    for i, r in enumerate(rows):
        if (
            "turnon flat_stove_1" in r["after"]["goals"]
            and "flat_stove_1_button" in r["after"]["contacts"]
            and r["action"].get("state") == "close"
        ):
            stove_closes.add(i)
            rel = next(
                (j for j in range(i + 1, len(rows)) if rows[j]["action"].get("state") == "open"),
                None,
            )
            if rel is not None:
                stove_releases.append(rel)
            clicks = [j for j in range(i) if rows[j]["action"]["action"] == "click"]
            if clicks:
                labels[clicks[-1]] = (
                    "switch",
                    "flat_stove_1_button",
                    "fingertip midpoint to turn the stove knob",
                )
                if len(clicks) >= 2:
                    labels[clicks[-2]] = (
                        "air",
                        "flat_stove_1_button",
                        "empty air directly above the stove knob",
                    )

    for body, info in picks.items():
        dest = mapping[body]
        name = NAMES.get(body)
        if body.startswith("moka_pot_") and len(picks) > 1:
            name = (
                "the first moka pot"
                if info["close"] == min(k["close"] for k in picks.values())
                else "the remaining moka pot"
            )
        if not name or dest not in NAMES:
            continue
        prior_releases = [v["release"] + 1 for v in picks.values() if v["release"] < info["close"]]
        prior_releases.extend(rel + 1 for rel in stove_releases if rel < info["close"])
        lower_bound = max(prior_releases + [0])
        clicks = [j for j in range(lower_bound, info["close"]) if rows[j]["action"]["action"] == "click"]
        check(clicks, "missing approach")
        labels[clicks[-1]] = ("grasp", body, "fingertip midpoint for gripping " + name)
        grasp_anchors = [clicks[-1]]
        # Also label earlier grasp-and-reopen attempts on the same target before the final pickup.
        for c_idx in range(lower_bound, info["close"]):
            if (
                rows[c_idx]["action"].get("state") == "close"
                and c_idx not in stove_closes
                and body in rows[c_idx]["after"]["contacts"]
            ):
                prior_clicks = [j for j in clicks if j < c_idx]
                if prior_clicks and prior_clicks[-1] not in labels:
                    labels[prior_clicks[-1]] = ("grasp", body, "fingertip midpoint for gripping " + name)
                    grasp_anchors.append(prior_clicks[-1])
        for j in clicks[:-1]:
            if j in labels:
                continue
            d_self = np.array(rows[j]["after"]["xyz_m"]) - np.array(rows[j]["before"]["xyz_m"])
            # Leave pure vertical empty-handed retreats after a prior release to reverse.mode().
            if d_self[2] > 0.02 and np.linalg.norm(d_self[:2]) < 0.03 and not rows[j]["before"]["contacts"]:
                continue
            anchor = next((a for a in sorted(grasp_anchors) if a > j), clicks[-1])
            p = np.array(rows[j]["after"]["xyz_m"]) - np.array(rows[anchor]["after"]["xyz_m"])
            xy = float(np.linalg.norm(p[:2]))
            if body in rows[j]["after"]["contacts"]:
                labels[j] = ("grasp", body, "fingertip midpoint for gripping " + name)
            elif p[2] > 0.02 and xy < 0.08:
                labels[j] = ("air", body, "empty air well above " + name)
            elif abs(p[2]) <= 0.045 and xy < 0.08 and not rows[j]["after"]["contacts"]:
                labels[j] = ("air", body, "empty air near " + name)

        carry = [
            j for j in range(info["close"] + 1, info["release"]) if rows[j]["action"]["action"] == "click"
        ]
        check(carry, "missing carry")
        for j in carry:
            d = np.array(rows[j]["after"]["xyz_m"]) - rows[j]["before"]["xyz_m"]
            if d[2] > 0.04 and np.linalg.norm(d[:2]) < 0.04:
                labels[j] = ("air", body, "empty air well above the current gripper position")
        j = carry[-1]
        dest_name = (
            "the left plate"
            if dest == "plate_1_main" and "plate_2_main" in mapping.values()
            else NAMES[dest]
        )
        # If the final carry click is followed by a horizontal drag before release (e.g., an
        # out-of-frame target reached via in-frame staging + drag), it is an air staging click.
        followed_by_drag = any(
            rows[k]["action"]["action"] == "drag" for k in range(j + 1, info["release"])
        )
        if followed_by_drag:
            labels[j] = ("air", dest, "empty air beside " + dest_name)
        else:
            labels[j] = (
                "place",
                dest,
                "fingertip midpoint to lower " + name + " into position over " + dest_name,
            )
        for k in carry[:-1]:
            if k in labels:
                continue
            d = np.array(rows[k]["after"]["xyz_m"]) - np.array(rows[j]["after"]["xyz_m"])
            if d[2] > -0.015:
                labels[k] = ("air", dest, "empty air well above " + dest_name)
            else:
                labels[k] = ("air", dest, "empty air along the carry path toward " + dest_name)

    for i, r in enumerate(rows):
        if r.get("intent", {}).get("kind"):
            it = r["intent"]
            labels[i] = (it["kind"], it["body"], it["query"])
    for i, r in enumerate(rows):
        if i in labels or r["action"]["action"] != "click":
            continue
        goals = r["before"]["goals"]
        # Require the same image/projection checks as ordinary grasp points.
        if "open wooden_cabinet_1_middle_region" in goals:
            body = "wooden_cabinet_1_cabinet_middle"
            if not any(x[0] == "handle" for x in labels.values()) and (
                body in r["after"]["contacts"]
                or (i + 1 < len(rows) and body in rows[i + 1]["after"]["contacts"])
            ):
                labels[i] = ("handle", body, "fingertip midpoint at the middle drawer handle")
        if "turnon flat_stove_1" in goals:
            body = "flat_stove_1_button"
            if body in r["before"]["contacts"] and body in r["after"]["contacts"]:
                labels[i] = ("switch", body, "fingertip midpoint to turn the stove knob")
        if "on plate_1 main_table_stove_front_region" in goals:
            body = "plate_1_main"
            if body in r["before"]["contacts"]:
                d = np.array(r["after"]["xyz_m"]) - np.array(r["before"]["xyz_m"])
                if d[2] > 0.04 and np.linalg.norm(d[:2]) < 0.04:
                    labels[i] = ("air", body, "empty air well above the current gripper position")
                else:
                    labels[i] = (
                        "air",
                        "flat_stove_1_main",
                        "empty air in front of the stove to move the plate into position",
                    )
            elif body in r["after"]["contacts"] or (
                i + 1 < len(rows) and body in rows[i + 1]["after"]["contacts"]
            ):
                if not any(x[0] == "push" for x in labels.values()):
                    labels[i] = (
                        "push",
                        body,
                        "fingertip midpoint against the plate edge for pushing it toward the front of the stove",
                    )
    return labels


# Keep the semantic names used by the annotator. A placement site is supported
# by its owning geometry (or its visible table footprint), not the root body.
PLACEMENT_SUPPORT = {
    "flat_stove_1_main": "flat_stove_1_burner",
    "wooden_cabinet_1_main": "wooden_cabinet_1_base",
    PLATE_RIGHT_REGION + "_main": PLATE_RIGHT_REGION,
}


def visible_in_view(intent, view):
    kind, body, q = intent
    if kind == "air" and "current gripper" in q:
        return True
    if kind in ("air", "place"):
        body = PLACEMENT_SUPPORT.get(body, body)
    obj = view["visible"].get(body)
    if not obj or obj["pixels"] < 36:
        return False
    if kind in ("grasp", "handle", "switch", "push") and obj["nearest_px"] > 12:
        return False
    if kind == "place" and obj["nearest_px"] > 85:
        return False
    return True


def admit(intent, views):
    return (
        bool(views) and set(views) == {"v1", "v2"} and all(visible_in_view(intent, v) for v in views.values())
    )


def gate_label(row):
    """Require both visibility and the stricter SFT residual bound, even on a short move."""
    label = row["label"]
    residual = row.get("epipolar_residual")
    if not admit((label["kind"], label["body"], label["query"]), row["views"]):
        return "visibility"
    if residual is None or not 0 <= residual <= 0.22:
        return "residual"
    return None


def caption(cmd, kind):
    if kind == "air":
        return "Move through " + cmd["air_target"] + " for clearance."
    if kind in ("grasp", "place", "handle", "switch"):
        return (
            "Align the open fingers with the target."
            if kind != "place"
            else "Lower the held object at the destination."
        )
    if cmd["action"] == "gripper":
        return (
            "Close the fingers at the current position."
            if cmd["state"] == "close"
            else "Release the grip here."
        )
    if cmd["action"] == "rotate":
        return (
            "Turn the wrist to align the fingers."
            if "angle_deg" in cmd or "wrist_direction_v1" in cmd
            else "Adjust the wrist inclination."
        )
    if cmd["action"] == "drag":
        return "Move linearly along the specified direction while maintaining the gripper state."
    return "Move the gripper to the indicated point in both views."


def collect(src, dest, proposal):
    mode = "proposal" if proposal else "trace"
    meta = json.loads((src / (mode + ".json")).read_text())
    rows = lines(src / (mode + ".jsonl"))
    check(meta["stability"]["stable"] and 0 < len(rows) == meta["turns"] <= 24, "initial check failed")
    check(
        meta["source_kind"] in (("sim_geometry",) if proposal else ("fast_rua_27b", "fast_rua_27b_repaired")),
        "incorrect source",
    )
    cand = candidate(meta["suite"], meta["task_id"], meta["initial_state_id"])
    check(cand["initial_hash"] == meta["initial_hash"], "wrong state")
    intents = intentions(rows)
    dest.mkdir(parents=True, exist_ok=False)
    p = Pool("http://127.0.0.1:1/v1", dest)
    try:
        reset(p, meta)
        final = []
        for i, base in enumerate(rows):
            cmd = base["action"]
            event = {k: base[k] for k in ("seq", "teacher_step", "source_op") if k in base}
            pair = None
            kind, body, q = intents.get(i, (None, None, None))
            if cmd["action"] == "click":
                pair = base["targets"] if base["targets"][0] is not None else [cmd["view1"], cmd["view2"]]
                if kind:
                    if kind == "air":
                        cmd = dict(action="click", air_target=q)
                    else:
                        # Existing V2 override. This is an already compensated TCP control point,
                        # never an object box center. No additional pad or held-height offset.
                        cmd = dict(action="click", target=q, grounder_mode="point_2d")
                else:
                    cmd = dict(action="click", view1=pair[0], view2=pair[1])
            event.update(action=cmd, targets=pair if kind else [None, None])
            row = run_step(p, "new", event, caption(cmd, kind), dest / "raw", pair)
            row["label"] = dict(
                kind=kind, body=body, query=q, requested_xyz=base.get("intent", {}).get("xyz")
            )
            check(row["done"] == (i == len(rows) - 1), f"wrong termination at turn {i}")
            drift = float(np.linalg.norm(np.subtract(row["after"]["xyz_m"], base["after"]["xyz_m"])))
            check(drift < 0.001, f"CUA drift at turn {i}: {drift}")
            if kind:
                reason = gate_label(row)
                row["label"]["accepted"] = reason is None
                if reason:
                    row["label"]["rejected_for"] = reason
                grounding = p.sessions["new"]["turn_records"][-1].get("grounding")
                check(
                    isinstance(grounding, dict) and bool(grounding.get("epipolar_consistent")),
                    f"missing or inconsistent grounding at turn {i}",
                )
            print(
                i,
                kind,
                body,
                row["after"]["contacts"],
                list(row["after"]["goals"].values()),
                row["label"].get("accepted"),
                "drift",
                round(drift, 6),
            )
            final.append(row)
        lifted = assess(final)
        write_rows(dest / "replay.jsonl", final)
        result = p.save_session("new", require_success=True)
        check(result["saved"] and len(final) == result["planner_turns"], "save failed")
        eid = result["episode_id"]
        paths = dest / "images" / eid
        raw = dest / "raw"
        for event in final:
            if event["views"]:
                for view in event["views"].values():
                    f = paths / view["file"]
                    if not f.exists():
                        shutil.copyfile(raw / view["file"], f)
                    check(digest(f) == view["sha256"], "different grounding pixels")
        shutil.rmtree(raw)
        ground = dest / "grounder_sft.jsonl"
        kept = []
        for r in lines(ground) if ground.exists() else []:
            i = int(r["id"][len(eid) + 2 :].split("_")[0])
            ev = final[i]
            label = ev["label"]
            side = r["view"]
            j = int(side[-1]) - 1
            check(r["query"] == label["query"] and r["format"] == "point_2d", "query or format mismatch")
            check(
                json.loads(r["messages"][1]["content"]) == {"point_2d": ev["targets"][j]}, "target mismatch"
            )
            r.update(
                decision_turn=i,
                pair_id=f"{eid}_t{i:02d}",
                target_kind=label["kind"],
                source_kind=meta["source_kind"],
                image_sha256=ev["views"][side]["sha256"],
            )
            if label["accepted"]:
                kept.append(r)
        write_rows(ground, kept)
        result["grounder_samples"] = len(kept)
        result["excluded_pairs"] = sum(e["label"].get("accepted") is False for e in final)
        result["direct_clicks"] = sum(
            e["action"]["action"] == "click" and not e["label"]["kind"] for e in final
        )
        result["grounder_counts"] = dict(Counter(r["target_kind"] for r in kept))
        planner = dest / "planner_sft.jsonl"
        plan = lines(planner)
        plan[0].update(source_kind=meta["source_kind"], initial_hash=meta["initial_hash"])
        write_rows(planner, plan)
        stability = stable(p, dest, meta["stability"]["release"])
        check(stability["stable"], "failed after release")
        dump(
            dest / "summary.json",
            dict(
                meta,
                **result,
                proposal_dir=str(src),
                proposal_hash=digest(src / (mode + ".jsonl")),
                replay_success=True,
                tracker="CalibratedHand",
                lifted=lifted,
                final_stability=stability,
                check_only=False,
            ),
        )
        print("EXPORTED", dest, result)
    finally:
        if p._raw_env is not None:
            p._raw_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--geometry", action="store_true")
    args = parser.parse_args()
    collect(args.src, args.dest, args.geometry)
