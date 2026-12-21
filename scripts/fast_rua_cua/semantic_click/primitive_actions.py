"""Semantic-click compiler and wire schema for the calibrated CUA demonstration pipeline."""

import math
import re

import numpy as np

from wiggle2click.semantic import adapter


def unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1e-8:
        raise ValueError("Direction is not observable")
    return np.asarray(v, dtype=float) / n


def clean(v):
    v = unit(v)
    for axis in ([1, 0], [-1, 0], [0, 1], [0, -1]):
        if np.dot(v, axis) > 0.9945:
            return axis
    return [round(float(x), 2) for x in v]


def wrist_direction(J, target_R, view=1):
    from wiggle2click.wrist import WristPlane

    return clean(WristPlane.from_view(J, view).direction(-target_R[:, 2]))


def next_tilt(J, now, target_R, views, tilt_deg):
    """Pick one improving move. Re-evaluate any remaining tilt after execution."""
    from wiggle2click.wrist import WristPlane

    current, goal = -now[:, 2], -target_R[:, 2]
    score = float(current @ goal)
    if score >= math.cos(math.radians(tilt_deg)):
        return None
    best = None
    for view in views:
        try:
            plane = WristPlane.from_view(J, view)
            direction = clean(plane.direction(goal))
            rv, predicted = plane.turn(current, direction)
        except ValueError:
            # A foreshortened projection can be unobservable in one camera.
            continue
        if np.linalg.norm(rv) <= math.radians(2):
            continue
        alignment = float(predicted @ goal)
        if alignment > score + 1e-8:
            score = alignment
            best = view, adapter({"action": "rotate", f"wrist_direction_v{view}": direction})
    return best


def yaw_command(now, target_R):
    if -now[2, 2] <= 0.70:
        return None
    from scipy.spatial.transform import Rotation

    yaw = float(np.rad2deg(Rotation.from_matrix(target_R @ now.T).as_rotvec()[2]))
    if abs(yaw) > 6.0:
        return dict(action="rotate", angle_deg=round(yaw, 1))
    return None


def pose(row):
    T = np.asarray(row["site"], dtype=float)
    return T[:3, 3], T[:3, :3]


def contact_run(parts, i, pos, now, J, *, closed, lifted):
    """Return the index of the last merged goto and command, or None."""
    if not closed or lifted:
        return None
    start = pose(parts[i][0])[0]
    first_dir = None
    last = start
    for j in range(i, len(parts)):
        prev, row, change = parts[j]
        if row["op"] != "goto" or change == "open":
            break
        goal, R = pose(row)
        delta = goal - last
        if (
            abs(delta[2]) >= 0.03
            or abs(goal[2] - start[2]) >= 0.035
            or R[:, 2] @ now[:, 2] < math.cos(math.radians(18))
        ):
            break
        step = np.linalg.norm(delta[:2])
        if first_dir is None:
            if step < 0.02:
                return None
            first_dir = unit(delta[:2])
        elif step > 0.005 and unit(delta[:2]) @ first_dir <= 0.75:
            break
        last, end = goal, j
    if first_dir is None or np.linalg.norm(last[:2] - start[:2]) < 0.05:
        return None
    displacement = last[:2] - pos[:2]
    distance = float(np.linalg.norm(displacement))
    if distance < 0.05 or unit(displacement) @ first_dir <= 0.75:
        return None
    cmd = dict(
        action="drag",
        start_target="current",
        direction_v1=clean(J[:2, :2] @ displacement),
        distance_cm=min(35, max(5, round(100 * distance + 3))),
    )
    return end, adapter(cmd)


def _try_project(fingertip_target, pool, xyz, *, margin=0):
    try:
        pair = fingertip_target(pool, xyz)
    except ValueError:
        return None
    if margin > 0 and any(c < margin or c > 1000 - margin for pt in pair for c in pt):
        return None
    return pair


def _drag_xy_command(J, disp_xy):
    dist = float(np.linalg.norm(disp_xy))
    if not (0.045 <= dist <= 0.355):
        return None
    return adapter(
        dict(
            action="drag",
            start_target="current",
            direction_v1=clean(J[:2, :2] @ disp_xy),
            distance_cm=min(35, max(5, round(100 * dist))),
        )
    )


def _inward_xy_candidates(J, current_xyz, target_xyz, err_msg):
    candidates = []

    def add(v):
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n < 1e-6:
            return
        u = np.asarray(v, dtype=float) / n
        if all(float(np.dot(u, prev)) < 0.98 for prev in candidates):
            candidates.append(u)

    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", err_msg)]
    if len(nums) >= 2:
        x1, y1 = nums[0], nums[1]
        px = (20.0 - x1) if x1 < 20.0 else ((980.0 - x1) if x1 > 980.0 else 0.0)
        py = (20.0 - y1) if y1 < 20.0 else ((980.0 - y1) if y1 > 980.0 else 0.0)
        if px != 0.0 or py != 0.0:
            add(np.linalg.lstsq(J[:2, :2], np.array([px, py]), rcond=1e-3)[0])
    back = current_xyz[:2] - target_xyz[:2]
    if np.linalg.norm(back) >= 0.02:
        add(back)
    if np.linalg.norm(target_xyz[:2]) >= 0.02:
        add(-target_xyz[:2])
    for axis in ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]):
        add(axis)
    return candidates


def _apply_out_of_frame(
    pool,
    fingertip_target,
    row,
    current_xyz,
    target_xyz,
    J,
    site,
    apply,
    finished,
    err,
    *,
    grip,
    next_part,
):
    """Reach an out-of-frame 3D waypoint using only valid in-frame clicks and horizontal drags."""
    from wiggle2click.geometry import extract_tcp_jacobian_4x3

    click_cmd = dict(action="click", target="demonstration waypoint", grounder_mode="point_2d")
    disp = target_xyz - current_xyz
    xy_dist = float(np.linalg.norm(disp[:2]))
    dz = float(disp[2])
    is_non_terminal_goto = next_part is not None and next_part[1]["op"] == "goto" and next_part[2] is None

    # 1. Nearly horizontal move into an out-of-frame XY: direct horizontal drag.
    if abs(dz) <= 0.035:
        cmd = _drag_xy_command(J, disp[:2])
        if cmd is not None:
            apply(row, cmd, "")
            return

    # 2. Non-terminal vertical apex slightly over the top/edge border: trim <= 4 cm along the segment.
    if is_non_terminal_goto and abs(dz) > 0.04 and xy_dist < 0.08:
        back_dir = unit(-disp)
        for trim in (0.01, 0.02, 0.03, 0.04):
            if trim >= float(np.linalg.norm(disp)):
                break
            trimmed = target_xyz + trim * back_dir
            pair = _try_project(fingertip_target, pool, trimmed, margin=15)
            if pair is not None:
                apply(row, click_cmd, "", pair)
                return

    # 3. General out-of-frame target: click an in-frame staging point at target z, then horizontal drag.
    inward_dirs = _inward_xy_candidates(J, current_xyz, target_xyz, str(err))
    for dist_cm in range(5, 36):
        offset_m = 0.01 * dist_cm
        for u_xy in inward_dirs:
            stage = np.array(
                [target_xyz[0] + offset_m * u_xy[0], target_xyz[1] + offset_m * u_xy[1], target_xyz[2]],
                dtype=float,
            )
            pair = _try_project(fingertip_target, pool, stage, margin=15)
            if pair is None:
                continue
            fallback_cmd = _drag_xy_command(J, target_xyz[:2] - stage[:2])
            if fallback_cmd is None:
                continue
            apply(row, click_cmd, "", pair)
            if finished():
                return
            # Skip dragging back out of frame if this was just an open-handed retreat before an in-frame goto.
            if grip == "open" and is_non_terminal_goto:
                next_goal = pose(next_part[1])[0]
                if (
                    next_goal[2] >= target_xyz[2] - 0.03
                    and _try_project(fingertip_target, pool, next_goal, margin=0) is not None
                ):
                    return
            p_after, _ = site(pool._adapter)
            J_after = extract_tcp_jacobian_4x3(pool._agent.J)
            cmd = _drag_xy_command(J_after, target_xyz[:2] - p_after[:2]) or fallback_cmd
            apply(row, cmd, "")
            return
    raise err


def compile_actions(pool, parts, site, apply, finished, *, tilt_deg, shift_mm):
    """Emit physical primitives. Only the later reviewed export supplies SFT wording."""
    from physical import fingertip_target

    from wiggle2click.geometry import extract_tcp_jacobian_4x3

    a = pool._adapter
    grip, lifted, close_z = "open", False, None
    i = 0
    while i < len(parts) and not finished():
        prev, row, change = parts[i]
        old, _ = pose(prev)
        goal, R = pose(row)
        if change and change != grip:
            apply(row, adapter(dict(action="gripper", state=change)), "")
            grip, lifted, close_z = change, False, old[2] if change == "close" else None
        if finished():
            break
        if close_z is not None and max(old[2], goal[2]) - close_z > 0.035:
            lifted = True
        if row["op"] in ("wait", "gripper"):
            i += 1
            continue
        p, now = site(a)
        J = extract_tcp_jacobian_4x3(pool._agent.J)
        drag = contact_run(parts, i, p, now, J, closed=grip == "close", lifted=lifted)
        if drag is not None:
            end, cmd = drag
            apply(parts[end][1], cmd, "")
            i = end + 1
            continue
        remaining = [1, 2]
        while remaining:
            choice = next_tilt(J, now, R, remaining, tilt_deg)
            if choice is None:
                break
            view, cmd = choice
            apply(row, cmd, "")
            remaining.remove(view)
            if finished():
                return
            _, now = site(a)
            J = extract_tcp_jacobian_4x3(pool._agent.J)
        yaw = yaw_command(now, R)
        if yaw:
            apply(row, adapter(yaw), "")
        if not finished() and np.linalg.norm(goal - old) >= 0.003:
            target_xyz = goal + np.array([0.0, 0.0, 0.001 * shift_mm], dtype=float)
            try:
                pair = fingertip_target(pool, target_xyz)
            except ValueError as err:
                if "out of frame" not in str(err):
                    raise
                p_now, _ = site(a)
                J_now = extract_tcp_jacobian_4x3(pool._agent.J)
                next_part = parts[i + 1] if i + 1 < len(parts) else None
                _apply_out_of_frame(
                    pool,
                    fingertip_target,
                    row,
                    p_now,
                    target_xyz,
                    J_now,
                    site,
                    apply,
                    finished,
                    err,
                    grip=grip,
                    next_part=next_part,
                )
            else:
                # Intermediate execution token only. Never use this as a training target.
                apply(
                    row,
                    dict(action="click", target="demonstration waypoint", grounder_mode="point_2d"),
                    "",
                    pair,
                )
        i += 1


def mark_contact_approach(events):
    """Label the two pre-contact waypoints from the subsequent physical contact."""
    for i, row in enumerate(events):
        if i < 3 or row["action"]["action"] != "drag":
            continue
        air, contact, close = events[i - 3 : i]
        if (
            close["action"] != {"action": "gripper", "state": "close"}
            or air["action"]["action"] != "click"
            or contact["action"]["action"] != "click"
        ):
            continue
        bodies = [b for b, sides in close["after"]["contacts"].items() if len(sides) == 2]
        if len(bodies) != 1 or "cabinet" not in bodies[0]:
            continue
        if air["after"]["contacts"]:
            continue
        body = bodies[0]
        air["intent"] = dict(kind="air", body=body, query="free space in front of the drawer handle")
        contact["intent"] = dict(kind="handle", body=body, query="the grasp point on the drawer handle")
