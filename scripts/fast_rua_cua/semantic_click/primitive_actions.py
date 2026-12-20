"""Semantic-click compiler and wire schema for the calibrated CUA demonstration pipeline."""

import math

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
            pair = fingertip_target(pool, goal + [0.0, 0.0, 0.001 * shift_mm])
            # Intermediate execution token only. Never use this as a training target.
            apply(
                row, dict(action="click", target="demonstration waypoint", grounder_mode="point_2d"), "", pair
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
