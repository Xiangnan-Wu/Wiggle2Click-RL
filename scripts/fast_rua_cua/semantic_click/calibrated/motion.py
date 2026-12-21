"""Compile curved teacher motion into measured SE(3) waypoints, never invented actions."""

import numpy as np


def simplify_arc(start, block, tolerance=0.006, angular_deg=16.0):
    """Retain actual intermediate poses where a straight move would cut the corner.

    This is a candidate approximation only. An arc is not guaranteed to work as
    discrete CUA actions. Its entire manipulation still has to pass fresh replay.
    """
    if not block or tolerance <= 0 or angular_deg <= 0:
        raise ValueError("invalid arc")
    rows = [start] + list(block)
    transforms = np.asarray([r["site"] for r in rows], float)
    if transforms.shape != (len(rows), 4, 4) or not np.isfinite(transforms).all():
        raise ValueError("invalid transforms")
    path = transforms[:, :3, 3]
    rot = transforms[:, :3, :3]

    def split(l, r):
        if r == l + 1:
            return [r]
        delta = path[r] - path[l]
        rel = path[l + 1 : r] - path[l]
        t = np.clip(rel @ delta / max(float(delta @ delta), 1.0e-12), 0.0, 1.0)
        err = np.linalg.norm(rel - t[:, None] * delta, axis=1)
        turn = np.rad2deg(
            np.arccos(np.clip((np.einsum("ij,kij->k", rot[l], rot[l + 1 : r + 1]) - 1) / 2, -1, 1))
        )
        if max(err) > tolerance:
            k = l + 1 + int(np.argmax(err))
        elif max(turn) > angular_deg:
            k = (l + r) // 2
        else:
            return [r]
        return split(l, k) + split(k, r)

    return [rows[i] for i in split(0, len(rows) - 1)]


def waypoints(prev, block):
    if not block or len({r["op"] for r in block}) != 1:
        raise ValueError("ambiguous motion")
    op = block[0]["op"]
    if op not in ("goto", "wait", "gripper", "arc", "push_arc", "home"):
        raise ValueError(f"unsupported tool motion {op}")
    # Split a tool call cleanly if its gripper command reverses sign mid-call.
    sub_blocks = []
    cur = []
    cur_sign = None
    for r in block:
        s = int(np.sign(r["action"][-1])) if abs(r["action"][-1]) > 0.1 else 0
        if s != 0 and cur_sign is not None and s != cur_sign:
            sub_blocks.append((cur, cur_sign))
            cur = [r]
            cur_sign = s
        else:
            cur.append(r)
            if s != 0:
                cur_sign = s
    if cur:
        sub_blocks.append((cur, cur_sign))
    for sub, sign in sub_blocks:
        grip = ("close" if sign == 1 else "open") if sign else None
        steps = simplify_arc(prev, sub) if op in ("arc", "push_arc", "home") else [sub[-1]]
        for i, r in enumerate(steps):
            yield prev, r, grip if not i else None
            prev = r
