"""LIBERO-only diagnostics. Never put simulator state, masks or predicates in model inputs."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from replay import angles, site

CAMERAS = ("agentview", "sideview")


def digest(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def lines(f):
    return [json.loads(x) for x in Path(f).read_text().splitlines() if x.strip()]


def dump(f, obj):
    Path(f).write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False) + "\n")


def write_rows(f, rows):
    with Path(f).open("w") as out:
        for r in rows:
            out.write(json.dumps(r, allow_nan=False, ensure_ascii=False) + "\n")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def finger(name):
    if name.startswith(("gripper0_leftfinger", "gripper0_finger_joint1")):
        return "left"
    if name.startswith(("gripper0_rightfinger", "gripper0_finger_joint2")):
        return "right"
    return None


def scene(pool):
    a = pool._adapter
    s = a.sim
    m = s.model
    e = pool._raw_env.env
    xyz, R = site(a)
    bodies = {
        m.body_id2name(i): s.data.body_xpos[i].tolist()
        for i in range(m.nbody)
        if any((m.body_id2name(i) or "").startswith(o + "_") for o in e.obj_body_id)
    }
    contacts = {}
    for i in range(s.data.ncon):
        c = s.data.contact[i]
        x, y = [m.body_id2name(m.geom_bodyid[g]) or "" for g in (c.geom1, c.geom2)]
        for u, v in ((x, y), (y, x)):
            if finger(u) and v in bodies:
                contacts.setdefault(v, set()).add(finger(u))
    goals = e.parsed_problem["goal_state"]
    return dict(
        xyz_m=xyz.tolist(),
        rotmat=R.tolist(),
        rpy_deg=angles(R),
        width_m=float(a.gripper_opening_m()),
        objects=bodies,
        contacts={k: sorted(v) for k, v in contacts.items()},
        goals={" ".join(g): bool(e._eval_predicate(g)) for g in goals},
    )


def project(pool, p):
    return np.array([pool._tracker._proj(cam, np.asarray(p)) * 1000 / 511 for cam in CAMERAS])


def fingertip_target(pool, xyz):
    offsets = pool._tracker.offsets()[:2]
    uv = np.array([project(pool, np.asarray(xyz) + d) for d in offsets])
    # The target is the projected *midpoint*. Clipping an individual finger
    # biases a valid centroid at the image boundary.
    mid = uv.round().mean(0).round()
    check(
        np.isfinite(mid).all() and mid.min() >= 0 and mid.max() <= 1000,
        f"midpoint out of frame {mid.tolist()}",
    )
    return mid.astype(int).tolist()


def snapshot(pool, session, directory, turn, pair):
    """Capture the unmarked pre-action images and the *visible* support of each body."""
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    sim = pool._adapter.sim
    batch = pool.sessions[session]["last_batch"]
    views = {}
    for i, (cam, rgb) in enumerate(zip(CAMERAS, [batch.view1, batch.view2])):
        check(rgb.shape[:2] == (512, 512), "projection scale")
        path = directory / f"t{turn:02d}_v{i + 1}_raw.png"
        Image.fromarray(rgb).save(path)
        seg = sim.render(camera_name=cam, width=512, height=512, segmentation=True)[::-1]
        # mjOBJ_GEOM = 5. Never index an unassigned pixel as the last body.
        valid = (seg[..., 0] == 5) & (seg[..., 1] >= 0) & (seg[..., 1] < sim.model.ngeom)
        ids = np.full(valid.shape, -1, dtype=int)
        ids[valid] = sim.model.geom_bodyid[seg[..., 1][valid]]
        visible = {}
        u, v = np.asarray(pair[i]) * 511 / 1000
        for idx in np.unique(ids):
            if idx <= 0:
                continue
            name = sim.model.body_id2name(idx) or ""
            if not any(name.startswith(k + "_") for k in pool._raw_env.env.obj_body_id):
                continue
            y, x = np.where(ids == idx)
            bounds = np.array([x.min(), y.min(), x.max(), y.max()]) * 1000 / 511
            visible[name] = dict(
                pixels=len(x),
                nearest_px=round(float(np.hypot(x - u, y - v).min()), 2),
                bbox=bounds.round().astype(int).tolist(),
            )
        views[f"v{i + 1}"] = dict(camera=cam, file=path.name, sha256=digest(path), visible=visible)
    return views


def stable(pool, out, release=True):
    """Diagnostic only, never append to the training episode or rescue a missed goal."""
    a = pool._adapter
    check(a.is_success(), "task not complete before stability test")
    if release:
        a.set_gripper("open")
    opened = bool(a.is_success())
    # Hold the release position, without any additional motion.
    p = a._ee_pos().copy()
    results = []
    for _ in range(40):
        a._inner_step(p, a._rot_ref, -1.0 if release else a._gripper_cmd)
        results.append(bool(a.is_success()))
    obs = a.read_cameras()
    Image.fromarray(np.hstack([obs.view1, obs.view2])).save(Path(out) / "after_release.png")
    return dict(
        release=release,
        after_open=opened,
        success_ticks_40=sum(results),
        final_goals=scene(pool)["goals"],
        stable=opened and all(results),
    )


def run_step(pool, session, event, text, directory=None, pair=None):
    cmd = event["action"]
    turn = pool.sessions[session]["turn_idx"]
    before = scene(pool)
    views = None
    if directory is not None and cmd["action"] == "click":
        if pair is None:
            pair = event["targets"] if event["targets"][0] is not None else [cmd["view1"], cmd["view2"]]
        views = snapshot(pool, session, directory, turn, pair)
    v1, v2 = event["targets"]
    obs = pool.step_session(session, thought_cot=text, action_dict=cmd, grounder_v1=v1, grounder_v2=v2)
    check(not obs.get("epipolar_rejected"), f"epipolar rejection at {turn}")
    check(pool.sessions[session]["turn_idx"] == turn + 1, "turn not executed")
    after = scene(pool)
    return dict(
        **{k: event[k] for k in ("action", "targets", "teacher_step", "seq", "source_op") if k in event},
        turn=turn,
        before=before,
        after=after,
        views=views,
        success=bool(obs["success"]),
        done=bool(obs["done"]),
        epipolar_rejected=False,
        epipolar_residual=obs.get("epipolar_residual"),
        slip=bool(obs.get("slip_alert")),
        message=obs.get("outcome_message"),
        contact_triggered=obs.get("contact_triggered"),
    )
