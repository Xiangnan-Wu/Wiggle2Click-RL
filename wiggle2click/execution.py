"""Per-command evidence. No simulator state, images or model text on the hot path."""
from contextvars import ContextVar
import os

import numpy as np


current = ContextVar("wiggle_execution", default=None)


def enabled(name):
    return os.getenv("WIGGLE_" + name) == "1"


def new_trace(state):
    return dict(initial_anchor=modes(state), initial_visibility=vector(state.tcp_visibility()),
                initial_tcp=vector(state.tcp_pixels()), raw_target=None,
                reanchors=0, probes=[],
                phases=[], grounding=[], retracks=0,
                single_view=bool((state.tcp_visibility()[::2] <= .2).any()),
                detailed=os.getenv("WIGGLE_EXECUTOR_LOG") == "detail")


def vector(x):
    return [float(v) if np.isfinite(v) else None for v in x]


def modes(state, locks=None):
    active = list(state.tcp_anchor_modes())
    for i in range(2):
        if locks and locks[i]:
            active[i] = locks[i]
        elif (state.rigid_tcp_pixels is not None and state.rigid_tcp_visibility is not None
              and state.rigid_tcp_visibility[2*i] > 0.05 and len(state.pixels) != 4):
            active[i] = "rigid"
    return active


def support(J, vis, dof=3):
    """Use only the coordinate rows and DOFs available to this controller."""
    v = np.clip(vis, 0., 1.)
    mask = v > 0.2  # same visibility convention as Broyden / reprobe
    matrix = J[mask, :dof] * np.sqrt(v[mask, None])
    finite = bool(np.isfinite(matrix).all() and np.isfinite(v).all())
    try:
        sv = np.linalg.svd(matrix, compute_uv=False) if finite and matrix.size else np.array([])
    except np.linalg.LinAlgError:
        finite, sv = False, np.array([])
    rank = int(np.sum(sv > sv[0] * max(matrix.shape) * np.finfo(float).eps)) if sv.size else 0
    views = int(mask.reshape(2, -1).any(axis=1).sum())
    return dict(views=views, dof=dof, rank=rank, singular_values=sv.tolist(),
                condition=float(sv[0] / sv[-1]) if rank == dof else None, finite=finite)


def endpoint(state, target, locks, J, wrms):
    tcp = state.tcp_pixels(locked_modes=locks)
    vis = state.tcp_visibility(locked_modes=locks)
    e = tcp - target
    q = support(J, vis)
    return dict(tcp=vector(tcp), anchor=modes(state, locks), visibility=vector(vis),
                pixel_errors=vector(np.linalg.norm(e.reshape(2, 2), axis=1)),
                weighted_rms=vector([wrms(e, vis)])[0], **q)


def record(**data):
    trace = current.get()
    if trace is not None:
        trace.update(data)


def reanchoring(state, J):
    trace = current.get()
    if trace is not None:
        trace["reanchors"] += 1
        if trace["detailed"] or os.getenv("WIGGLE_VALIDATE_JACOBIAN") in ("shadow", "1"):
            # Stored only until the probe is evaluated in light mode. No
            # fallback: tracker initialization invalidates the old frame.
            trace.setdefault("before_reanchor", []).append(dict(
                keypoints=vector(state.pixels), visibility=vector(state.visibility),
                anchor=modes(state), J=[vector(row) for row in J]))


def axis_end(state, target, moves, reason, J, servo):
    trace = current.get()
    if trace is None:
        return
    final = endpoint(state, target, None, servo._tcp_rows(J, state.visibility), servo.weighted_rms_error)
    trace["axis_moves"] = moves
    trace["single_view"] |= final["views"] < 2
    trace["axis"] = dict(target=vector(target), moves=moves, final=final, exit_reason=reason)


def log_pair(pair_id, role, p1, p2, epi, threshold):
    trace = current.get()
    if trace is not None:
        trace["grounding"].append(dict(
            pair_id=pair_id, role=role, pixels=vector(np.r_[p1, p2]),
            residual=vector([epi.residual])[0], violation=not bool(epi.is_consistent),
            threshold=float(threshold)))


class UnreliableJacobian(RuntimeError):
    def __init__(self, state):
        super().__init__("Unverified translation mapping after micro-probe")
        self.state = state


def check_translation(J, state, returns):
    """Compare the measured return legs with J dx vs a no-motion predictor.

    Central x/y fit uses + to -, z uses base to +. The return frames are
    not used for those fits. No world coordinates or camera calibration.
    """
    from wiggle2click.servo import WeightedBroydenServo

    rows = WeightedBroydenServo._tcp_rows(J, state.visibility)
    vis = state.tcp_visibility().copy()
    anchors = modes(state)
    legs = []
    for before, after, dx, fitted in returns:
        # Don't validate copied-forward rows, synthetic changes of anchor or
        # displacements in coordinates that dropped out between frames.
        leg_vis = np.minimum(before.tcp_visibility(), after.tcp_visibility())
        fitted_rows = WeightedBroydenServo._tcp_rows(
            fitted.astype(float)[:, None], state.visibility).ravel()
        leg_vis[fitted_rows < 1] = 0
        for i, pair in enumerate(zip(modes(before), modes(after))):
            if pair != (anchors[i], anchors[i]):
                leg_vis[2*i:2*i+2] = 0
        vis = np.minimum(vis, leg_vis)
        pred = rows[:, :3] @ dx[:3]
        obs = after.tcp_pixels() - before.tcp_pixels()
        legs.append(dict(dx=vector(dx[:3]), predicted=vector(pred), observed=vector(obs),
                         visibility=vector(leg_vis), residual=vector(obs - pred)))
    q = support(rows, vis)
    usable = np.where(vis > 0.2, vis, 0.)
    scores = []
    for key in ("residual", "observed"):
        values = np.array([leg[key] for leg in legs], dtype=float).reshape(-1, 4)
        sq = np.where(usable > 0, values ** 2 * usable, 0.)
        scores.append(sq.reshape(-1, 2, 2).sum(axis=(0, 2)))
    error, null = scores
    better = [bool(a < b) if np.isfinite(a+b) and b > 0 else None for a, b in zip(error, null)]
    reason = ("non_finite" if not q["finite"] or not np.isfinite(J[:, :3]).all()
              or not np.isfinite(error + null).all() else
              "insufficient_support" if q["rank"] < 3 or len(legs) != 3 else
              "no_predictive_gain" if error.sum() >= null.sum() else None)
    return dict(**q, anchor=anchors, returns=legs, residual_sse=vector(error), null_sse=vector(null),
                gain_by_view=better, dual_agreement=None if None in better else all(better),
                would_reject=reason is not None, reason=reason)
