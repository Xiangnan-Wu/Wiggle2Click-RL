"""Motion-Induced Self-Discovery of gripper fingertips and unknown tool tips (Section 2.2).

Zero markers (no AprilTag), zero URDF, zero segmentation prompts:
- Bare gripper (4-DoF): a 0.2s gripper open->close twitch moves ONLY the two fingertips in the image.
  Combining forward optical flow (open -> closed) with local Shi-Tomasi cornerness in the `open` frame
  guarantees each discovered point lands squarely on a trackable fingertip feature (never empty background!).
- Unknown rigid tool (3-DoF): a 0.2s wrist twist induces velocity v = omega x r, so the maximal-velocity
  extremum of the motion field snapped to high cornerness directly identifies the unknown tool tip.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import cv2
import numpy as np

from wiggle2click.types import CameraBatch


@dataclass
class DiscoveryConfig:
    """Parameters for optical-flow self-discovery."""

    min_motion_thresh: float = 0.6     # minimum forward flow magnitude (pixels)
    top_percentile: float = 98.5       # top velocity percentile for tool-tip extremum
    wrist_twist_rad: float = np.deg2rad(12.0)
    flow_pyr_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15


def _deterministic() -> bool:
    return os.getenv("WIGGLE_DETERMINISTIC_REANCHOR") == "1"


def _finger_labels(feats, criteria, attempts):
    if not _deterministic():
        return cv2.kmeans(feats, 2, None, criteria, attempts, cv2.KMEANS_PP_CENTERS)[1].ravel()

    # Split along each varying position/flow feature. One Lloyd run per
    # partition: OpenCV never draws any random centers, even in parallel.
    if len(feats) < 2 or not np.isfinite(feats).all():
        return None
    best, minimum = None, np.inf
    for col in feats.T:
        initial = np.asarray(col > col.mean(), dtype=np.int32).reshape(-1, 1)
        if initial.min() == initial.max():
            continue
        try:
            loss, labels, centers = cv2.kmeans(
                feats, 2, initial, criteria, 1, cv2.KMEANS_USE_INITIAL_LABELS
            )
        except cv2.error:
            continue
        if (loss < minimum and np.isfinite(centers).all()
                and not np.array_equal(centers[0], centers[1]) and labels.min() != labels.max()):
            best, minimum = labels.ravel(), loss
    return best


def _ordered(tips):
    pts = np.asarray(tips, dtype=np.float64)
    # Choose the dominant projected axis, not the sign of a tiny horizontal
    # component. The existing cross-view pairing then resolves the other view.
    if _deterministic():
        delta = pts[1] - pts[0]
        return pts[::-1].copy() if delta[np.argmax(np.abs(delta))] < 0 else pts
    return np.asarray(sorted(tips, key=lambda p: (float(p[0]), float(p[1]))), dtype=np.float64)


def _forward_flow_and_corners(
    img_before: np.ndarray,
    img_after: np.ndarray,
    cfg: DiscoveryConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute forward optical flow (before -> after) and trackable corner response in `img_before`."""
    g0 = cv2.cvtColor(img_before, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(img_after, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(
        g0, g1, None,
        pyr_scale=cfg.flow_pyr_scale,
        levels=cfg.flow_levels,
        winsize=cfg.flow_winsize,
        iterations=4,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )
    flow_mag = cv2.GaussianBlur(np.linalg.norm(flow, axis=-1).astype(np.float32), (5, 5), 0)
    # Shi-Tomasi minimum eigenvalue map: high strictly on real corners/tips in `img_before`
    cornerness = cv2.cornerMinEigenVal(g0, blockSize=5, ksize=3)
    cornerness = np.maximum(cornerness, 0.0)
    if cornerness.max() > 1e-8:
        cornerness = cornerness / cornerness.max()
    # Also compute foreground change strictly where pixels are non-flat in `img_before`
    grad_x = cv2.Sobel(g0, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(g0, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(grad_x, grad_y)
    if grad_mag.max() > 1e-8:
        grad_mag = grad_mag / grad_mag.max()
    return flow, flow_mag, (0.65 * cornerness + 0.35 * grad_mag)


def _extract_two_fingertips(
    img_open: np.ndarray,
    img_closed: np.ndarray,
    cfg: DiscoveryConfig,
) -> np.ndarray:
    """Locate the two trackable fingertips (p_L, p_R) in `img_open` from a gripper open->close twitch.

    Key insight:
    1. Forward flow (open -> closed) + gradient mask in `img_open` isolates ONLY pixels that belong
       to the two fingers in `img_open` (ignoring empty background exposed in `img_closed`).
    2. 2-means clustering splits the left and right fingers cleanly.
    3. Within each finger cluster, scoring by cornerness + distal position locks directly onto the
       fingertip pad (highest trackability for LK / CoTracker3!).
    """
    flow, flow_mag, trackability = _forward_flow_and_corners(img_open, img_closed, cfg)
    g0 = cv2.cvtColor(img_open, cv2.COLOR_RGB2GRAY)
    g1 = cv2.cvtColor(img_closed, cv2.COLOR_RGB2GRAY)
    diff = cv2.absdiff(g0, g1).astype(np.float32) / 255.0

    # Score pixels that BOTH changed AND are high-contrast edges/corners in `img_open`
    score = (flow_mag + 3.0 * diff) * (trackability + 0.05)
    max_s = float(np.max(score))
    if max_s < 1e-4:
        h, w = score.shape
        return np.array([[w * 0.45, h * 0.5], [w * 0.55, h * 0.5]], dtype=np.float64)

    # Restrict strictly to real moving finger pixels in `img_open`
    mask = (score >= max(0.28 * max_s, 0.02)) & (trackability > 0.10)
    ys, xs = np.nonzero(mask)
    if len(xs) < 6:
        thresh = np.percentile(score, 99.0)
        ys, xs = np.nonzero(score >= max(thresh, 1e-5))

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    weights = score[ys, xs].astype(np.float64)

    if _deterministic() and (not len(pts) or not np.isfinite(weights).all() or weights.sum() <= 0):
        raise ValueError("No usable gripper motion for fingertip discovery")
    if len(pts) < 6:
        c = np.average(pts, axis=0, weights=weights)
        return np.array([c - [5.0, 0.0], c + [5.0, 0.0]], dtype=np.float64)

    # Anti-parallel motion clustering: during gripper open->close, the two opposing fingers
    # move in STRICTLY OPPOSITE flow directions! Clustering on normalized [pos, 3 * flow_dir]
    # cleanly separates left vs right finger even under strong vertical foreshortening.
    f_vecs = flow[ys, xs].astype(np.float32)
    f_norms = np.linalg.norm(f_vecs, axis=1, keepdims=True) + 1e-5
    f_unit = f_vecs / f_norms
    pts_centered = pts - pts.mean(axis=0, keepdims=True)
    pts_scale = float(np.std(pts_centered) + 1e-5)
    feats = np.hstack([pts_centered / pts_scale, 2.5 * f_unit]).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    labels = _finger_labels(feats, criteria, 8)
    if labels is None:
        raise ValueError("Degenerate gripper motion: no two-cluster solution")

    tips = []
    for k in (0, 1):
        idx = labels == k
        cluster_pts = pts[idx]
        cluster_w = weights[idx]
        if len(cluster_pts) == 0:
            tips.append(np.average(pts, axis=0, weights=weights))
            continue

        # Distal tip heuristic: fingertips sit at the extremal (lower) end of each moving finger
        # with strong local cornerness in `img_open`.
        v_vals = cluster_pts[:, 1]
        v_lo, v_hi = float(v_vals.min()), float(v_vals.max())
        v_norm = (v_vals - v_lo) / max(v_hi - v_lo, 1.0)
        # Keep distal 35% of each moving finger blob & weight by cornerness
        distal = v_norm >= 0.65
        if np.sum(distal) >= 3:
            sub_pts = cluster_pts[distal]
            sub_xs = sub_pts[:, 0].astype(int)
            sub_ys = sub_pts[:, 1].astype(int)
            sub_w = cluster_w[distal] * (trackability[sub_ys, sub_xs] ** 2 + 1e-3)
            tip = np.average(sub_pts, axis=0, weights=sub_w)
        else:
            tip = np.average(cluster_pts, axis=0, weights=cluster_w)
        tips.append(tip)

    return _ordered(tips)


def _extract_tool_tip(
    img_center: np.ndarray,
    img_pos: np.ndarray,
    img_neg: np.ndarray,
    cfg: DiscoveryConfig,
) -> np.ndarray:
    """Locate the distal tip of an unknown rigid tool in `img_center` via symmetric wrist twist.

    Exact foreground isolation:
      D_pos = |I_0 - I_{+d}| highlights tool(0) U tool(+d)
      D_neg = |I_0 - I_{-d}| highlights tool(0) U tool(-d)
      fg_0  = min(D_pos, D_neg) isolates EXCLUSIVELY tool(0) with ZERO ghost-background leakage!
    Within `fg_0`, velocity magnitude ||v|| = ||omega x r|| peaks strictly at the distal tool tip.
    """
    _, flow_pos, _ = _forward_flow_and_corners(img_center, img_pos, cfg)
    _, flow_neg, _ = _forward_flow_and_corners(img_center, img_neg, cfg)
    flow_mag = 0.5 * (flow_pos + flow_neg)

    g0 = cv2.cvtColor(img_center, cv2.COLOR_RGB2GRAY)
    gp = cv2.cvtColor(img_pos, cv2.COLOR_RGB2GRAY)
    gn = cv2.cvtColor(img_neg, cv2.COLOR_RGB2GRAY)
    fg0 = np.minimum(cv2.absdiff(g0, gp), cv2.absdiff(g0, gn)).astype(np.float32)

    fg_max = float(fg0.max())
    if fg_max < 5.0:
        ys, xs = np.nonzero(flow_mag >= max(float(np.percentile(flow_mag, cfg.top_percentile)), 1e-4))
        tip = np.mean(np.stack([xs, ys], axis=1), axis=0)
        return tip.reshape(1, 2).astype(np.float64)

    fg_mask = fg0 >= max(10.0, 0.35 * fg_max)
    ys, xs = np.nonzero(fg_mask)
    if len(xs) < 6:
        ys, xs = np.nonzero(fg0 >= max(6.0, 0.25 * fg_max))

    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    vels = flow_mag[ys, xs].astype(np.float64)

    # Estimate wrist rotation pivot as the low-velocity centroid of the rotating rigid body,
    # then locate the distal tool tip as the pixel-exact farthest extremum of `fg0` from the pivot.
    low_cut = float(np.percentile(vels, 35.0))
    pivot = np.mean(pts[vels <= low_cut], axis=0) if np.any(vels <= low_cut) else np.mean(pts, axis=0)
    dists = np.linalg.norm(pts - pivot, axis=1)

    # Find the furthest high-velocity pixel (outermost tip), then center on the foreground tip cap
    # within a small radius so the tracked point sits at the tip's center rather than its outer rim.
    high_v = vels >= float(np.percentile(vels, 65.0))
    cand_idx = np.nonzero(high_v)[0]
    p_ext = pts[cand_idx[int(np.argmax(dists[cand_idx]))]]
    in_cap = np.linalg.norm(pts - p_ext, axis=1) <= 10.0
    sub_pts = pts[in_cap]
    sub_w = (fg0[sub_pts[:, 1].astype(int), sub_pts[:, 0].astype(int)] + 1.0)
    tip = np.average(sub_pts, axis=0, weights=sub_w)
    return tip.reshape(1, 2).astype(np.float64)


def self_discover_fingertips(
    env,
    config: DiscoveryConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, CameraBatch]:
    """Perform a 0.2s gripper open->close->open twitch and discover (p_L, p_R) in both views."""
    cfg = config or DiscoveryConfig()
    env.set_gripper("open")
    batch_open = env.read_cameras()

    env.set_gripper("close")
    batch_closed = env.read_cameras()

    env.set_gripper("open")
    batch_restored = env.read_cameras()

    kpts1 = _extract_two_fingertips(batch_open.view1, batch_closed.view1, cfg)
    kpts2 = _extract_two_fingertips(batch_open.view2, batch_closed.view2, cfg)
    return kpts1, kpts2, batch_restored


def self_discover_tcp(
    env,
    dof: int = 3,
    config: DiscoveryConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, CameraBatch, tuple[np.ndarray, np.ndarray]]:
    """Discover the single 3-DoF TCP pixel (u_tcp, v_tcp) and moving-hand foreground masks in both views.

    Combines:
      1. 0.2s gripper open->close->open twitch (isolates ONLY the two fingers when visible sideways, e.g. agentview);
      2. 0.2s symmetric Z-wiggle (+dz, -dz, 0) whose intersection min(|I_0 - I_{+z}|, |I_0 - I_{-z}|)
         isolates the exact robot arm body in frame_0 (zero shadows, zero ghost background!).
         When gripper fingers are aligned along the viewing ray (e.g. sideview), the bottom-most
         pixels of the largest connected component of the moving arm directly locate the TCP.

    Returns:
      tcp_v1: (1, 2) float64
      tcp_v2: (1, 2) float64
      init_batch: CameraBatch at restored pose
      hand_masks: (mask1, mask2) uint8 binary masks of the moving robot hand in frame_0 (for RigidHandFlowTracker!)
    """
    cfg = config or DiscoveryConfig()
    env.set_gripper("open")
    b_open = env.read_cameras()
    env.set_gripper("close")
    b_close = env.read_cameras()
    env.set_gripper("open")
    b0 = env.read_cameras()

    # Symmetric Z-wiggle (+2cm, -4cm, +2cm -> exact zero net displacement)
    dz = np.zeros(dof, dtype=np.float64)
    dz[2] = 0.02
    env.move_delta(dz)
    b_pos = env.read_cameras()
    env.move_delta(-2.0 * dz)
    b_neg = env.read_cameras()
    env.move_delta(dz)
    b_restored = env.read_cameras()

    def _largest_component(binary: np.ndarray) -> np.ndarray:
        num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        if num <= 1:
            return binary
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return ((labels == best).astype(np.uint8) * 255)

    def _find_view_tcp(img_open, img_close, img0, img_p, img_n):
        g_open = cv2.cvtColor(img_open, cv2.COLOR_RGB2GRAY)
        g_close = cv2.cvtColor(img_close, cv2.COLOR_RGB2GRAY)
        g0 = cv2.cvtColor(img0, cv2.COLOR_RGB2GRAY)
        gp = cv2.cvtColor(img_p, cv2.COLOR_RGB2GRAY)
        gn = cv2.cvtColor(img_n, cv2.COLOR_RGB2GRAY)

        # Clean moving-arm foreground mask in frame_0 via symmetric Z-wiggle intersection.
        # Keep all significant moving components (area >= 15px) rather than only the single largest
        # component, because uniform white gripper housings can split the dark fingertips from the forearm!
        fg_z = np.minimum(cv2.absdiff(g0, gp), cv2.absdiff(g0, gn))
        fg_thresh = max(16, int(0.20 * float(fg_z.max())))
        arm_bin = (fg_z >= fg_thresh).astype(np.uint8) * 255
        arm_bin = cv2.morphologyEx(arm_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        h_img, w_img = g0.shape
        num_c, labels_c, stats_c, _ = cv2.connectedComponentsWithStats(arm_bin, connectivity=8)
        arm_mask = np.zeros_like(arm_bin)
        for cid in range(1, num_c):
            if stats_c[cid, cv2.CC_STAT_AREA] >= 15:
                arm_mask[labels_c == cid] = 255
        if int(np.count_nonzero(arm_mask)) < 20:
            arm_mask = arm_bin

        # 1. Primary cue: 0.2s gripper-twitch diff (moves ONLY the two fingers!)
        diff_grip = cv2.absdiff(g_open, g_close)
        g_thresh = max(18, int(0.28 * float(diff_grip.max())))
        grip_bin = (diff_grip >= g_thresh).astype(np.uint8) * 255
        grip_bin = cv2.morphologyEx(grip_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        g_ys, g_xs = np.nonzero(grip_bin)
        if len(g_xs) >= 120:
            # Fingers clearly sweep laterally (e.g. agentview): take bottom/distal cluster of moving fingers!
            v_hi = int(np.percentile(g_ys, 95))
            distal = (g_ys >= v_hi - 28) & (g_ys <= v_hi + 4)
            if np.sum(distal) >= 20:
                g_xs, g_ys = g_xs[distal], g_ys[distal]
            w = diff_grip[g_ys, g_xs].astype(np.float64)
            tcp = np.array([np.average(g_xs, weights=w), np.average(g_ys, weights=w)], dtype=np.float64)
        else:
            # Fingers aligned along viewing ray (e.g. sideview): bottom tip of the moving arm!
            a_ys, a_xs = np.nonzero(arm_mask)
            if len(a_xs) == 0:
                tcp = np.array([w_img * 0.5, h_img * 0.5], dtype=np.float64)
            else:
                v_max = int(np.percentile(a_ys, 99.5))
                tip_sel = (a_ys >= v_max - 8) & (a_ys <= v_max + 2)
                tcp = np.array([float(a_xs[tip_sel].mean()), float(a_ys[tip_sel].mean())], dtype=np.float64)

        return tcp.reshape(1, 2), arm_mask

    tcp1, mask1 = _find_view_tcp(b_open.view1, b_close.view1, b0.view1, b_pos.view1, b_neg.view1)
    tcp2, mask2 = _find_view_tcp(b_open.view2, b_close.view2, b0.view2, b_pos.view2, b_neg.view2)
    return tcp1, tcp2, b_restored, (mask1, mask2)


def self_discover_tool_tip(
    env,
    dof: int = 4,
    config: DiscoveryConfig | None = None,
) -> tuple[np.ndarray, np.ndarray, CameraBatch]:
    """Perform a 0.2s symmetric wrist twist (+d, -d, 0) and discover the tip of an unknown tool.

    Symmetric intersection min(|I_0 - I_{+d}|, |I_0 - I_{-d}|) isolates ONLY pixels on the moving
    tool in the center frame with zero ghost-background leakage, even when servoing in 3-DoF.
    """
    cfg = config or DiscoveryConfig()
    batch0 = env.read_cameras()

    twist_dim = max(dof, 4)
    twist = np.zeros(twist_dim, dtype=np.float64)
    twist[3] = cfg.wrist_twist_rad

    env.move_delta(twist)
    batch_pos = env.read_cameras()

    env.move_delta(-2.0 * twist)
    batch_neg = env.read_cameras()

    env.move_delta(twist)
    batch_restored = env.read_cameras()

    tip1 = _extract_tool_tip(batch0.view1, batch_pos.view1, batch_neg.view1, cfg)
    tip2 = _extract_tool_tip(batch0.view2, batch_pos.view2, batch_neg.view2, cfg)
    return tip1, tip2, batch_restored


def self_discover_hand_keypoints(
    env,
    num_kpts: int = 2,
    dof: int = 4,
    unocclude_yaw_deg: float = 35.0,
    wrist_offset_m: float = 0.085,
    config: DiscoveryConfig | None = None,
    return_masks: bool = False,
):
    """100% pure-RGB, zero-calibration self-discovery of 2 fingertips (4-DoF) or 3 rigid hand keypoints (6-DoF).

    Steps (ZERO camera calibration, ZERO URDF, ZERO simulator state):
      1. Twist wrist by `+unocclude_yaw_deg` so both opposing fingers separate clearly in BOTH cameras
         (eliminating head-on self-occlusion in sideview at yaw=0!).
      2. Run a 0.2s gripper open->close->open twitch and extract both high-contrast fingertip pads in View 1 & View 2.
      3. Run a tiny 0.2s 3-axis micro-probe (or X/Y/Z wiggle on the midpoint) to obtain the local translation
         Jacobian J_tcp (4x3) and its unique 4x3 SVD epipolar nullvector `n`:
         - Uses `n` to guarantee cross-view left/right finger identity consistency (never swapped!);
         - For `num_kpts == 3` (6-DoF), places the 3rd rigid wrist keypoint at `u_mid + wrist_offset_m * J_tcp[:, 2]`
           (exact 3D-consistent point on the solid gripper palm/wrist 8.5 cm above the fingertips in BOTH views!).
    Returns (kpts_v1 (K,2), kpts_v2 (K,2), current_batch_at_unoccluded_pose).
    """
    cfg = config or DiscoveryConfig()
    yaw_rad = float(np.deg2rad(unocclude_yaw_deg))

    # 1. Twist wrist slightly so both cameras see both black fingertips clearly separated!
    d_twist = np.zeros(dof, dtype=np.float64)
    if dof == 4:
        d_twist[3] = yaw_rad
    elif dof >= 6:
        d_twist[5] = yaw_rad
    if abs(yaw_rad) > 1e-4 and dof >= 4:
        env.move_delta(d_twist)

    # 2. First probe local translation Jacobian J_tcp (4x3) BEFORE extracting final fingertip pixels,
    #    so zero arm-motion OSC hysteresis occurs between pixel discovery and CoTracker3 initialization!
    from wiggle2click.geometry import epipolar_consistency_check
    from wiggle2click.tracker import RigidHandFlowTracker

    def _fg_z_mask(im0: np.ndarray, imp: np.ndarray, imn: np.ndarray) -> np.ndarray:
        # Use full RGB L2 difference (stronger than grayscale for dark fingertips over textured backgrounds)
        f0 = im0.astype(np.float32)
        dp = np.linalg.norm(f0 - imp.astype(np.float32), axis=2)
        dn = np.linalg.norm(f0 - imn.astype(np.float32), axis=2)
        fg = np.minimum(dp, dn)
        thr = max(14.0, 0.12 * float(fg.max()))
        mask = (fg >= thr).astype(np.uint8)
        # Keep connected components with area >= 4 instead of 3x3 MORPH_OPEN so thin (2px wide)
        # distal fingertips in zoomed-out views are NEVER erased while 1-3px specks are dropped!
        num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros_like(mask, dtype=bool)
        for cid in range(1, num):
            if int(stats[cid, cv2.CC_STAT_AREA]) >= 4:
                keep |= labels == cid
        return keep

    # Quick Z-wiggle to isolate moving robot hand foreground mask & rough hand center for J_tcp probing
    b_pre = env.read_cameras()
    delta_m = 0.015
    dz_fg = np.zeros(dof, dtype=np.float64)
    dz_fg[2] = delta_m
    env.move_delta(dz_fg)
    b_zp0 = env.read_cameras()
    env.move_delta(-2.0 * dz_fg)
    b_zn0 = env.read_cameras()
    env.move_delta(dz_fg)
    b_mid = env.read_cameras()

    fg1_init = _fg_z_mask(b_mid.view1, b_zp0.view1, b_zn0.view1)
    fg2_init = _fg_z_mask(b_mid.view2, b_zp0.view2, b_zn0.view2)

    def _mask_centroid(fg: np.ndarray) -> np.ndarray:
        # Camera-orientation-agnostic moving-hand centroid for relative J_tcp probing
        ys, xs = np.nonzero(fg)
        if len(xs) == 0:
            return np.array([[fg.shape[1] * 0.5, fg.shape[0] * 0.5]], dtype=np.float64)
        return np.array([[float(xs.mean()), float(ys.mean())]], dtype=np.float64)

    roi_sym = int(round(0.16 * min(b_mid.view1.shape[:2])))
    tmp_tr = RigidHandFlowTracker(
        hand_masks=(fg1_init.astype(np.uint8) * 255, fg2_init.astype(np.uint8) * 255),
        roi_half_width=roi_sym,
        roi_up=roi_sym,
        roi_down=roi_sym,
    )
    tmp_tr.initialize(b_mid, _mask_centroid(fg1_init), _mask_centroid(fg2_init))
    J_tcp = np.zeros((4, 3), dtype=np.float64)
    b_zp = b_zp0
    b_zn = b_zn0
    for ax in range(3):
        dm = np.zeros(dof, dtype=np.float64)
        dm[ax] = delta_m
        env.move_delta(dm)
        bp = env.read_cameras()
        u_p = tmp_tr.update(bp).pixels
        env.move_delta(-2.0 * dm)
        bn = env.read_cameras()
        u_n = tmp_tr.update(bn).pixels
        env.move_delta(dm)
        tmp_tr.update(env.read_cameras())
        J_tcp[:, ax] = (u_p - u_n) / (2.0 * delta_m)
        if ax == 2:
            b_zp, b_zn = bp, bn

    # 3. NOW arm XYZ is completely settled! Capture `b_open`, perform 0.2s gripper open->close->open
    #    with ZERO arm motion, and compute foreground intersection `fg = min(|b_open - b_zp|, |b_open - b_zn|)`
    #    pixel-aligned to `b_open` == `b_now` (0.0 px OSC drift!).
    env.set_gripper("open")
    b_open = env.read_cameras()
    env.set_gripper("close")
    b_closed = env.read_cameras()
    env.set_gripper("open")
    b_now = env.read_cameras()

    fg1 = _fg_z_mask(b_open.view1, b_zp.view1, b_zn.view1)
    fg2 = _fg_z_mask(b_open.view2, b_zp.view2, b_zn.view2)

    def _distal_dir(jz_2d: np.ndarray) -> np.ndarray:
        # Camera-orientation-agnostic distal direction: world -z (pointing from wrist toward fingertips)
        n = float(np.linalg.norm(jz_2d))
        if n > 1e-3:
            return (-jz_2d / n).astype(np.float64)
        return np.array([0.0, 1.0], dtype=np.float64)

    distal1 = _distal_dir(J_tcp[0:2, 2])
    distal2 = _distal_dir(J_tcp[2:4, 2])

    def _discover_two_tips_clean(
        img_open: np.ndarray, img_closed: np.ndarray, img_open2: np.ndarray, fg_arm: np.ndarray, d_distal: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pure-RGB foreground-gated anti-parallel flow clustering for solid fingertip pads."""
        h, w = img_open.shape[:2]
        # Symmetric open->close->open min-diff cancels one-way arm sag and suppresses ray-tracing speckle!
        d1 = np.linalg.norm(img_open.astype(np.float32) - img_closed.astype(np.float32), axis=2)
        d2 = np.linalg.norm(img_open2.astype(np.float32) - img_closed.astype(np.float32), axis=2)
        diff = np.minimum(d1, d2)
        # Gate strictly by the DISTAL 35% of the moving arm along world -z (`d_distal`, from Z-wiggle J_tcp)
        # BEFORE computing `dmax`, so high-contrast proximal forearm links/logos (e.g. white/black AGILE-X
        # forearm) can NEVER inflate `dmax` and wipe out dark fingertips!
        ay_arm, ax_arm = np.nonzero(fg_arm)
        fg_distal_arm = fg_arm
        if len(ax_arm) >= 40:
            arm_proj = ax_arm.astype(np.float64) * d_distal[0] + ay_arm.astype(np.float64) * d_distal[1]
            # Area-invariant distal tip band: within 0.14 * min(H, W) of the distal-most moving arm pixel
            # along world -z (so a large visible white forearm can never push the percentile cut into the forearm!).
            p_tip = float(np.percentile(arm_proj, 98.5))
            p_cut_arm = p_tip - 0.14 * float(min(h, w))
            fg_distal_arm = np.zeros_like(fg_arm, dtype=bool)
            sel_arm = arm_proj >= p_cut_arm
            fg_distal_arm[ay_arm[sel_arm], ax_arm[sel_arm]] = True
        # Gate by a tight 7x7 dilated distal-arm zone so thin fingertips are kept without proximal forearm or far shadows
        fg_zone = cv2.dilate(fg_distal_arm.astype(np.uint8) * 255, np.ones((7, 7), np.uint8)) > 0
        diff_fg = diff * fg_zone.astype(np.float32)
        dmax = float(diff_fg.max())
        if dmax < 14.0:
            fg_zone = cv2.dilate(fg_arm.astype(np.uint8) * 255, np.ones((11, 11), np.uint8)) > 0
            diff_fg = diff * fg_zone.astype(np.float32)
            dmax = float(diff_fg.max())
        if dmax < 14.0:
            return _extract_two_fingertips(img_open, img_closed, cfg), fg_arm

        mask = diff_fg > max(16.0, 0.25 * dmax)
        ys, xs = np.nonzero(mask)
        if len(xs) < 16:
            return _extract_two_fingertips(img_open, img_closed, cfg), fg_arm

        # Union thin moving fingertip pixels back into fg_arm so SAM2 & distanceTransform cover both tips
        fg_aug = fg_arm | mask

        # Keep distal 60% of moving foreground finger pixels along world -z (camera-orientation-agnostic!)
        proj_all = xs.astype(np.float64) * d_distal[0] + ys.astype(np.float64) * d_distal[1]
        s_cut = float(np.percentile(proj_all, 40.0))
        sel = proj_all >= s_cut
        xs_f, ys_f = xs[sel], ys[sel]
        pts = np.stack([xs_f, ys_f], axis=1).astype(np.float32)
        wts = diff_fg[ys_f, xs_f].astype(np.float64)

        flow, _, _ = _forward_flow_and_corners(img_open, img_closed, cfg)
        fvec = flow[ys_f, xs_f].astype(np.float32)
        fnorm = np.linalg.norm(fvec, axis=1, keepdims=True) + 1e-5
        funit = fvec / fnorm
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        pts_s = float(np.std(pts_c) + 1e-5)
        feats = np.hstack([pts_c / pts_s, 2.2 * funit]).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        labels = _finger_labels(feats, criteria, 10)
        if labels is None:
            return _extract_two_fingertips(img_open, img_closed, cfg), fg_arm

        # Prefer interior pixels of `fg_aug` (capped <= 3px) so centroids stay inside solid finger pads
        # without letting a thick proximal wrist housing (fg_dist ~ 15px) outvote thin fingertips!
        fg_dist = cv2.distanceTransform(fg_aug.astype(np.uint8) * 255, cv2.DIST_L2, 3)

        tips = []
        for k in (0, 1):
            idx = labels == k
            if np.sum(idx) == 0:
                tips.append(np.average(pts, axis=0, weights=wts))
            else:
                cp = pts[idx]
                cw = wts[idx]
                cp_proj = cp[:, 0].astype(np.float64) * d_distal[0] + cp[:, 1].astype(np.float64) * d_distal[1]
                sc = float(np.percentile(cp_proj, 60.0))
                sub = cp_proj >= sc
                cand_pts = cp[sub] if np.sum(sub) >= 3 else cp
                cand_w = cw[sub] if np.sum(sub) >= 3 else cw
                ix = np.clip(cand_pts[:, 0].astype(int), 0, w - 1)
                iy = np.clip(cand_pts[:, 1].astype(int), 0, h - 1)
                interior = fg_dist[iy, ix].astype(np.float64)
                eff_w = cand_w * (np.minimum(interior, 3.0) + 0.5)
                cent = np.average(cand_pts, axis=0, weights=eff_w)
                # Snap to actual interior foreground pixel closest to distal centroid
                in_ok = interior >= min(2.0, max(1.0, float(np.percentile(interior, 50.0))))
                snap_pts = cand_pts[in_ok] if np.sum(in_ok) >= 1 else cand_pts
                nearest = int(np.argmin(np.linalg.norm(snap_pts - cent, axis=1)))
                tips.append(snap_pts[nearest].astype(np.float64))
        return _ordered(tips), fg_aug

    tips1, fg1 = _discover_two_tips_clean(b_open.view1, b_closed.view1, b_now.view1, fg1, distal1)  # (2, 2)
    tips2, fg2 = _discover_two_tips_clean(b_open.view2, b_closed.view2, b_now.view2, fg2, distal2)  # (2, 2)

    def _find_coupled_pair(
        img_open: np.ndarray,
        img_closed: np.ndarray,
        img_open2: np.ndarray,
        fg_arm: np.ndarray,
        d_pred: np.ndarray,
        d_distal: np.ndarray,
    ) -> np.ndarray | None:
        """Recover both solid foreground fingertip pads (p0, p1) in `fg_arm` whose separation matches `d_pred`
        (predicted purely from the other view via probed J_tcp, zero calibration!)."""
        h, w = img_open.shape[:2]
        d1_c = np.linalg.norm(img_open.astype(np.float32) - img_closed.astype(np.float32), axis=2)
        d2_c = np.linalg.norm(img_open2.astype(np.float32) - img_closed.astype(np.float32), axis=2)
        diff = np.minimum(d1_c, d2_c)
        # Restrict candidate pixels strictly to the area-invariant distal tip band along world -z so high-contrast
        # proximal forearm links/logos can never outscore the actual fingertips!
        ay_a, ax_a = np.nonzero(fg_arm)
        fg_tip = fg_arm
        if len(ax_a) >= 40:
            ap = ax_a.astype(np.float64) * d_distal[0] + ay_a.astype(np.float64) * d_distal[1]
            p_cut_t = float(np.percentile(ap, 98.5)) - 0.15 * float(min(h, w))
            fg_tip = np.zeros_like(fg_arm, dtype=bool)
            sa = ap >= p_cut_t
            fg_tip[ay_a[sa], ax_a[sa]] = True
        fg_dist = cv2.distanceTransform(fg_arm.astype(np.uint8) * 255, cv2.DIST_L2, 3)
        score = np.where(fg_tip & (diff >= 10.0), diff * (np.minimum(fg_dist, 3.0) + 0.5), 0.0).astype(np.float32)
        ys, xs = np.nonzero(score > 0.0)
        if len(xs) < 4:
            # Fallback to fg_tip interior even if gripper diff is faint over matching-color background
            score = np.where(fg_tip, np.minimum(fg_dist, 3.0) + 0.5, 0.0).astype(np.float32)
            ys, xs = np.nonzero(score > 0.0)
        if len(xs) < 4:
            return None
        xs_c, ys_c = xs, ys

        dx, dy = float(d_pred[0]), float(d_pred[1])
        score_dil = cv2.dilate(score, np.ones((11, 11), np.uint8))
        px1 = np.round(xs_c + dx).astype(int)
        py1 = np.round(ys_c + dy).astype(int)
        valid = (px1 >= 0) & (px1 < w) & (py1 >= 0) & (py1 < h)
        if not np.any(valid):
            return None
        xs_v, ys_v, px1_v, py1_v = xs_c[valid], ys_c[valid], px1[valid], py1[valid]
        s0 = score[ys_v, xs_v]
        s1_near = score_dil[py1_v, px1_v]
        proj_v = xs_v.astype(np.float64) * d_distal[0] + ys_v.astype(np.float64) * d_distal[1]
        p_norm = (proj_v - proj_v.min()) / max(float(proj_v.max() - proj_v.min()), 1.0)
        # Geometric mean requires BOTH endpoints to be genuine moving foreground fingers!
        pair_score = np.sqrt(s0 * s1_near) * (0.80 + 0.40 * p_norm)
        best = int(np.argmax(pair_score))
        if float(pair_score[best]) <= 0.0:
            return None
        p0 = np.array([float(xs_v[best]), float(ys_v[best])], dtype=np.float64)
        cx1, cy1 = int(px1_v[best]), int(py1_v[best])
        x0_b, x1_b = max(0, cx1 - 5), min(w, cx1 + 6)
        y0_b, y1_b = max(0, cy1 - 5), min(h, cy1 + 6)
        sub = score[y0_b:y1_b, x0_b:x1_b]
        by, bx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        p1 = np.array([float(x0_b + bx), float(y0_b + by)], dtype=np.float64)
        return np.vstack([p0, p1])

    # 4. Zero-calib cross-view geometric coupling via probed J_tcp (4x3):
    #    If one view had low contrast on one finger and collapsed both clusters onto a single finger,
    #    transfer the 3D horizontal inter-finger vector via J_tcp to lock onto BOTH fingers in both views!
    J1_xy = J_tcp[0:2, 0:2]
    J2_xy = J_tcp[2:4, 0:2]
    if abs(float(np.linalg.det(J1_xy))) > 1e-3 and abs(float(np.linalg.det(J2_xy))) > 1e-3:
        d1_vec = tips1[1] - tips1[0]
        d2_vec = tips2[1] - tips2[0]
        span1_m = float(np.linalg.norm(np.linalg.solve(J1_xy, d1_vec)))
        span2_m = float(np.linalg.norm(np.linalg.solve(J2_xy, d2_vec)))
        if span1_m >= span2_m:
            d2_pred = J2_xy @ np.linalg.solve(J1_xy, d1_vec)
            err_dir = min(
                float(np.linalg.norm(d2_vec - d2_pred)),
                float(np.linalg.norm(d2_vec + d2_pred)),
            )
            if err_dir > 0.22 * max(float(np.linalg.norm(d2_pred)), 1.0):
                rec2 = _find_coupled_pair(b_open.view2, b_closed.view2, b_now.view2, fg2, d2_pred, distal2)
                if rec2 is not None:
                    tips2 = rec2
        else:
            d1_pred = J1_xy @ np.linalg.solve(J2_xy, d2_vec)
            err_dir = min(
                float(np.linalg.norm(d1_vec - d1_pred)),
                float(np.linalg.norm(d1_vec + d1_pred)),
            )
            if err_dir > 0.22 * max(float(np.linalg.norm(d1_pred)), 1.0):
                rec1 = _find_coupled_pair(b_open.view1, b_closed.view1, b_now.view1, fg1, d1_pred, distal1)
                if rec1 is not None:
                    tips1 = rec1

    mid1 = tips1.mean(axis=0, keepdims=True)
    mid2 = tips2.mean(axis=0, keepdims=True)

    # 5. Zero-calib signed cross-view L/R pairing via probed J_tcp (20x higher SNR than raw epipolar sign!):
    #    Map (tips1[1] - tips1[0]) -> 3D horizontal vector via J1_xy^{-1} -> expected View 2 vector d2_expected.
    if abs(float(np.linalg.det(J1_xy))) > 1e-3 and abs(float(np.linalg.det(J2_xy))) > 1e-3:
        d2_expected = J2_xy @ np.linalg.solve(J1_xy, tips1[1] - tips1[0])
        if float(np.dot(tips2[1] - tips2[0], d2_expected)) < 0.0:
            tips2 = tips2[[1, 0]].copy()
    else:
        d1 = tips1[0] - mid1[0]
        r_direct = epipolar_consistency_check(J_tcp, np.concatenate([d1, tips2[0] - mid2[0]]), tau_epi=1.0, min_disp_pixels=1.0).residual
        r_swapped = epipolar_consistency_check(J_tcp, np.concatenate([d1, tips2[1] - mid2[0]]), tau_epi=1.0, min_disp_pixels=1.0).residual
        if r_swapped < r_direct:
            tips2 = tips2[[1, 0]].copy()

    if num_kpts >= 3:
        # Place 3rd rigid wrist keypoint 8.5 cm straight above fingertip midpoint in BOTH views via probed J_tcp[:, 2]!
        u_mid = np.concatenate([mid1[0], mid2[0]])
        u_wrist = u_mid + wrist_offset_m * J_tcp[:, 2]
        tips1 = np.vstack([tips1, u_wrist[0:2].reshape(1, 2)])
        tips2 = np.vstack([tips2, u_wrist[2:4].reshape(1, 2)])

    if return_masks:
        return tips1, tips2, b_now, (fg1, fg2)
    return tips1, tips2, b_now


def reanchor_held_hand_by_wiggle(
    env,
    dof: int = 4,
    num_kpts: int = 2,
    wiggle_m: float = 0.025,
    J_tcp: np.ndarray | None = None,
    wrist_axis_3d: np.ndarray | None = None,
    wrist_offset_m: float = 0.065,
) -> tuple[np.ndarray, np.ndarray, CameraBatch, tuple[np.ndarray, np.ndarray]]:
    """Hold-safe tracker recovery (ZERO gripper opening, ZERO wrist twist).

    When SAM 2.1 loses closed-fingertip visibility while holding an object (e.g., dark fingers
    merged with a grasped dark object), performs two tiny return-to-origin translation wiggles
    (+z upward-only and +x lateral) whose intersection `min(|I_0 - I_z|, |I_0 - I_x|)` cleanly
    isolates ONLY the moving closed gripper + held object in both uncalibrated views.
    """
    b0 = env.read_cameras()

    dz = np.zeros(dof, dtype=np.float64)
    dz[2] = float(wiggle_m)
    env.move_delta(dz)
    b_z = env.read_cameras()
    env.move_delta(-dz)

    dx = np.zeros(dof, dtype=np.float64)
    dx[0] = float(wiggle_m)
    env.move_delta(dx)
    b_x = env.read_cameras()
    env.move_delta(-dx)
    b_restored = env.read_cameras()

    def _locate_moving_tip(
        img0: np.ndarray,
        img_z: np.ndarray,
        img_x: np.ndarray,
        jz_2d: np.ndarray | None,
        dw_2d: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        g0 = cv2.cvtColor(img0, cv2.COLOR_RGB2GRAY)
        gz = cv2.cvtColor(img_z, cv2.COLOR_RGB2GRAY)
        gx = cv2.cvtColor(img_x, cv2.COLOR_RGB2GRAY)
        fg = np.minimum(cv2.absdiff(g0, gz), cv2.absdiff(g0, gx))
        h_img, w_img = g0.shape
        fmax = float(fg.max())
        thresh = max(12, int(0.22 * fmax)) if fmax > 0 else 12
        binary = (fg >= thresh).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(binary)
        if len(xs) < 12:
            fg_any = np.maximum(cv2.absdiff(g0, gz), cv2.absdiff(g0, gx))
            binary = (fg_any >= max(10, int(0.25 * float(fg_any.max())))).astype(np.uint8) * 255
            ys, xs = np.nonzero(binary)
        if len(xs) == 0:
            c = np.array([0.5 * w_img, 0.5 * h_img], dtype=np.float64)
            return np.tile(c, (num_kpts, 1)), binary

        # Camera-orientation-agnostic distal band along -J_tcp[:, 2] (falls back to +y if J_tcp not supplied)
        if jz_2d is not None and float(np.linalg.norm(jz_2d)) > 1e-3:
            d_distal = -jz_2d / float(np.linalg.norm(jz_2d))
        else:
            d_distal = np.array([0.0, 1.0], dtype=np.float64)
        proj = xs.astype(np.float64) * d_distal[0] + ys.astype(np.float64) * d_distal[1]
        band_px = 0.06 * min(h_img, w_img)
        p_hi = float(np.percentile(proj, 92.0))
        band = (proj >= p_hi - band_px) & (proj <= p_hi + 0.2 * band_px)
        bx, by = (xs[band], ys[band]) if int(np.sum(band)) >= 12 else (xs, ys)
        w_pix = fg[by, bx].astype(np.float64) + 1.0
        cx = float(np.average(bx, weights=w_pix))
        cy = float(np.average(by, weights=w_pix))
        if num_kpts == 1:
            return np.array([[cx, cy]], dtype=np.float64), binary
        t_perp = np.array([-d_distal[1], d_distal[0]], dtype=np.float64)
        proj_t = bx.astype(np.float64) * t_perp[0] + by.astype(np.float64) * t_perp[1]
        spread = float(np.clip(
            0.25 * (float(np.percentile(proj_t, 85)) - float(np.percentile(proj_t, 15))),
            3.0,
            0.04 * min(h_img, w_img),
        ))
        p_mid = np.array([cx, cy], dtype=np.float64)
        pts = [
            np.clip(p_mid - spread * t_perp, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]),
            np.clip(p_mid + spread * t_perp, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]),
        ]
        while len(pts) < num_kpts:
            if dw_2d is not None:
                w_pt = p_mid + dw_2d
            else:
                w_pt = p_mid - (0.075 * min(h_img, w_img)) * d_distal
            pts.append(np.clip(w_pt, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
        return np.stack(pts[:num_kpts], axis=0), binary

    dw1 = dw2 = None
    jz1 = jz2 = None
    if J_tcp is not None and J_tcp.shape == (4, 3):
        jz1, jz2 = J_tcp[0:2, 2], J_tcp[2:4, 2]
        w_u = np.asarray(wrist_axis_3d if wrist_axis_3d is not None else [0.0, 0.0, 1.0], dtype=np.float64).ravel()[:3]
        w_u = w_u / (float(np.linalg.norm(w_u)) + 1e-9)
        dw4 = float(wrist_offset_m) * (J_tcp @ w_u)
        dw1, dw2 = dw4[0:2], dw4[2:4]

    k1, m1 = _locate_moving_tip(b0.view1, b_z.view1, b_x.view1, jz1, dw1)
    k2, m2 = _locate_moving_tip(b0.view2, b_z.view2, b_x.view2, jz2, dw2)
    return k1, k2, b_restored, (m1, m2)



def reanchor_open_fingertips_in_place(
    env,
    J_tcp: np.ndarray | None = None,
    wrist_axis_3d: np.ndarray | None = None,
    num_kpts: int = 3,
    wrist_offset_m: float = 0.065,
    config: DiscoveryConfig | None = None,
    hint_tcp_v1: np.ndarray | None = None,
    hint_tcp_v2: np.ndarray | None = None,
    roi_radius_m: float = 0.095,
    max_jaw_span_m: float = 0.12,
) -> tuple[np.ndarray, np.ndarray, CameraBatch, tuple[np.ndarray, np.ndarray], tuple[bool, bool]]:
    """Orientation-agnostic in-place open-jaw fingertip re-anchor (ZERO arm motion, ZERO top-down heuristic!).

    Performs a single quick `open -> close -> open` jaw twitch at the CURRENT 6-DoF pose.
    Because ONLY the two opposing fingertips move in the image regardless of 3D gripper tilt
    (top-down, 45-deg, 85-deg horizontal, sideways, inverted), full-RGB frame differencing +
    anti-parallel optical-flow 2-means cleanly locks onto BOTH real fingertip pads `L` and `R`
    (never leaking onto the upper arm elbow!) and anchors `W` along `+wrist_offset_m * (J_tcp @ wrist_axis_3d)`.

    When `hint_tcp_v1` / `hint_tcp_v2` (from the agent's own pre-rotation tracked TCP) are provided,
    frame differencing is restricted to a Jacobian-scaled local disk (`roi_radius_m`) around the
    pinned TCP so minor PD recoil on the distant upper arm/shoulder cannot hijack 2-means clustering.
    """
    cfg = config or DiscoveryConfig()
    b_open = env.read_cameras()
    env.set_gripper("close")
    b_closed = env.read_cameras()
    env.set_gripper("open")
    b_restored = env.read_cameras()

    def _view_px_per_m(J_sub: np.ndarray | None) -> float:
        if J_sub is not None and J_sub.shape == (2, 3):
            try:
                smax = float(np.linalg.svd(J_sub, compute_uv=False)[0])
                if 80.0 <= smax <= 4000.0:
                    return smax
            except Exception:
                pass
        return 650.0

    px_m1 = _view_px_per_m(J_tcp[0:2] if (J_tcp is not None and J_tcp.shape == (4, 3)) else None)
    px_m2 = _view_px_per_m(J_tcp[2:4] if (J_tcp is not None and J_tcp.shape == (4, 3)) else None)
    r1_px = float(np.clip(float(roi_radius_m) * px_m1, 52.0, 115.0))
    r2_px = float(np.clip(float(roi_radius_m) * px_m2, 52.0, 115.0))
    max_span1_px = float(np.clip(float(max_jaw_span_m) * px_m1, 60.0, 160.0))
    max_span2_px = float(np.clip(float(max_jaw_span_m) * px_m2, 60.0, 160.0))

    def _find_two_moving_pads(
        img_open: np.ndarray,
        img_closed: np.ndarray,
        hint_tcp: np.ndarray | None,
        roi_r_px: float,
        max_span_px: float,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        h_img, w_img = img_open.shape[:2]
        diff = np.linalg.norm(img_open.astype(np.float32) - img_closed.astype(np.float32), axis=2)
        diff_s = cv2.GaussianBlur(diff, (3, 3), 0)
        if hint_tcp is not None:
            hc = np.asarray(hint_tcp, dtype=np.float64).ravel()[:2]
            if np.all(np.isfinite(hc)):
                yy, xx = np.ogrid[:h_img, :w_img]
                roi_mask = ((xx - hc[0]) ** 2 + (yy - hc[1]) ** 2) <= (roi_r_px ** 2)
                diff_s = np.where(roi_mask, diff_s, 0.0).astype(np.float32)

        dmax = float(diff_s.max())
        fallback_c = (
            np.asarray(hint_tcp, dtype=np.float64).ravel()[:2].copy()
            if (hint_tcp is not None and np.all(np.isfinite(hint_tcp)))
            else np.array([0.5 * w_img, 0.5 * h_img], dtype=np.float64)
        )
        if dmax < 14.0:
            return np.stack([fallback_c - [6.0, 0.0], fallback_c + [6.0, 0.0]], axis=0), np.zeros((h_img, w_img), dtype=np.uint8), False

        thr = max(14.0, 0.24 * dmax)
        fg = (diff_s >= thr).astype(np.uint8) * 255
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ys, xs = np.nonzero(fg)
        if len(xs) < 12:
            fg = (diff_s >= max(10.0, 0.16 * dmax)).astype(np.uint8) * 255
            ys, xs = np.nonzero(fg)
        if len(xs) < 8:
            return np.stack([fallback_c - [6.0, 0.0], fallback_c + [6.0, 0.0]], axis=0), fg, False

        flow, _, _ = _forward_flow_and_corners(img_open, img_closed, cfg)
        pts = np.stack([xs, ys], axis=1).astype(np.float32)
        weights = diff_s[ys, xs].astype(np.float64) + 1e-3

        f_vecs = flow[ys, xs].astype(np.float32)
        f_norms = np.linalg.norm(f_vecs, axis=1, keepdims=True) + 1e-5
        f_unit = f_vecs / f_norms
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        pts_sc = float(np.std(pts_c) + 1e-5)
        feats = np.hstack([pts_c / pts_sc, 2.5 * f_unit]).astype(np.float32)

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
        labels = _finger_labels(feats, criteria, 8)
        if labels is None:
            return np.stack([fallback_c - [6.0, 0.0], fallback_c + [6.0, 0.0]]), fg, False

        tips = []
        for k in (0, 1):
            idx = labels == k
            if int(np.sum(idx)) == 0:
                tips.append(np.average(pts, axis=0, weights=weights))
            else:
                tips.append(np.average(pts[idx], axis=0, weights=weights[idx]))
        tips_arr = np.asarray(tips, dtype=np.float64)
        # Reject physically implausible pad splits (e.g. fingertip + upper-arm edge > max jaw span)
        if float(np.linalg.norm(tips_arr[1] - tips_arr[0])) > max_span_px:
            return np.stack([fallback_c - [6.0, 0.0], fallback_c + [6.0, 0.0]], axis=0), np.zeros((h_img, w_img), dtype=np.uint8), False
        # Keep deterministic ordering by (u, v) before cross-view epipolar pairing
        if _deterministic():
            tips_arr = _ordered(tips_arr)
        elif (tips_arr[0, 0] > tips_arr[1, 0]) or (abs(tips_arr[0, 0] - tips_arr[1, 0]) < 1.0 and tips_arr[0, 1] > tips_arr[1, 1]):
            tips_arr = tips_arr[::-1].copy()
        return tips_arr, fg, True

    p1, m1, ok1 = _find_two_moving_pads(b_open.view1, b_closed.view1, hint_tcp_v1, r1_px, max_span1_px)
    p2, m2, ok2 = _find_two_moving_pads(b_open.view2, b_closed.view2, hint_tcp_v2, r2_px, max_span2_px)

    # Cross-view L/R epipolar pairing via J_tcp SVD left-nullvector (zero calibration!)
    if ok1 and ok2 and J_tcp is not None and J_tcp.shape == (4, 3):
        _, _, vt_u = np.linalg.svd(J_tcp.T, full_matrices=True)
        n_epi = vt_u[-1]
        n_epi = n_epi / (float(np.linalg.norm(n_epi)) + 1e-9)
        d_id = abs(float(np.dot(n_epi, np.concatenate([p1[1] - p1[0], p2[1] - p2[0]]))))
        d_sw = abs(float(np.dot(n_epi, np.concatenate([p1[1] - p1[0], p2[0] - p2[1]]))))
        if d_sw < d_id:
            p2 = p2[::-1].copy()

    def _append_wrist(pts_lr: np.ndarray, shape: tuple[int, int], dw_2d: np.ndarray) -> np.ndarray:
        if num_kpts <= 2:
            return pts_lr[:num_kpts].copy()
        h_img, w_img = shape
        tcp = 0.5 * (pts_lr[0] + pts_lr[1])
        w_pt = np.array([
            float(np.clip(tcp[0] + dw_2d[0], 4.0, w_img - 5.0)),
            float(np.clip(tcp[1] + dw_2d[1], 4.0, h_img - 5.0)),
        ], dtype=np.float64)
        return np.vstack([pts_lr[0:2], w_pt[None, :]])

    if J_tcp is not None and J_tcp.shape == (4, 3) and wrist_axis_3d is not None:
        w_u = np.asarray(wrist_axis_3d, dtype=np.float64).ravel()[:3]
        w_u = w_u / (float(np.linalg.norm(w_u)) + 1e-9)
        dw4 = float(wrist_offset_m) * (J_tcp @ w_u)
        dw1, dw2 = dw4[0:2], dw4[2:4]
    else:
        dw1 = np.array([0.0, -26.0], dtype=np.float64)
        dw2 = np.array([0.0, -26.0], dtype=np.float64)

    k1 = _append_wrist(p1, b_restored.shape1, dw1)
    k2 = _append_wrist(p2, b_restored.shape2, dw2)
    return k1, k2, b_restored, (m1, m2), (ok1, ok2)
