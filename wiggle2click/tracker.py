"""Multi-view 2D point trackers: Pyramidal Lucas-Kanade (CPU), CoTracker3 (GPU), and Oracle (sim)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import os
from typing import Optional
import cv2
import numpy as np

from wiggle2click.geometry import epipolar_consistency_check, extract_tcp_jacobian_4x3
from wiggle2click.types import CameraBatch, TrackingState


class BaseMultiViewTracker(ABC):
    """Protocol for tracking k keypoints across two uncalibrated RGB cameras."""

    @abstractmethod
    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
    ) -> TrackingState:
        """Initialize tracker with initial keypoints (K, 2) in view1 and (K, 2) in view2."""

    @abstractmethod
    def update(self, batch: CameraBatch) -> TrackingState:
        """Track keypoints on the latest multi-view frame and return (pixels, visibility)."""

    def sync_kinematics(
        self,
        J: Optional[np.ndarray],
        gripper_width_m: Optional[float] = None,
    ) -> None:
        """Optional hook: sync live Jacobian & jaw width for action-guided tracking."""
        return

    def set_action_hint(
        self,
        J: Optional[np.ndarray] = None,
        delta_x: Optional[np.ndarray] = None,
        gripper_width_m: Optional[float] = None,
    ) -> None:
        """Optional hook: provide the robot's last executed action before the next `update(batch)`."""
        return


class LucasKanadeTracker(BaseMultiViewTracker):
    """Lightweight CPU multi-view tracker combining Pyramidal Lucas-Kanade with a local
    appearance template anchor (`cv2.matchTemplate`) and forward-backward occlusion check.

    Why template anchoring matters: pure LK with large windows drifts onto static background edges
    when a small fingertip/tool tip crosses a table boundary. Refining each LK estimate inside a
    local window against the initial tip patch eliminates cumulative drift completely (>80 Hz on CPU).
    """

    def __init__(
        self,
        win_size: tuple[int, int] = (15, 15),
        max_level: int = 3,
        fb_decay: float = 3.5,
        template_radius: int = 4,
        search_radius: int = 18,
        template_weight: float = 0.70,
    ):
        self.lk_params = dict(
            winSize=win_size,
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.fb_decay = fb_decay
        self.template_radius = template_radius
        self.search_radius = search_radius
        self.template_weight = template_weight
        self._prev_gray1: Optional[np.ndarray] = None
        self._prev_gray2: Optional[np.ndarray] = None
        self._pts1: Optional[np.ndarray] = None  # (K, 2)
        self._pts2: Optional[np.ndarray] = None  # (K, 2)
        self._vis1: Optional[np.ndarray] = None  # (K,)
        self._vis2: Optional[np.ndarray] = None  # (K,)
        self._tmpls1: list[Optional[np.ndarray]] = []
        self._tmpls2: list[Optional[np.ndarray]] = []

    def _extract_templates(self, img_rgb: np.ndarray, pts: np.ndarray) -> list[Optional[np.ndarray]]:
        r = self.template_radius
        h, w = img_rgb.shape[:2]
        out: list[Optional[np.ndarray]] = []
        for p in pts:
            cx, cy = int(round(p[0])), int(round(p[1]))
            if r <= cx < w - r and r <= cy < h - r:
                out.append(img_rgb[cy - r:cy + r + 1, cx - r:cx + r + 1].copy())
            else:
                out.append(None)
        return out

    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
    ) -> TrackingState:
        self._prev_gray1 = cv2.cvtColor(batch.view1, cv2.COLOR_RGB2GRAY)
        self._prev_gray2 = cv2.cvtColor(batch.view2, cv2.COLOR_RGB2GRAY)
        self._pts1 = np.asarray(kpts_view1, dtype=np.float64).reshape(-1, 2).copy()
        self._pts2 = np.asarray(kpts_view2, dtype=np.float64).reshape(-1, 2).copy()
        self._tmpls1 = self._extract_templates(batch.view1, self._pts1)
        self._tmpls2 = self._extract_templates(batch.view2, self._pts2)
        k = self._pts1.shape[0]
        self._vis1 = np.ones(k, dtype=np.float64)
        self._vis2 = np.ones(k, dtype=np.float64)
        return self._pack_state()

    def _refine_with_template(
        self,
        curr_rgb: np.ndarray,
        tmpl: Optional[np.ndarray],
        pred_pt: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        """Refine predicted pixel location using normalized cross-correlation against tip template."""
        if tmpl is None:
            return pred_pt, 1.0
        r = self.template_radius
        sr = self.search_radius
        h, w = curr_rgb.shape[:2]
        cx, cy = int(round(pred_pt[0])), int(round(pred_pt[1]))
        x0 = max(0, cx - sr - r)
        y0 = max(0, cy - sr - r)
        x1 = min(w, cx + sr + r + 1)
        y1 = min(h, cy + sr + r + 1)
        patch = curr_rgb[y0:y1, x0:x1]
        if patch.shape[0] < tmpl.shape[0] or patch.shape[1] < tmpl.shape[1]:
            return pred_pt, 0.5
        # Use circular foreground mask strictly on the tip interior so changing backgrounds
        # (e.g. moving from beige table onto a red block) NEVER corrupt template matching!
        sz = 2 * r + 1
        yy, xx = np.ogrid[:sz, :sz]
        disk = ((xx - r) ** 2 + (yy - r) ** 2 <= (r + 0.25) ** 2).astype(np.uint8) * 255
        mask = np.repeat(disk[:, :, None], 3, axis=2)
        res = cv2.matchTemplate(patch, tmpl, cv2.TM_SQDIFF_NORMED, mask=mask)
        min_val, _, min_loc, _ = cv2.minMaxLoc(res)
        conf = float(np.clip(1.0 - min_val, 0.0, 1.0))
        if conf < 0.75:
            return pred_pt, conf

        # Sub-pixel parabolic refinement around minimum
        mx, my = min_loc
        dx_sub, dy_sub = 0.0, 0.0
        if 0 < mx < res.shape[1] - 1:
            denom = res[my, mx - 1] - 2.0 * res[my, mx] + res[my, mx + 1]
            if abs(denom) > 1e-6:
                dx_sub = float(np.clip(0.5 * (res[my, mx - 1] - res[my, mx + 1]) / denom, -0.5, 0.5))
        if 0 < my < res.shape[0] - 1:
            denom = res[my - 1, mx] - 2.0 * res[my, mx] + res[my + 1, mx]
            if abs(denom) > 1e-6:
                dy_sub = float(np.clip(0.5 * (res[my - 1, mx] - res[my + 1, mx]) / denom, -0.5, 0.5))

        matched = np.array([x0 + mx + r + dx_sub, y0 + my + r + dy_sub], dtype=np.float64)
        return matched, conf

    def _track_single_view(
        self,
        prev_gray: np.ndarray,
        curr_gray: np.ndarray,
        curr_rgb: np.ndarray,
        pts: np.ndarray,
        tmpls: list[Optional[np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        h, w = curr_gray.shape
        p0 = pts.astype(np.float32).reshape(-1, 1, 2)
        p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **self.lk_params)
        p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **self.lk_params)

        new_pts = pts.copy()
        vis = np.zeros(len(pts), dtype=np.float64)
        for i in range(len(pts)):
            ok = bool(st_fwd[i, 0] == 1 and st_bwd[i, 0] == 1)
            lk_pt = np.array([float(p1[i, 0, 0]), float(p1[i, 0, 1])], dtype=np.float64)
            in_bounds = (2.0 <= lk_pt[0] <= w - 3.0) and (2.0 <= lk_pt[1] <= h - 3.0)
            base_pt = lk_pt if (ok and in_bounds) else pts[i]

            matched_pt, tmpl_conf = self._refine_with_template(curr_rgb, tmpls[i], base_pt)
            if tmpl_conf >= 0.78:
                if ok and in_bounds:
                    fb_err = float(np.linalg.norm(p0[i, 0] - p0_back[i, 0]))
                    lk_conf = float(np.exp(-fb_err / self.fb_decay))
                    # Template anchor overrides background-latching drift when LK diverges
                    if float(np.linalg.norm(matched_pt - lk_pt)) > 1.8 or lk_conf < 0.7:
                        new_pts[i] = matched_pt
                    else:
                        new_pts[i] = self.template_weight * matched_pt + (1.0 - self.template_weight) * lk_pt
                else:
                    new_pts[i] = matched_pt
                vis[i] = min(1.0, tmpl_conf / 0.92)
            elif ok and in_bounds:
                fb_err = float(np.linalg.norm(p0[i, 0] - p0_back[i, 0]))
                conf = float(np.exp(-fb_err / self.fb_decay))
                if conf > 0.25:
                    new_pts[i] = lk_pt
                    vis[i] = conf
        return new_pts, vis

    def update(self, batch: CameraBatch) -> TrackingState:
        assert self._prev_gray1 is not None and self._pts1 is not None
        assert self._prev_gray2 is not None and self._pts2 is not None

        g1 = cv2.cvtColor(batch.view1, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(batch.view2, cv2.COLOR_RGB2GRAY)

        self._pts1, self._vis1 = self._track_single_view(self._prev_gray1, g1, batch.view1, self._pts1, self._tmpls1)
        self._pts2, self._vis2 = self._track_single_view(self._prev_gray2, g2, batch.view2, self._pts2, self._tmpls2)
        self._prev_gray1 = g1
        self._prev_gray2 = g2
        return self._pack_state()

    def _pack_state(self) -> TrackingState:
        assert self._pts1 is not None and self._pts2 is not None
        assert self._vis1 is not None and self._vis2 is not None
        pixels = np.concatenate([self._pts1.reshape(-1), self._pts2.reshape(-1)])
        vis = np.concatenate([
            np.repeat(self._vis1, 2),
            np.repeat(self._vis2, 2),
        ])
        return TrackingState(pixels=pixels.astype(np.float64), visibility=vis.astype(np.float64))


class RigidHandFlowTracker(BaseMultiViewTracker):
    """Zero-drift photorealistic TCP tracker using median forward-backward optical flow
    across ~25 Shi-Tomasi corners rigidly anchored to the moving robot hand/gripper body.

    Crucial for real Franka / LIBERO RGB cameras: the TCP center between two parallel fingers
    often sits over empty background air/wall, so tracking a single pixel at TCP latches onto
    the background. Tracking a cluster of corners on the solid white/gray Franka hand body
    above the TCP and propagating `u_tcp += median(valid_hand_flows)` eliminates background
    latching completely while requiring zero GPU, zero URDF, and zero camera calibration!
    """

    def __init__(
        self,
        hand_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
        roi_half_width: int = 42,
        roi_up: int = 58,
        roi_down: int = 12,
        max_corners: int = 28,
        win_size: tuple[int, int] = (17, 17),
        max_level: int = 3,
    ):
        self.hand_masks = hand_masks
        self.roi_half_width = roi_half_width
        self.roi_up = roi_up
        self.roi_down = roi_down
        self.max_corners = max_corners
        self.lk_params = dict(
            winSize=win_size,
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self._prev_gray1: Optional[np.ndarray] = None
        self._prev_gray2: Optional[np.ndarray] = None
        self._tcp1: Optional[np.ndarray] = None  # (2,)
        self._tcp2: Optional[np.ndarray] = None  # (2,)
        self._pts1: Optional[np.ndarray] = None  # (N, 2) corners on hand
        self._pts2: Optional[np.ndarray] = None
        self._vis1: float = 1.0
        self._vis2: float = 1.0

    def _detect_hand_corners(
        self,
        gray: np.ndarray,
        tcp: np.ndarray,
        fg_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        h, w = gray.shape
        cx, cy = int(round(tcp[0])), int(round(tcp[1]))
        roi = np.zeros((h, w), dtype=np.uint8)
        x0 = max(2, cx - self.roi_half_width)
        x1 = min(w - 2, cx + self.roi_half_width)
        y0 = max(2, cy - self.roi_up)
        y1 = min(h - 2, cy + self.roi_down)
        roi[y0:y1, x0:x1] = 255
        if fg_mask is not None:
            inter = cv2.bitwise_and(roi, fg_mask)
            if int(np.count_nonzero(inter)) >= 80:
                roi = inter

        corners = cv2.goodFeaturesToTrack(
            gray, maxCorners=self.max_corners, qualityLevel=0.04, minDistance=4, mask=roi
        )
        if corners is None or len(corners) < 3:
            # Fallback: regular grid inside ROI
            xs = np.linspace(x0 + 4, max(x0 + 5, x1 - 4), 4)
            ys = np.linspace(y0 + 4, max(y0 + 5, y1 - 4), 4)
            gx, gy = np.meshgrid(xs, ys)
            return np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
        return corners.reshape(-1, 2).astype(np.float64)

    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
    ) -> TrackingState:
        self._prev_gray1 = cv2.cvtColor(batch.view1, cv2.COLOR_RGB2GRAY)
        self._prev_gray2 = cv2.cvtColor(batch.view2, cv2.COLOR_RGB2GRAY)
        self._tcp1 = np.asarray(kpts_view1, dtype=np.float64).reshape(-1, 2).mean(axis=0)
        self._tcp2 = np.asarray(kpts_view2, dtype=np.float64).reshape(-1, 2).mean(axis=0)
        m1 = self.hand_masks[0] if self.hand_masks is not None else None
        m2 = self.hand_masks[1] if self.hand_masks is not None else None
        self._pts1 = self._detect_hand_corners(self._prev_gray1, self._tcp1, fg_mask=m1)
        self._pts2 = self._detect_hand_corners(self._prev_gray2, self._tcp2, fg_mask=m2)
        self._vis1, self._vis2 = 1.0, 1.0
        return self._pack()

    def _step_view(
        self,
        prev_g: np.ndarray,
        curr_g: np.ndarray,
        tcp: np.ndarray,
        pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        h, w = curr_g.shape
        diff = cv2.absdiff(prev_g, curr_g)
        if float(diff.max()) < 3.0:
            # Frame did not change (robot stationary) -> zero drift!
            return tcp, pts, 1.0

        p0 = pts.astype(np.float32).reshape(-1, 1, 2)
        p1, st_f, _ = cv2.calcOpticalFlowPyrLK(prev_g, curr_g, p0, None, **self.lk_params)
        p0_b, st_b, _ = cv2.calcOpticalFlowPyrLK(curr_g, prev_g, p1, None, **self.lk_params)

        valid_flows = []
        valid_next = []
        for i in range(len(pts)):
            if st_f[i, 0] != 1 or st_b[i, 0] != 1:
                continue
            x1, y1 = float(p1[i, 0, 0]), float(p1[i, 0, 1])
            if not (2.0 <= x1 <= w - 3.0 and 2.0 <= y1 <= h - 3.0):
                continue
            fb = float(np.linalg.norm(p0[i, 0] - p0_b[i, 0]))
            if fb > 1.8:
                continue
            flow = np.array([x1 - float(p0[i, 0, 0]), y1 - float(p0[i, 0, 1])], dtype=np.float64)
            valid_flows.append(flow)
            valid_next.append([x1, y1])

        if len(valid_flows) >= 3:
            flows_arr = np.asarray(valid_flows, dtype=np.float64)
            # Filter out static background latches if most hand corners actually moved
            mags = np.linalg.norm(flows_arr, axis=1)
            if float(np.percentile(mags, 75)) > 0.6:
                moving = mags > 0.25 * float(np.percentile(mags, 75))
                if int(np.sum(moving)) >= 3:
                    flows_arr = flows_arr[moving]
            med_flow = np.median(flows_arr, axis=0)
            tcp_new = np.clip(tcp + med_flow, [2.0, 2.0], [w - 3.0, h - 3.0])
            pts_new = np.asarray(valid_next, dtype=np.float64)
            vis = min(1.0, len(valid_flows) / 10.0)
        else:
            tcp_new = tcp.copy()
            pts_new = pts.copy()
            vis = 0.2

        # Periodically replenish hand corners strictly inside active motion mask near tcp_new
        if len(pts_new) < 10:
            motion_bin = (diff >= max(10, int(0.22 * float(diff.max())))).astype(np.uint8) * 255
            motion_bin = cv2.dilate(motion_bin, np.ones((5, 5), np.uint8))
            pts_new = self._detect_hand_corners(curr_g, tcp_new, fg_mask=motion_bin)
        return tcp_new, pts_new, vis

    def update(self, batch: CameraBatch) -> TrackingState:
        assert self._prev_gray1 is not None and self._tcp1 is not None and self._pts1 is not None
        assert self._prev_gray2 is not None and self._tcp2 is not None and self._pts2 is not None
        g1 = cv2.cvtColor(batch.view1, cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(batch.view2, cv2.COLOR_RGB2GRAY)
        self._tcp1, self._pts1, self._vis1 = self._step_view(self._prev_gray1, g1, self._tcp1, self._pts1)
        self._tcp2, self._pts2, self._vis2 = self._step_view(self._prev_gray2, g2, self._tcp2, self._pts2)
        self._prev_gray1 = g1
        self._prev_gray2 = g2
        return self._pack()

    def _pack(self) -> TrackingState:
        assert self._tcp1 is not None and self._tcp2 is not None
        pixels = np.concatenate([self._tcp1, self._tcp2]).astype(np.float64)
        vis = np.array([self._vis1, self._vis1, self._vis2, self._vis2], dtype=np.float64)
        return TrackingState(pixels=pixels, visibility=vis)


class CoTracker3OnlineTracker(BaseMultiViewTracker):
    """GPU real-time 2D point tracker powered by Meta CoTracker3 Online (60+ FPS on H100).

    Manages CoTracker3Online's 16-frame sliding window (step=8) cleanly:
      - Samples a tight foreground pixel cluster (`cluster_size=5`) around each anchor keypoint
        so single-pixel occlusion or dark-finger background bleed never breaks tracking (same GPU latency!);
      - Buffers every substep RGB frame from both uncalibrated cameras and commits exact 16-frame
        online windows every `step=8` frames (`is_online=True`);
      - For mid-chunk live queries (1..7 trailing frames), snapshots & restores CoTracker3's
        6 lightweight online state tensors so frame-accurate servo queries never desync the window;
      - Runs pure-RGB static-background latch rejection: if the arm moves (>= 3 px) while a cluster
        member stays frozen (< 0.75 px) inside a zero-frame-diff 9x9 patch, that member is marked
        latched and excluded from cluster median aggregation (and if all members latch/occlude,
        visibility drops to 0.02 so Weighted LM-IBVS & Broyden updates cleanly ignore it!).
    """

    def __init__(
        self,
        device: str = "cuda",
        checkpoint: Optional[str] = None,
        add_support_grid: bool = False,
        cluster_size: int = 3,
    ):
        self.device = device
        self.checkpoint = checkpoint
        self.add_support_grid = add_support_grid
        self.cluster_size = max(1, int(cluster_size))
        self._model1 = None
        self._model2 = None
        self._frames1: list[np.ndarray] = []
        self._frames2: list[np.ndarray] = []
        self._committed1: int = 0
        self._committed2: int = 0
        self._evaluated1: int = 0
        self._evaluated2: int = 0
        self._n_kpts: int = 1
        self._raw_pts1: Optional[np.ndarray] = None  # (K, C, 2)
        self._raw_pts2: Optional[np.ndarray] = None  # (K, C, 2)
        self._raw_vis1: Optional[np.ndarray] = None  # (K, C)
        self._raw_vis2: Optional[np.ndarray] = None  # (K, C)
        self._prev_eval_pts1: Optional[np.ndarray] = None  # (K, C, 2)
        self._prev_eval_pts2: Optional[np.ndarray] = None  # (K, C, 2)
        self._prev_eval_img1: Optional[np.ndarray] = None
        self._prev_eval_img2: Optional[np.ndarray] = None
        self._strikes1: Optional[np.ndarray] = None  # (K, C) int
        self._strikes2: Optional[np.ndarray] = None  # (K, C) int
        self._init_pts1: Optional[np.ndarray] = None  # (K, 2) anchor positions at t=0
        self._init_pts2: Optional[np.ndarray] = None  # (K, 2)
        self._max_pair1: Optional[np.ndarray] = None  # (K, K) rigid-hand max 2D span
        self._max_pair2: Optional[np.ndarray] = None  # (K, K)
        self._last_pts1: Optional[np.ndarray] = None  # (K, 2) aggregated
        self._last_pts2: Optional[np.ndarray] = None  # (K, 2) aggregated
        self._last_vis1: Optional[np.ndarray] = None  # (K,) aggregated
        self._last_vis2: Optional[np.ndarray] = None  # (K,) aggregated

    def _build_predictor(self):
        import torch  # type: ignore

        dev = self.device if torch.cuda.is_available() else "cpu"
        self.device = dev
        if self.checkpoint is not None:
            from cotracker.predictor import CoTrackerOnlinePredictor  # type: ignore
            return CoTrackerOnlinePredictor(checkpoint=self.checkpoint).to(dev).eval()
        return torch.hub.load("facebookresearch/co-tracker", "cotracker3_online").to(dev).eval()

    def _ensure_models(self) -> None:
        if self._model1 is not None:
            return
        self._model1 = self._build_predictor()
        self._model2 = self._build_predictor()

    @staticmethod
    def _sample_cluster(
        img_rgb: np.ndarray,
        kpts: np.ndarray,
        fg_mask: Optional[np.ndarray],
        cluster_size: int,
    ) -> np.ndarray:
        """Build tight foreground query cluster (K, C, 2) around each anchor keypoint."""
        k = kpts.shape[0]
        if cluster_size <= 1:
            return kpts.reshape(k, 1, 2).copy()

        h, w = img_rgb.shape[:2]
        gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        if fg_mask is not None:
            fg_bool = fg_mask.astype(bool)
            fg_dist = cv2.distanceTransform(fg_bool.astype(np.uint8) * 255, cv2.DIST_L2, 3)
        else:
            fg_bool = np.ones((h, w), dtype=bool)
            fg_dist = np.ones((h, w), dtype=np.float32)

        clusters = np.zeros((k, cluster_size, 2), dtype=np.float64)
        for i in range(k):
            cx, cy = float(kpts[i, 0]), float(kpts[i, 1])
            chosen = [np.array([cx, cy], dtype=np.float64)]
            # Keep fingertip clusters strictly tight (r <= 3 px) on the finger pad, while allowing
            # wrist W (i == 2) r <= 6 px so it locks onto the crisp black/white wrist seam instead of blank plastic!
            rad = 3 if i < 2 else 6
            x0, x1 = max(2, int(round(cx)) - rad), min(w - 2, int(round(cx)) + rad + 1)
            y0 = max(2, int(round(cy)) - rad)
            y1 = min(h - 2, int(round(cy)) + (2 if i < 2 else rad) + 1)
            ys_g, xs_g = np.mgrid[y0:y1, x0:x1]
            xs_f, ys_f = xs_g.ravel(), ys_g.ravel()
            dists = np.hypot(xs_f - cx, ys_f - cy)
            in_fg = fg_bool[ys_f, xs_f] & (dists >= 1.2) & (dists <= rad + 0.5)
            if int(np.sum(in_fg)) >= cluster_size - 1:
                c_xs, c_ys = xs_f[in_fg], ys_f[in_fg]
                # Prefer solid interior foreground + local edge contrast without drifting far from anchor
                sc = (fg_dist[c_ys, c_xs] + 0.5) * (0.4 + grad[c_ys, c_xs] / (float(grad[c_ys, c_xs].max()) + 1e-5))
                cand = np.stack([c_xs, c_ys], axis=1).astype(np.float64)
                for _ in range(cluster_size - 1):
                    min_d = np.min([np.linalg.norm(cand - p, axis=1) for p in chosen], axis=0)
                    pick = int(np.argmax(sc * np.minimum(min_d, 2.5)))
                    chosen.append(cand[pick])
            else:
                for dx, dy in ((-2.0, -1.0), (2.0, -1.0), (0.0, -2.5), (0.0, 1.5)):
                    if len(chosen) >= cluster_size:
                        break
                    chosen.append(np.array([np.clip(cx + dx, 2.0, w - 3.0), np.clip(cy + dy, 2.0, h - 3.0)]))
            while len(chosen) < cluster_size:
                chosen.append(chosen[0].copy())
            clusters[i] = np.stack(chosen[:cluster_size], axis=0)
        return clusters

    @staticmethod
    def _rigid_pair_bounds(init_pts: np.ndarray) -> np.ndarray:
        """Pure-2D rigid-hand upper bound on inter-keypoint pixel distance (zero calibration!)."""
        k = init_pts.shape[0]
        bounds = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                d0 = float(np.linalg.norm(init_pts[i] - init_pts[j]))
                # Even moving 2x closer to camera, rigid hand keypoints stay within 2.3x initial 2D span
                bounds[i, j] = max(2.3 * d0, 75.0)
        return bounds

    @staticmethod
    def _aggregate_view(
        raw_pts: np.ndarray,      # (K, C, 2)
        raw_vis: np.ndarray,      # (K, C)
        prev_pts: Optional[np.ndarray],
        prev_img: Optional[np.ndarray],
        curr_img: np.ndarray,
        strikes: np.ndarray,      # (K, C) modified in-place
        check_latch: bool,
        init_pts: Optional[np.ndarray] = None,
        max_pair: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        k, c = raw_pts.shape[:2]
        h, w = curr_img.shape[:2]

        if check_latch and prev_pts is not None and prev_img is not None:
            step_disp = np.linalg.norm(raw_pts - prev_pts, axis=2)  # (K, C)
            active_prev = strikes < 2
            arm_disps = step_disp[active_prev] if np.any(active_prev) else step_disp.ravel()
            max_arm_disp = float(np.percentile(arm_disps, 85.0)) if len(arm_disps) > 0 else 0.0
            fdiff = np.linalg.norm(curr_img.astype(np.float32) - prev_img.astype(np.float32), axis=2) if max_arm_disp >= 3.0 else None
            for i in range(k):
                for m in range(c):
                    # 1. Impossible single-step teleport (> 55 px in one 2.5 cm servo tick -> background re-detection!)
                    if step_disp[i, m] > 55.0:
                        strikes[i, m] = max(strikes[i, m], 3)
                        continue
                    if fdiff is not None:
                        px, py = int(round(raw_pts[i, m, 0])), int(round(raw_pts[i, m, 1]))
                        x0, x1 = max(0, px - 4), min(w, px + 5)
                        y0, y1 = max(0, py - 4), min(h, py + 5)
                        patch = fdiff[y0:y1, x0:x1]
                        loc_d = float(np.median(patch)) if patch.size > 0 else 0.0
                        if step_disp[i, m] < 0.75 and loc_d < 6.0:
                            strikes[i, m] = min(strikes[i, m] + 1, 5)
                        elif step_disp[i, m] >= 1.8 and loc_d >= 8.0:
                            strikes[i, m] = 0

        out_pts = np.zeros((k, 2), dtype=np.float64)
        out_vis = np.zeros(k, dtype=np.float64)
        for i in range(k):
            alive = (strikes[i] < 2) & (raw_vis[i] >= 0.05)
            if int(np.sum(alive)) >= 1:
                pts_a = raw_pts[i, alive]
                vis_a = raw_vis[i, alive]
                med = np.median(pts_a, axis=0)
                inlier = np.linalg.norm(pts_a - med, axis=1) <= 10.0
                if np.any(inlier):
                    pts_a, vis_a = pts_a[inlier], vis_a[inlier]
                w_a = vis_a / (float(np.sum(vis_a)) + 1e-8)
                out_pts[i] = np.sum(pts_a * w_a[:, None], axis=0)
                out_vis[i] = float(np.clip(np.max(vis_a), 0.22, 1.0))
            else:
                best_m = int(np.argmax(raw_vis[i]))
                out_pts[i] = raw_pts[i, best_m]
                out_vis[i] = 0.0

        # 2. Pure-2D Rigid-Hand Pairwise Distance Gate (zero calibration!):
        #    If CoTracker3 teleports an occluded fingertip back to its t=0 static background appearance
        #    (e.g., striped wooden rack), its 2D distance to sibling hand keypoints exceeds the rigid hand bound!
        if k >= 2 and init_pts is not None and max_pair is not None:
            violations = np.zeros(k, dtype=np.int32)
            for i in range(k):
                if out_vis[i] <= 0.05:
                    continue
                for j in range(i + 1, k):
                    if out_vis[j] <= 0.05:
                        continue
                    dij = float(np.linalg.norm(out_pts[i] - out_pts[j]))
                    if dij > max_pair[i, j]:
                        violations[i] += 1
                        violations[j] += 1
            if int(np.max(violations)) > 0:
                if k >= 3 and int(np.max(violations)) >= 2:
                    # 2-vs-1 majority vote: the single anchor violating BOTH siblings is background-latched!
                    for i in range(k):
                        if violations[i] >= 2:
                            out_vis[i] = 0.0
                else:
                    # Pairwise conflict (K==2 or 2 remaining active): the anchor still stuck near its t=0
                    # static origin while its sibling moved far away is the static background latch!
                    disp_from_init = np.linalg.norm(out_pts - init_pts, axis=1)
                    conf_idx = [i for i in range(k) if violations[i] > 0]
                    if len(conf_idx) >= 2:
                        # Prefer dropping whichever stayed closer to t=0 background (or has lower raw vis if both moved)
                        d_vals = [float(disp_from_init[i]) for i in conf_idx]
                        if max(d_vals) - min(d_vals) > 25.0:
                            bad = conf_idx[int(np.argmin(d_vals))]
                        else:
                            bad = conf_idx[int(np.argmin([float(out_vis[i]) for i in conf_idx]))]
                        out_vis[bad] = 0.0

        return out_pts, out_vis

    @staticmethod
    def _snapshot_state(pred) -> dict:
        m = pred.model
        return {
            "online_ind": m.online_ind,
            "online_track_feat": [None if t is None else t.clone() for t in m.online_track_feat],
            "online_track_support": [None if t is None else t.clone() for t in m.online_track_support],
            "online_coords_predicted": None if m.online_coords_predicted is None else m.online_coords_predicted.clone(),
            "online_vis_predicted": None if m.online_vis_predicted is None else m.online_vis_predicted.clone(),
            "online_conf_predicted": None if m.online_conf_predicted is None else m.online_conf_predicted.clone(),
        }

    @staticmethod
    def _restore_state(pred, snap: dict) -> None:
        m = pred.model
        m.online_ind = snap["online_ind"]
        m.online_track_feat = snap["online_track_feat"]
        m.online_track_support = snap["online_track_support"]
        m.online_coords_predicted = snap["online_coords_predicted"]
        m.online_vis_predicted = snap["online_vis_predicted"]
        m.online_conf_predicted = snap["online_conf_predicted"]

    def _infer_chunk(self, pred, chunk_frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        vid = torch.from_numpy(np.stack(chunk_frames)).permute(0, 3, 1, 2)[None].float().to(self.device)
        B, T, C, H, W = vid.shape
        with torch.no_grad():
            vid_rs = F.interpolate(
                vid.reshape(B * T, C, H, W), tuple(pred.interp_shape), mode="bilinear", align_corners=True
            ).reshape(B, T, 3, pred.interp_shape[0], pred.interp_shape[1])
            tracks, visibilities, confidence, _ = pred.model(
                video=vid_rs, queries=pred.queries, iters=6, is_online=True
            )
            if self.add_support_grid:
                tracks = tracks[:, :, :pred.N]
                visibilities = visibilities[:, :, :pred.N]
                confidence = confidence[:, :, :pred.N]
            scale = tracks.new_tensor([(W - 1) / (pred.interp_shape[1] - 1), (H - 1) / (pred.interp_shape[0] - 1)])
            tracks_px = (tracks * scale)[0, -1].detach().cpu().numpy().astype(np.float64)
            vis_score = (visibilities * confidence)[0, -1].detach().cpu().numpy().astype(np.float64)
        return (
            tracks_px.reshape(self._n_kpts, self.cluster_size, 2),
            np.clip(vis_score, 0.0, 1.0).reshape(self._n_kpts, self.cluster_size),
        )

    def _init_view(self, pred, img_rgb: np.ndarray, cluster_kpts: np.ndarray) -> None:
        import torch  # type: ignore

        vid0 = torch.from_numpy(img_rgb[None, None]).permute(0, 1, 4, 2, 3).float().to(self.device)
        p = np.asarray(cluster_kpts, dtype=np.float32).reshape(-1, 2)
        t_col = np.zeros((p.shape[0], 1), dtype=np.float32)
        q = torch.from_numpy(np.concatenate([t_col, p], axis=1))[None].to(self.device)
        with torch.no_grad():
            pred(video_chunk=vid0, is_first_step=True, queries=q, add_support_grid=self.add_support_grid)

    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
        fg_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> TrackingState:
        self._ensure_models()
        p1 = np.asarray(kpts_view1, dtype=np.float64).reshape(-1, 2).copy()
        p2 = np.asarray(kpts_view2, dtype=np.float64).reshape(-1, 2).copy()
        self._n_kpts = p1.shape[0]
        fg1 = fg_masks[0] if fg_masks is not None else None
        fg2 = fg_masks[1] if fg_masks is not None else None
        cl1 = self._sample_cluster(batch.view1, p1, fg1, self.cluster_size)
        cl2 = self._sample_cluster(batch.view2, p2, fg2, self.cluster_size)

        self._frames1 = [batch.view1.copy()]
        self._frames2 = [batch.view2.copy()]
        self._committed1 = 0
        self._committed2 = 0
        self._evaluated1 = 1
        self._evaluated2 = 1
        self._init_view(self._model1, batch.view1, cl1)
        self._init_view(self._model2, batch.view2, cl2)

        self._raw_pts1, self._raw_pts2 = cl1.copy(), cl2.copy()
        self._raw_vis1 = np.ones((self._n_kpts, self.cluster_size), dtype=np.float64)
        self._raw_vis2 = np.ones((self._n_kpts, self.cluster_size), dtype=np.float64)
        self._prev_eval_pts1, self._prev_eval_pts2 = cl1.copy(), cl2.copy()
        self._prev_eval_img1, self._prev_eval_img2 = batch.view1.copy(), batch.view2.copy()
        self._strikes1 = np.zeros((self._n_kpts, self.cluster_size), dtype=np.int32)
        self._strikes2 = np.zeros((self._n_kpts, self.cluster_size), dtype=np.int32)
        self._init_pts1, self._init_pts2 = p1.copy(), p2.copy()
        self._max_pair1 = self._rigid_pair_bounds(p1)
        self._max_pair2 = self._rigid_pair_bounds(p2)
        self._last_pts1, self._last_pts2 = p1.copy(), p2.copy()
        self._last_vis1 = np.ones(self._n_kpts, dtype=np.float64)
        self._last_vis2 = np.ones(self._n_kpts, dtype=np.float64)
        return self._pack()

    def _push_and_eval_view(
        self,
        pred,
        frames: list[np.ndarray],
        committed: int,
        evaluated: int,
        new_frame: np.ndarray,
        raw_pts: np.ndarray,
        raw_vis: np.ndarray,
        eval_now: bool = True,
    ) -> tuple[int, int, np.ndarray, np.ndarray]:
        is_dup = len(frames) > 0 and float(np.max(np.abs(frames[-1].astype(np.int16) - new_frame.astype(np.int16)))) < 2.0
        if not is_dup:
            frames.append(new_frame.copy())

        step = int(pred.step)  # 8
        win = 2 * step         # 16
        pts, vis = raw_pts, raw_vis

        while True:
            ind = int(pred.model.online_ind)
            if len(frames) >= ind + win:
                pts, vis = self._infer_chunk(pred, frames[ind:ind + win])
                committed = ind + win
                evaluated = committed
            else:
                break

        # ALWAYS run live non-mutating peek when `eval_now=True` and new frames arrived since last eval
        # (even if `is_dup=True` because `push_frame` already appended this substep's final frame!).
        if eval_now and len(frames) > evaluated:
            ind = int(pred.model.online_ind)
            tail = frames[ind:]
            if len(tail) >= 2 and (ind == 0 or len(tail) > step):
                snap = self._snapshot_state(pred)
                pts, vis = self._infer_chunk(pred, tail)
                self._restore_state(pred, snap)
                evaluated = len(frames)

        return committed, evaluated, pts, vis

    def push_frame(self, batch: CameraBatch) -> None:
        """Ingest an intermediate substep frame (commits automatically every 8 frames, no extra peek!)."""
        assert self._model1 is not None and self._model2 is not None
        assert self._raw_pts1 is not None and self._raw_pts2 is not None
        assert self._raw_vis1 is not None and self._raw_vis2 is not None
        assert self._strikes1 is not None and self._strikes2 is not None
        c1_old, c2_old = self._committed1, self._committed2
        self._committed1, self._evaluated1, self._raw_pts1, self._raw_vis1 = self._push_and_eval_view(
            self._model1, self._frames1, self._committed1, self._evaluated1, batch.view1, self._raw_pts1, self._raw_vis1, eval_now=False
        )
        self._committed2, self._evaluated2, self._raw_pts2, self._raw_vis2 = self._push_and_eval_view(
            self._model2, self._frames2, self._committed2, self._evaluated2, batch.view2, self._raw_pts2, self._raw_vis2, eval_now=False
        )
        if self._committed1 != c1_old:
            self._last_pts1, self._last_vis1 = self._aggregate_view(
                self._raw_pts1, self._raw_vis1, self._prev_eval_pts1, self._prev_eval_img1,
                batch.view1, self._strikes1, check_latch=False, init_pts=self._init_pts1, max_pair=self._max_pair1,
            )
        if self._committed2 != c2_old:
            self._last_pts2, self._last_vis2 = self._aggregate_view(
                self._raw_pts2, self._raw_vis2, self._prev_eval_pts2, self._prev_eval_img2,
                batch.view2, self._strikes2, check_latch=False, init_pts=self._init_pts2, max_pair=self._max_pair2,
            )

    def update(self, batch: CameraBatch) -> TrackingState:
        assert self._model1 is not None and self._model2 is not None
        assert self._raw_pts1 is not None and self._raw_pts2 is not None
        assert self._raw_vis1 is not None and self._raw_vis2 is not None
        assert self._strikes1 is not None and self._strikes2 is not None
        self._committed1, self._evaluated1, self._raw_pts1, self._raw_vis1 = self._push_and_eval_view(
            self._model1, self._frames1, self._committed1, self._evaluated1, batch.view1, self._raw_pts1, self._raw_vis1, eval_now=True
        )
        self._committed2, self._evaluated2, self._raw_pts2, self._raw_vis2 = self._push_and_eval_view(
            self._model2, self._frames2, self._committed2, self._evaluated2, batch.view2, self._raw_pts2, self._raw_vis2, eval_now=True
        )
        self._last_pts1, self._last_vis1 = self._aggregate_view(
            self._raw_pts1, self._raw_vis1, self._prev_eval_pts1, self._prev_eval_img1,
            batch.view1, self._strikes1, check_latch=True, init_pts=self._init_pts1, max_pair=self._max_pair1,
        )
        self._last_pts2, self._last_vis2 = self._aggregate_view(
            self._raw_pts2, self._raw_vis2, self._prev_eval_pts2, self._prev_eval_img2,
            batch.view2, self._strikes2, check_latch=True, init_pts=self._init_pts2, max_pair=self._max_pair2,
        )
        # 3. Cross-view Static-Origin Teleport Guard (100% pure-RGB, zero calibration!):
        #    Catches simultaneous multi-point teleportation back to t=0 static background (e.g. when the
        #    robot wrist fully self-occludes the fingertips in one camera and CoTracker3 re-detects the t=0
        #    background template for all keypoints together).
        if (
            self._init_pts1 is not None
            and self._init_pts2 is not None
            and self._prev_eval_img1 is not None
            and self._prev_eval_img2 is not None
        ):
            d1_init = np.linalg.norm(self._last_pts1 - self._init_pts1, axis=1)
            d2_init = np.linalg.norm(self._last_pts2 - self._init_pts2, axis=1)
            fdiff1 = np.linalg.norm(batch.view1.astype(np.float32) - self._prev_eval_img1.astype(np.float32), axis=2)
            fdiff2 = np.linalg.norm(batch.view2.astype(np.float32) - self._prev_eval_img2.astype(np.float32), axis=2)
            h1, w1 = fdiff1.shape
            h2, w2 = fdiff2.shape
            for i in range(self._n_kpts):
                if d1_init[i] > 85.0 and d2_init[i] < 28.0:
                    px, py = int(round(self._last_pts2[i, 0])), int(round(self._last_pts2[i, 1]))
                    patch = fdiff2[max(0, py - 4):min(h2, py + 5), max(0, px - 4):min(w2, px + 5)]
                    if patch.size == 0 or float(np.median(patch)) < 9.0:
                        self._last_vis2[i] = 0.0
                if d2_init[i] > 85.0 and d1_init[i] < 28.0:
                    px, py = int(round(self._last_pts1[i, 0])), int(round(self._last_pts1[i, 1]))
                    patch = fdiff1[max(0, py - 4):min(h1, py + 5), max(0, px - 4):min(w1, px + 5)]
                    if patch.size == 0 or float(np.median(patch)) < 9.0:
                        self._last_vis1[i] = 0.0

        self._prev_eval_pts1, self._prev_eval_pts2 = self._raw_pts1.copy(), self._raw_pts2.copy()
        self._prev_eval_img1, self._prev_eval_img2 = batch.view1.copy(), batch.view2.copy()
        return self._pack()

    def refresh_reference(self, batch: CameraBatch) -> tuple[bool, bool]:
        """Online appearance-template refresh (A-1, 100% training-free & task-agnostic).

        Re-anchors CoTracker3Online's reference frame to `batch` for any view where all keypoints
        are currently active & unoccluded (vis >= 0.20). Prevents t=0 template staleness and
        background-origin teleportation across large 4-DoF/6-DoF rotations while keeping sliding
        windows short and fast.
        """
        assert self._model1 is not None and self._model2 is not None
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None

        refreshed1 = False
        refreshed2 = False
        if bool(np.all(self._last_vis1 >= 0.20)):
            p1 = self._last_pts1.copy()
            # Keep the live inlier cluster pixels already riding on the solid hand (never sample background!)
            cl1 = np.repeat(p1[:, None, :], self.cluster_size, axis=1)
            if self._raw_pts1 is not None and self._strikes1 is not None:
                for i in range(self._n_kpts):
                    cl1[i, 0] = p1[i]
                    for m in range(1, self.cluster_size):
                        if self._strikes1[i, m] < 2 and float(np.linalg.norm(self._raw_pts1[i, m] - p1[i])) <= 8.0:
                            cl1[i, m] = self._raw_pts1[i, m]
            self._frames1 = [batch.view1.copy()]
            self._committed1 = 0
            self._evaluated1 = 1
            self._init_view(self._model1, batch.view1, cl1)
            self._raw_pts1 = cl1.copy()
            self._raw_vis1 = np.ones((self._n_kpts, self.cluster_size), dtype=np.float64)
            self._prev_eval_pts1 = cl1.copy()
            self._prev_eval_img1 = batch.view1.copy()
            self._strikes1 = np.zeros((self._n_kpts, self.cluster_size), dtype=np.int32)
            self._init_pts1 = p1.copy()
            self._max_pair1 = self._rigid_pair_bounds(p1)
            self._last_vis1 = np.ones(self._n_kpts, dtype=np.float64)
            refreshed1 = True

        if bool(np.all(self._last_vis2 >= 0.20)):
            p2 = self._last_pts2.copy()
            cl2 = np.repeat(p2[:, None, :], self.cluster_size, axis=1)
            if self._raw_pts2 is not None and self._strikes2 is not None:
                for i in range(self._n_kpts):
                    cl2[i, 0] = p2[i]
                    for m in range(1, self.cluster_size):
                        if self._strikes2[i, m] < 2 and float(np.linalg.norm(self._raw_pts2[i, m] - p2[i])) <= 8.0:
                            cl2[i, m] = self._raw_pts2[i, m]
            self._frames2 = [batch.view2.copy()]
            self._committed2 = 0
            self._evaluated2 = 1
            self._init_view(self._model2, batch.view2, cl2)
            self._raw_pts2 = cl2.copy()
            self._raw_vis2 = np.ones((self._n_kpts, self.cluster_size), dtype=np.float64)
            self._prev_eval_pts2 = cl2.copy()
            self._prev_eval_img2 = batch.view2.copy()
            self._strikes2 = np.zeros((self._n_kpts, self.cluster_size), dtype=np.int32)
            self._init_pts2 = p2.copy()
            self._max_pair2 = self._rigid_pair_bounds(p2)
            self._last_vis2 = np.ones(self._n_kpts, dtype=np.float64)
            refreshed2 = True

        return refreshed1, refreshed2

    def _pack(self) -> TrackingState:
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None
        pixels = np.concatenate([self._last_pts1.reshape(-1), self._last_pts2.reshape(-1)])
        v1 = np.clip(self._last_vis1, 0.0, 1.0)
        v2 = np.clip(self._last_vis2, 0.0, 1.0)
        vis = np.concatenate([np.repeat(v1, 2), np.repeat(v2, 2)])
        return TrackingState(pixels=pixels.astype(np.float64), visibility=vis.astype(np.float64))


def _make_linear_bf16_fwd(orig_fwd, w_bf16, b_bf16):
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    def _linear_fwd(x):
        if (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            return F.linear(x, w_bf16, b_bf16)
        return orig_fwd(x)

    return _linear_fwd


def _make_conv2d_bf16_fwd(orig_fwd, w_bf16, b_bf16, stride, padding, dilation, groups):
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    def _conv2d_fwd(x):
        if (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            return F.conv2d(x, w_bf16, b_bf16, stride, padding, dilation, groups)
        return orig_fwd(x)

    return _conv2d_fwd


def _make_convt2d_bf16_fwd(orig_fwd, w_bf16, b_bf16, stride, padding, output_padding, groups, dilation):
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    def _convt2d_fwd(x, output_size=None):
        if (
            output_size is None
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            return F.conv_transpose2d(x, w_bf16, b_bf16, stride, padding, output_padding, groups, dilation)
        return orig_fwd(x, output_size=output_size)

    return _convt2d_fwd


def _install_sam2_bf16_weight_cache(model) -> int:
    """Cache read-only bf16 shadow copies of frozen fp32 Linear/Conv2d/ConvTranspose2d weights.

    Leaves `model.parameters()` and `model.buffers()` completely untouched in fp32 (preserving
    parameter count and dtype signature) while eliminating ~40k+ per-call fp32->bf16 weight/bias
    cast kernels under `torch.autocast('cuda', dtype=torch.bfloat16)` in inference mode.
    Bitwise identical (Tier N0) to autocast's per-call fp32->bf16 cast.
    """
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    if getattr(model, "_wiggle_bf16_cache_installed", False):
        return 0

    n_wrapped = 0
    with torch.no_grad():
        for mod in model.modules():
            mtype = type(mod)
            if mtype is nn.Linear:
                w = mod.weight
                if w is None or w.dtype != torch.float32 or not w.is_cuda:
                    continue
                w_bf16 = w.detach().to(torch.bfloat16)
                b = mod.bias
                b_bf16 = b.detach().to(torch.bfloat16) if (b is not None and b.dtype == torch.float32) else b
                mod.forward = _make_linear_bf16_fwd(mod.forward, w_bf16, b_bf16)
                n_wrapped += 1
            elif mtype is nn.Conv2d and mod.padding_mode == "zeros":
                w = mod.weight
                if w is None or w.dtype != torch.float32 or not w.is_cuda:
                    continue
                w_bf16 = w.detach().to(torch.bfloat16)
                b = mod.bias
                b_bf16 = b.detach().to(torch.bfloat16) if (b is not None and b.dtype == torch.float32) else b
                mod.forward = _make_conv2d_bf16_fwd(
                    mod.forward, w_bf16, b_bf16, mod.stride, mod.padding, mod.dilation, mod.groups
                )
                n_wrapped += 1
            elif mtype is nn.ConvTranspose2d and mod.padding_mode == "zeros":
                w = mod.weight
                if w is None or w.dtype != torch.float32 or not w.is_cuda:
                    continue
                w_bf16 = w.detach().to(torch.bfloat16)
                b = mod.bias
                b_bf16 = b.detach().to(torch.bfloat16) if (b is not None and b.dtype == torch.float32) else b
                mod.forward = _make_convt2d_bf16_fwd(
                    mod.forward,
                    w_bf16,
                    b_bf16,
                    mod.stride,
                    mod.padding,
                    mod.output_padding,
                    mod.groups,
                    mod.dilation,
                )
                n_wrapped += 1

    model._wiggle_bf16_cache_installed = True
    return n_wrapped


def _make_hopper_sdpa_ctx():
    """Return a context manager factory prioritizing Hopper cuDNN SDPA (`set_priority=True`)."""
    import contextlib
    import inspect
    from torch.nn.attention import SDPBackend, sdpa_kernel  # type: ignore

    backends = [
        SDPBackend.CUDNN_ATTENTION,
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.MATH,
    ]
    has_prio = "set_priority" in inspect.signature(sdpa_kernel).parameters

    @contextlib.contextmanager
    def _ctx():
        if has_prio:
            with sdpa_kernel(backends, set_priority=True):
                yield
        else:
            with sdpa_kernel(backends):
                yield

    return _ctx


_TRITON_ROPE_KERNEL = None
_TRITON_ROPE_CHECKED = False


def _get_triton_rope_kernel():
    """Lazily compile and cache fused real-valued 2D RoPE in-place Triton kernel for (Q, K)."""
    global _TRITON_ROPE_KERNEL, _TRITON_ROPE_CHECKED
    if _TRITON_ROPE_CHECKED:
        return _TRITON_ROPE_KERNEL
    _TRITON_ROPE_CHECKED = True
    try:
        import triton  # type: ignore
        import triton.language as tl  # type: ignore
        globals()["tl"] = tl

        @triton.jit
        def _rope_2d_inplace_kernel(
            X_ptr,
            COS_ptr,
            SIN_ptr,
            sB,
            sH,
            sN,
            H,
            N,
            Nq,
            HALF_D: tl.constexpr,
            HALF_D_POW2: tl.constexpr,
            BLOCK_N: tl.constexpr,
            REPEAT_FREQ: tl.constexpr,
        ):
            pid_n = tl.program_id(0)
            pid_bh = tl.program_id(1)
            b = pid_bh // H
            h = pid_bh - b * H

            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            offs_d = tl.arange(0, HALF_D_POW2)
            mask = (offs_n[:, None] < N) & (offs_d[None, :] < HALF_D)

            base_bh = b.to(tl.int64) * sB + h.to(tl.int64) * sH
            row_off = offs_n[:, None] * sN + offs_d[None, :] * 2
            ptr_r = X_ptr + base_bh + row_off
            ptr_i = ptr_r + 1

            x_r = tl.load(ptr_r, mask=mask, other=0.0).to(tl.float32)
            x_i = tl.load(ptr_i, mask=mask, other=0.0).to(tl.float32)

            freq_n = (offs_n % Nq) if REPEAT_FREQ else offs_n
            f_off = freq_n[:, None] * HALF_D + offs_d[None, :]
            c = tl.load(COS_ptr + f_off, mask=mask, other=1.0)
            s = tl.load(SIN_ptr + f_off, mask=mask, other=0.0)

            out_r = x_r * c - x_i * s
            out_i = x_r * s + x_i * c
            tl.store(ptr_r, out_r.to(X_ptr.dtype.element_ty), mask=mask)
            tl.store(ptr_i, out_i.to(X_ptr.dtype.element_ty), mask=mask)

        _TRITON_ROPE_KERNEL = _rope_2d_inplace_kernel
    except Exception:
        _TRITON_ROPE_KERNEL = None
    return _TRITON_ROPE_KERNEL


def _triton_rope_2d_qk_inplace(q, k, cos, sin, num_k_rope: int) -> bool:
    """Apply exact fp32 2D RoPE in-place to q (B,H,Nq,D) and k[:,:,:num_k_rope] with low register pressure."""
    import torch  # type: ignore

    kernel = _get_triton_rope_kernel()
    if kernel is None:
        return False
    if (
        not q.is_cuda
        or not k.is_cuda
        or q.ndim != 4
        or k.ndim != 4
        or q.dtype != k.dtype
        or q.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or q.stride(-1) != 1
        or k.stride(-1) != 1
    ):
        return False
    B, H, Nq, D = q.shape
    if D <= 0 or (D % 2) != 0 or num_k_rope < 0 or num_k_rope > k.shape[2]:
        return False
    if cos.shape != (Nq, D // 2) or sin.shape != (Nq, D // 2):
        return False
    half_d = D // 2
    half_d_pow2 = 1 << (half_d - 1).bit_length()
    if half_d_pow2 < 16:
        half_d_pow2 = 16
    # Keep BLOCK_N * half_d_pow2 <= 512 (~4 pairs/thread at 4 warps) -> ~32 regs, zero register spills!
    block_n = max(1, 512 // half_d_pow2)
    q_blocks = (Nq + block_n - 1) // block_n
    if q_blocks > 0:
        kernel[(q_blocks, B * H)](
            q,
            cos,
            sin,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            H,
            Nq,
            Nq,
            HALF_D=half_d,
            HALF_D_POW2=half_d_pow2,
            BLOCK_N=block_n,
            REPEAT_FREQ=False,
            num_warps=4,
        )
    if num_k_rope > 0:
        k_blocks = (num_k_rope + block_n - 1) // block_n
        kernel[(k_blocks, B * H)](
            k,
            cos,
            sin,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            H,
            num_k_rope,
            Nq,
            HALF_D=half_d,
            HALF_D_POW2=half_d_pow2,
            BLOCK_N=block_n,
            REPEAT_FREQ=(num_k_rope != Nq),
            num_warps=4,
        )
    return True


def _make_rope_attn_cudnn_fwd(mod, apply_rotary_enc, sdpa_ctx_factory, use_triton_rope: bool = False):
    import math
    import torch.nn.functional as F  # type: ignore

    def _fwd(q, k, v, num_k_exclude_rope=0):
        q = mod.q_proj(q)
        k = mod.k_proj(k)
        v = mod.v_proj(v)
        q = mod._separate_heads(q, mod.num_heads)
        k = mod._separate_heads(k, mod.num_heads)
        v = mod._separate_heads(v, mod.num_heads)

        w = h = math.sqrt(q.shape[-2])
        if mod.freqs_cis.device != q.device:
            mod.freqs_cis = mod.freqs_cis.to(q.device)
        if mod.freqs_cis.shape[0] != q.shape[-2]:
            mod.freqs_cis = mod.compute_cis(end_x=w, end_y=h).to(q.device)
        if q.shape[-2] != k.shape[-2]:
            assert mod.rope_k_repeat
        num_k_rope = k.size(-2) - num_k_exclude_rope
        done_triton = False
        if use_triton_rope and (num_k_rope == 0 or num_k_rope == q.shape[-2] or (mod.rope_k_repeat and (num_k_rope % q.shape[-2] == 0))):
            if getattr(mod, "_wiggle_rope_src", None) is not mod.freqs_cis:
                mod._wiggle_rope_cos = mod.freqs_cis.real.contiguous()
                mod._wiggle_rope_sin = mod.freqs_cis.imag.contiguous()
                mod._wiggle_rope_src = mod.freqs_cis
            done_triton = _triton_rope_2d_qk_inplace(
                q, k, mod._wiggle_rope_cos, mod._wiggle_rope_sin, num_k_rope
            )
        if not done_triton:
            q, k[:, :, :num_k_rope] = apply_rotary_enc(
                q,
                k[:, :, :num_k_rope],
                freqs_cis=mod.freqs_cis,
                repeat_freqs_k=mod.rope_k_repeat,
            )
        dropout_p = mod.dropout_p if mod.training else 0.0
        with sdpa_ctx_factory():
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = mod._recombine_heads(out)
        out = mod.out_proj(out)
        return out

    return _fwd


def _make_attn_cudnn_fwd(mod, sdpa_ctx_factory):
    import torch.nn.functional as F  # type: ignore

    def _fwd(q, k, v):
        q = mod.q_proj(q)
        k = mod.k_proj(k)
        v = mod.v_proj(v)
        q = mod._separate_heads(q, mod.num_heads)
        k = mod._separate_heads(k, mod.num_heads)
        v = mod._separate_heads(v, mod.num_heads)
        dropout_p = mod.dropout_p if mod.training else 0.0
        with sdpa_ctx_factory():
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = mod._recombine_heads(out)
        out = mod.out_proj(out)
        return out

    return _fwd


def _install_sam2_cudnn_sdpa(pred) -> int:
    """Enable Hopper cuDNN SDPA priority (`set_priority=True`) and optional fused Triton 2D RoPE."""
    use_triton_rope = os.environ.get("WIGGLE_SAM2_BATCH_TRACK", "0").strip() in ("1", "true", "True")
    if getattr(pred, "_wiggle_cudnn_sdpa_installed", False) and (
        not use_triton_rope or getattr(pred, "_wiggle_triton_rope_installed", False)
    ):
        return 0
    import sam2.modeling.sam.transformer as sam_tr  # type: ignore

    sdpa_ctx_factory = _make_hopper_sdpa_ctx()
    apply_rotary_enc = sam_tr.apply_rotary_enc
    n_wrapped = 0
    for mod in pred.modules():
        cname = type(mod).__name__
        if cname == "RoPEAttention" and hasattr(mod, "freqs_cis") and hasattr(mod, "compute_cis"):
            mod.forward = _make_rope_attn_cudnn_fwd(
                mod, apply_rotary_enc, sdpa_ctx_factory, use_triton_rope=use_triton_rope
            )
            n_wrapped += 1
        elif cname == "Attention" and hasattr(mod, "_separate_heads") and hasattr(mod, "q_proj"):
            mod.forward = _make_attn_cudnn_fwd(mod, sdpa_ctx_factory)
            n_wrapped += 1
    pred._wiggle_cudnn_sdpa_installed = True
    if use_triton_rope:
        pred._wiggle_triton_rope_installed = True
    return n_wrapped


def _make_linear_bf16_matmul_add_fwd(orig_fwd, w_bf16, b_bf16):
    """BF16 linear using matmul + in-place contiguous add_ (matches 3D non-contiguous F.linear bf16 rounding at 10x bias speed)."""
    import torch  # type: ignore

    w_t = w_bf16.t()

    def _linear_fwd(x):
        if (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and not torch.is_grad_enabled()
        ):
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            out = torch.matmul(x, w_t)
            if b_bf16 is not None:
                out.add_(b_bf16)
            return out
        return orig_fwd(x)

    return _linear_fwd


def _install_sam2_fast_mem_attn(pred) -> bool:
    """Optimize pred.memory_attention layout & hoisting (bitwise identical to eager MemoryAttention):
    1. Make batch_first tensors contiguous ONCE at entry (eliminates 13x hidden contiguous copies & strided adds).
    2. Hoist (memory + memory_pos).to(bf16) and memory.to(bf16) ONCE before the 4-layer loop.
    3. Cast norm1/2/3 outputs to bf16 ONCE before Q/K/V projections (eliminates 2x redundant casts/layer).
    """
    if getattr(pred, "_wiggle_fast_mem_attn_installed", False):
        return False
    mem_attn = getattr(pred, "memory_attention", None)
    if mem_attn is None or not hasattr(mem_attn, "layers") or not hasattr(mem_attn, "norm"):
        return False
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    use_fast_kv = os.environ.get("WIGGLE_SAM2_FAST_MEM_KV", "0").strip() in ("1", "true", "True")
    if use_fast_kv:
        with torch.no_grad():
            for layer in mem_attn.layers:
                ca = getattr(layer, "cross_attn_image", None)
                if ca is None:
                    continue
                for proj_name in ("k_proj", "v_proj"):
                    mod = getattr(ca, proj_name, None)
                    if type(mod) is nn.Linear:
                        w = mod.weight
                        if w is None or w.dtype != torch.float32 or not w.is_cuda:
                            continue
                        w_bf16 = w.detach().to(torch.bfloat16)
                        b = mod.bias
                        b_bf16 = b.detach().to(torch.bfloat16) if (b is not None and b.dtype == torch.float32) else b
                        mod.forward = _make_linear_bf16_matmul_add_fwd(mod.forward, w_bf16, b_bf16)

    orig_fwd = mem_attn.forward

    def _fast_mem_attn_fwd(curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens=0):
        if (
            mem_attn.training
            or torch.is_grad_enabled()
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            return orig_fwd(
                curr=curr,
                memory=memory,
                curr_pos=curr_pos,
                memory_pos=memory_pos,
                num_obj_ptr_tokens=num_obj_ptr_tokens,
            )

        if isinstance(curr, list):
            curr, curr_pos = curr[0], curr_pos[0]

        output = curr
        if mem_attn.pos_enc_at_input and curr_pos is not None:
            output = output + 0.1 * curr_pos

        if mem_attn.batch_first:
            output = output.transpose(0, 1).contiguous()
            if curr_pos is not None:
                curr_pos = curr_pos.transpose(0, 1).contiguous()
            if use_fast_kv:
                memory = memory.transpose(0, 1).contiguous()
                if memory_pos is not None:
                    memory_pos = memory_pos.transpose(0, 1).contiguous()
            else:
                memory = memory.transpose(0, 1)
                if memory_pos is not None:
                    memory_pos = memory_pos.transpose(0, 1)
        else:
            if not output.is_contiguous():
                output = output.contiguous()

        v_mem_bf16 = memory if memory.dtype == torch.bfloat16 else memory.to(torch.bfloat16)
        k_mem_with_pos_bf16 = None
        if memory_pos is not None:
            k_mem_with_pos_bf16 = (memory + memory_pos).to(torch.bfloat16)

        for layer in mem_attn.layers:
            # Self-attention
            tgt2 = layer.norm1(output)
            if layer.pos_enc_at_attn and curr_pos is not None:
                q_sa = k_sa = (tgt2 + curr_pos).to(torch.bfloat16)
                v_sa = tgt2.to(torch.bfloat16)
            else:
                q_sa = k_sa = v_sa = tgt2.to(torch.bfloat16)
            sa_out = layer.self_attn(q_sa, k_sa, v=v_sa)
            if output.dtype == torch.float32 or output.dtype == sa_out.dtype:
                output.add_(sa_out)
            else:
                output = output + sa_out

            # Cross-attention
            tgt2 = layer.norm2(output)
            if layer.pos_enc_at_cross_attn_queries and curr_pos is not None:
                q_ca = (tgt2 + curr_pos).to(torch.bfloat16)
            else:
                q_ca = tgt2.to(torch.bfloat16)
            if layer.pos_enc_at_cross_attn_keys and k_mem_with_pos_bf16 is not None:
                k_ca = k_mem_with_pos_bf16
            else:
                k_ca = v_mem_bf16
            if num_obj_ptr_tokens > 0:
                ca_out = layer.cross_attn_image(q=q_ca, k=k_ca, v=v_mem_bf16, num_k_exclude_rope=num_obj_ptr_tokens)
            else:
                ca_out = layer.cross_attn_image(q=q_ca, k=k_ca, v=v_mem_bf16)
            if output.dtype == torch.float32 or output.dtype == ca_out.dtype:
                output.add_(ca_out)
            else:
                output = output + ca_out

            # FFN
            tgt2 = layer.norm3(output).to(torch.bfloat16)
            ff_out = layer.linear2(layer.activation(layer.linear1(tgt2)))
            if output.dtype == torch.float32 or output.dtype == ff_out.dtype:
                output.add_(ff_out)
            else:
                output = output + ff_out

        normed_output = mem_attn.norm(output)
        if mem_attn.batch_first:
            normed_output = normed_output.transpose(0, 1)
        return normed_output

    mem_attn.forward = _fast_mem_attn_fwd
    pred._wiggle_fast_mem_attn_installed = True
    return True


_COMPILED_FWD_IMAGE: dict[int, object] = {}
_COMPILED_MEM_ENCODER: dict[int, object] = {}
_CUDAGRAPH_DUAL_ENC: dict[tuple, dict] = {}


def _get_or_capture_dual_enc_cudagraph(pred, sz: int, k: int, device, init_u8, fwd_fn):
    """Capture a manual torch.cuda.CUDAGraph for static B=2 encode + B=2*K feature prep (zero Inductor cudagraph warnings)."""
    import torch  # type: ignore

    key = (id(pred), int(sz), int(k), bool(torch.are_deterministic_algorithms_enabled()))
    entry = _CUDAGRAPH_DUAL_ENC.get(key)
    if entry is not None:
        return entry

    static_u8 = torch.empty((2, sz, sz, 3), dtype=torch.uint8, device=device)
    static_u8.copy_(init_u8, non_blocking=True)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _body():
        x = (static_u8.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
        bout = fwd_fn(x)
        fpn = bout["backbone_fpn"]
        pos = bout["vision_pos_enc"]
        exp_dual = {
            "backbone_fpn": [
                f.unsqueeze(1).expand(2, k, -1, -1, -1).reshape(2 * k, f.shape[1], f.shape[2], f.shape[3])
                for f in fpn
            ],
            "vision_pos_enc": [
                (
                    p[0:1].expand(2 * k, -1, -1, -1)
                    if p.shape[0] == 1
                    else p.unsqueeze(1).expand(2, k, -1, -1, -1).reshape(2 * k, p.shape[1], p.shape[2], p.shape[3])
                )
                for p in pos
            ],
        }
        _, vf, vpe, fs = pred._prepare_backbone_features(exp_dual)
        return vf, vpe, fs

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device=device))
    with torch.cuda.stream(s), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        _body()
        _body()
    torch.cuda.current_stream(device=device).wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        vf_out, vpe_out, fs_out = _body()

    entry = {
        "graph": g,
        "static_u8": static_u8,
        "mean": mean,
        "std": std,
        "vf": vf_out,
        "vpe": vpe_out,
        "fs": fs_out,
    }
    _CUDAGRAPH_DUAL_ENC[key] = entry
    return entry


def _make_static_mem_enc_fwd(orig_fwd, compiled_true, compiled_false, target_b: int = 6):
    def _mem_enc_fwd(pix_feat, masks, skip_mask_sigmoid=False):
        if (
            pix_feat.is_cuda
            and pix_feat.shape[0] == target_b
            and masks.shape[0] == target_b
            and pix_feat.ndim == 4
            and masks.ndim == 4
        ):
            return compiled_true(pix_feat, masks) if skip_mask_sigmoid else compiled_false(pix_feat, masks)
        return orig_fwd(pix_feat, masks, skip_mask_sigmoid=skip_mask_sigmoid)

    return _mem_enc_fwd


def _install_sam2_compiled_mem_encoder(pred, target_b: int = 6) -> bool:
    """Compile `pred.memory_encoder` for static batch `target_b` (eager fallback for B=3 init)."""
    if getattr(pred, "_wiggle_compiled_mem_enc_installed", False):
        return False
    mem_enc = getattr(pred, "memory_encoder", None)
    if mem_enc is None:
        return False
    import torch  # type: ignore

    orig_fwd = mem_enc.forward

    def _static_call_true(pix_feat, masks):
        return orig_fwd(pix_feat, masks, skip_mask_sigmoid=True)

    def _static_call_false(pix_feat, masks):
        return orig_fwd(pix_feat, masks, skip_mask_sigmoid=False)

    c_true = torch.compile(_static_call_true, mode="default")
    c_false = torch.compile(_static_call_false, mode="default")
    _COMPILED_MEM_ENCODER[id(pred)] = (c_true, c_false)
    mem_enc.forward = _make_static_mem_enc_fwd(orig_fwd, c_true, c_false, target_b=target_b)
    pred._wiggle_compiled_mem_enc_installed = True
    return True


def _get_compiled_forward_image(pred):
    """Return a compiled `pred.forward_image` wrapper stored off-module so `pred` params/names stay untouched."""
    key = id(pred)
    fn = _COMPILED_FWD_IMAGE.get(key)
    if fn is not None:
        return fn
    import torch  # type: ignore

    use_cudnn = os.environ.get("WIGGLE_SAM2_CUDNN_SDPA", "0").strip() in ("1", "true", "True")
    sdpa_ctx_factory = _make_hopper_sdpa_ctx() if use_cudnn else None

    if sdpa_ctx_factory is not None:
        def _fwd_img(x):
            with sdpa_ctx_factory():
                return pred.forward_image(x)
    else:
        def _fwd_img(x):
            return pred.forward_image(x)

    compiled = torch.compile(_fwd_img, mode="default")
    _COMPILED_FWD_IMAGE[key] = compiled
    return compiled


class _SingleViewSAM2Stream:
    """Online constant-memory SAM 2.1 multi-object streaming mask tracker for one uncalibrated camera."""

    def __init__(self, predictor, num_objs: int, device: str = "cuda", max_mem_frames: int = 16):
        self.pred = predictor
        self.num_objs = int(num_objs)
        self.device = device
        self.max_mem_frames = max(8, int(max_mem_frames))
        self.out_dict: dict[str, dict] = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.frame_idx: int = 0
        self.H: int = 512
        self.W: int = 512
        self._mean = None
        self._std = None
        self._pin_buf = None
        self._use_fast_prep = os.environ.get("WIGGLE_SAM2_BF16_CACHE", "0").strip() in ("1", "true", "True")

    def _prep_tensor(self, img_rgb: np.ndarray):
        import torch  # type: ignore

        sz = int(self.pred.image_size)
        rs = cv2.resize(img_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        if self._mean is None:
            self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
            self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)
        if self._use_fast_prep and str(self.device).startswith("cuda"):
            if self._pin_buf is None or self._pin_buf.shape != rs.shape:
                self._pin_buf = torch.empty(rs.shape, dtype=torch.uint8, pin_memory=True)
            self._pin_buf.copy_(torch.from_numpy(rs))
            t = self._pin_buf.to(self.device, non_blocking=True).permute(2, 0, 1).float() / 255.0
        else:
            t = torch.from_numpy(rs).permute(2, 0, 1).float().to(self.device) / 255.0
        return ((t - self._mean) / self._std).unsqueeze(0)

    def _encode_img(self, img_rgb: np.ndarray):
        import torch  # type: ignore

        with torch.inference_mode(), torch.autocast(self.device if self.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            x = self._prep_tensor(img_rgb)
            bout = self.pred.forward_image(x)
            exp = {
                "backbone_fpn": [f.expand(self.num_objs, -1, -1, -1) for f in bout["backbone_fpn"]],
                "vision_pos_enc": [p.expand(self.num_objs, -1, -1, -1) for p in bout["vision_pos_enc"]],
            }
            _, vf, vpe, fs = self.pred._prepare_backbone_features(exp)
        return vf, vpe, fs

    @staticmethod
    def _compact(cur_out: dict) -> dict:
        import torch  # type: ignore

        mmf = cur_out["maskmem_features"]
        return {
            "maskmem_features": mmf.to(torch.bfloat16) if mmf is not None else None,
            "maskmem_pos_enc": cur_out["maskmem_pos_enc"],
            "pred_masks": cur_out["pred_masks"],
            "obj_ptr": cur_out["obj_ptr"],
            "object_score_logits": cur_out["object_score_logits"],
        }

    def _decode(self, cur_out: dict) -> tuple[np.ndarray, np.ndarray]:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        logits = cur_out["pred_masks_high_res"].float()
        logits_rs = F.interpolate(logits, size=(self.H, self.W), mode="bilinear", align_corners=False)[:, 0]
        masks = (logits_rs > 0.0).detach().cpu().numpy()
        scores = torch.sigmoid(cur_out["object_score_logits"].float()).squeeze(-1).detach().cpu().numpy()
        return masks, scores.astype(np.float64)

    def initialize(
        self,
        img_rgb: np.ndarray,
        kpts: np.ndarray,
        fg_mask: Optional[np.ndarray] = None,
        pre_encoded: Optional[tuple] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        import torch  # type: ignore

        self.H, self.W = img_rgb.shape[:2]
        self.out_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        self.frame_idx = 0
        k = kpts.shape[0]
        sx = float(self.pred.image_size) / float(self.W)
        sy = float(self.pred.image_size) / float(self.H)

        # Build 100% camera-orientation-agnostic negative prompts so each rigid part mask stays compact:
        #   - Fingertips exclude sibling fingertip, palm/wrist, and outer air;
        #   - Palm/wrist (if K>=3) excludes both fingertips and upper forearm beyond wrist.
        extra_neg: list[list[np.ndarray]] = [[] for _ in range(k)]
        if k >= 2:
            mid = 0.5 * (kpts[0] + kpts[1])
            d0 = kpts[0] - mid
            d1 = kpts[1] - mid
            extra_neg[0].append(np.clip(kpts[0] + 1.2 * d0, [2.0, 2.0], [self.W - 3.0, self.H - 3.0]))
            extra_neg[1].append(np.clip(kpts[1] + 1.2 * d1, [2.0, 2.0], [self.W - 3.0, self.H - 3.0]))
            if k >= 3:
                w_vec = kpts[2] - mid
                forearm = np.clip(kpts[2] + 1.35 * w_vec, [2.0, 2.0], [self.W - 3.0, self.H - 3.0])
                extra_neg[2].append(forearm)
            elif fg_mask is not None and int(np.count_nonzero(fg_mask)) >= 20:
                ys, xs = np.nonzero(fg_mask)
                arm_c = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
                arm_v = arm_c - mid
                arm_n = float(np.linalg.norm(arm_v))
                if arm_n > 5.0:
                    span = max(float(np.linalg.norm(kpts[1] - kpts[0])), 18.0)
                    palm_neg = np.clip(mid + (1.15 * span / arm_n) * arm_v, [2.0, 2.0], [self.W - 3.0, self.H - 3.0])
                    extra_neg[0].append(palm_neg)
                    extra_neg[1].append(palm_neg)

        def _run_init(neg_lists: list[list[np.ndarray]], vf_in, vpe_in, fs_in):
            max_pts = max(1 + (k - 1) + len(neg_lists[i]) for i in range(k))
            coords_list, labels_list = [], []
            for i in range(k):
                pts = [[float(kpts[i, 0]) * sx, float(kpts[i, 1]) * sy]]
                lbs = [1]
                for j in range(k):
                    if j != i:
                        pts.append([float(kpts[j, 0]) * sx, float(kpts[j, 1]) * sy])
                        lbs.append(0)
                for p in neg_lists[i]:
                    pts.append([float(p[0]) * sx, float(p[1]) * sy])
                    lbs.append(0)
                while len(pts) < max_pts:
                    pts.append([0.0, 0.0])
                    lbs.append(-1)
                coords_list.append(pts)
                labels_list.append(lbs)

            pt_in = {
                "point_coords": torch.tensor(coords_list, dtype=torch.float32, device=self.device),
                "point_labels": torch.tensor(labels_list, dtype=torch.int32, device=self.device),
            }
            self.out_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            with torch.inference_mode(), torch.autocast(self.device if self.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
                return self.pred.track_step(
                    frame_idx=0,
                    is_init_cond_frame=True,
                    current_vision_feats=vf_in,
                    current_vision_pos_embeds=vpe_in,
                    feat_sizes=fs_in,
                    point_inputs=pt_in,
                    mask_inputs=None,
                    output_dict=self.out_dict,
                    num_frames=1,
                    track_in_reverse=False,
                    run_mem_encoder=True,
                )

        vf, vpe, fs = pre_encoded if pre_encoded is not None else self._encode_img(img_rgb)
        cur = _run_init(extra_neg, vf, vpe, fs)
        masks, scores = self._decode(cur)

        # Self-correct at t=0 (up to 2 lightweight mask-decoder retries, <8 ms total, 0 extra image-encoder cost):
        # 1) If a fingertip mask leaks >35% outside the moving-arm Z-wiggle foreground `fg_mask` (e.g. onto the
        #    static robot base pedestal behind the fingertip!), add a negative prompt on the leaked background blob;
        # 2) If a fingertip mask balloons >650 px^2 onto the white palm housing, add a negative prompt on its far end.
        fg_dil = (
            cv2.dilate(fg_mask.astype(np.uint8) * 255, np.ones((9, 9), np.uint8)) > 0
            if (fg_mask is not None and int(np.count_nonzero(fg_mask)) >= 20)
            else None
        )
        img_area = int(masks.shape[1] * masks.shape[2])
        max_init_tip_area = max(650, int(round(0.0045 * img_area)))
        for _ in range(2):
            reprompt = False
            for i in range(min(k, 2)):
                area_i = int(np.count_nonzero(masks[i]))
                if area_i < 10:
                    continue
                if fg_dil is not None and area_i > 120:
                    leaked = masks[i] & (~fg_dil)
                    leak_area = int(np.count_nonzero(leaked))
                    if leak_area > max(50, int(0.35 * area_i)):
                        ys_l, xs_l = np.nonzero(leaked)
                        d_l = np.hypot(xs_l - kpts[i, 0], ys_l - kpts[i, 1])
                        far_l = int(np.argmax(d_l))
                        if float(d_l[far_l]) > 16.0:
                            extra_neg[i].append(np.array([float(xs_l[far_l]), float(ys_l[far_l])], dtype=np.float64))
                            reprompt = True
                            continue
                if area_i > max_init_tip_area:
                    ys_m, xs_m = np.nonzero(masks[i])
                    d_far = np.hypot(xs_m - kpts[i, 0], ys_m - kpts[i, 1])
                    far_idx = int(np.argmax(d_far))
                    extra_neg[i].append(np.array([float(xs_m[far_idx]), float(ys_m[far_idx])], dtype=np.float64))
                    reprompt = True
            if not reprompt:
                break
            cur = _run_init(extra_neg, vf, vpe, fs)
            masks, scores = self._decode(cur)

        self.out_dict["cond_frame_outputs"][0] = self._compact(cur)
        self.frame_idx = 1
        return masks, scores

    def step(self, img_rgb: np.ndarray, pre_encoded: Optional[tuple] = None) -> tuple[tuple[np.ndarray, np.ndarray], int]:
        import torch  # type: ignore

        vf, vpe, fs = pre_encoded if pre_encoded is not None else self._encode_img(img_rgb)
        with torch.inference_mode(), torch.autocast(self.device if self.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            cur = self.pred.track_step(
                frame_idx=self.frame_idx,
                is_init_cond_frame=False,
                current_vision_feats=vf,
                current_vision_pos_embeds=vpe,
                feat_sizes=fs,
                point_inputs=None,
                mask_inputs=None,
                output_dict=self.out_dict,
                num_frames=self.frame_idx + 1,
                track_in_reverse=False,
                run_mem_encoder=True,
            )
        self.out_dict["non_cond_frame_outputs"][self.frame_idx] = self._compact(cur)
        if len(self.out_dict["non_cond_frame_outputs"]) > self.max_mem_frames:
            oldest = min(self.out_dict["non_cond_frame_outputs"].keys())
            del self.out_dict["non_cond_frame_outputs"][oldest]
        cur_idx = self.frame_idx
        self.frame_idx += 1
        return self._decode(cur), cur_idx

    def encode_frame(self, img_rgb: np.ndarray):
        """Encode current RGB frame ONCE through Hiera-Large (reused by Pass-1 tracking and optional Pass-2 guidance)."""
        return self._encode_img(img_rgb)

    def run_track_step(
        self,
        vf,
        vpe,
        fs,
        point_inputs: Optional[dict] = None,
        run_mem_encoder: bool = False,
    ) -> dict:
        """Run one memory-conditioned SAM 2.1 decoder pass without mutating temporal memory."""
        import torch  # type: ignore

        with torch.inference_mode(), torch.autocast(self.device if self.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            return self.pred.track_step(
                frame_idx=self.frame_idx,
                is_init_cond_frame=False,
                current_vision_feats=vf,
                current_vision_pos_embeds=vpe,
                feat_sizes=fs,
                point_inputs=point_inputs,
                mask_inputs=None,
                output_dict=self.out_dict,
                num_frames=self.frame_idx + 1,
                track_in_reverse=False,
                run_mem_encoder=run_mem_encoder,
            )

    def build_point_inputs(
        self,
        pos_pts: dict[int, np.ndarray],
        neg_lists: dict[int, list[np.ndarray]],
    ) -> dict:
        """Build batched SAM 2.1 point prompt tensors for selective action-guided object re-prompting."""
        import torch  # type: ignore

        sx = float(self.pred.image_size) / float(self.W)
        sy = float(self.pred.image_size) / float(self.H)
        max_pts = max(
            1,
            max((1 + len(neg_lists.get(i, [])) if i in pos_pts else 1) for i in range(self.num_objs)),
        )
        coords_list, labels_list = [], []
        for i in range(self.num_objs):
            pts: list[list[float]] = []
            lbs: list[int] = []
            if i in pos_pts:
                p = pos_pts[i]
                pts.append([float(p[0]) * sx, float(p[1]) * sy])
                lbs.append(1)
                for np_pt in neg_lists.get(i, []):
                    pts.append([float(np_pt[0]) * sx, float(np_pt[1]) * sy])
                    lbs.append(0)
            while len(pts) < max_pts:
                pts.append([0.0, 0.0])
                lbs.append(-1)
            coords_list.append(pts)
            labels_list.append(lbs)
        return {
            "point_coords": torch.tensor(coords_list, dtype=torch.float32, device=self.device),
            "point_labels": torch.tensor(labels_list, dtype=torch.int32, device=self.device),
        }

    def commit_guided_output(
        self,
        vf,
        fs,
        cur_base: dict,
        cur_guided: Optional[dict],
        recovered_ids: list[int],
        suppressed_ids: list[int],
    ) -> int:
        """Splice Pass-1 healthy masks + Pass-2 recovered masks, suppress occluded/bled slices cleanly,
        and encode temporal memory ONCE so bad masks never poison SAM 2.1's memory bank."""
        import torch  # type: ignore

        cur_idx = self.frame_idx
        self.frame_idx += 1
        if len(suppressed_ids) >= self.num_objs:
            # Every landmark is currently occluded/unreliable: keep memory untouched.
            return cur_idx

        pred_masks = cur_base["pred_masks"].clone()
        high_res = cur_base["pred_masks_high_res"].clone()
        obj_ptr = cur_base["obj_ptr"].clone()
        obj_score = cur_base["object_score_logits"].clone()

        if cur_guided is not None:
            for i in recovered_ids:
                pred_masks[i] = cur_guided["pred_masks"][i]
                high_res[i] = cur_guided["pred_masks_high_res"][i]
                obj_ptr[i] = cur_guided["obj_ptr"][i]
                obj_score[i] = cur_guided["object_score_logits"][i]

        no_ptr = getattr(self.pred, "no_obj_ptr", None)
        for i in suppressed_ids:
            pred_masks[i].fill_(-10.0)
            high_res[i].fill_(-10.0)
            obj_score[i].fill_(-10.0)
            if no_ptr is not None:
                obj_ptr[i:i + 1] = no_ptr.to(device=obj_ptr.device, dtype=obj_ptr.dtype)

        cur_final = {
            "pred_masks": pred_masks,
            "pred_masks_high_res": high_res,
            "obj_ptr": obj_ptr,
            "object_score_logits": obj_score,
        }
        with torch.inference_mode(), torch.autocast(self.device if self.device.startswith("cuda") else "cpu", dtype=torch.bfloat16):
            self.pred._encode_memory_in_output(
                current_vision_feats=vf,
                feat_sizes=fs,
                point_inputs=None,
                run_mem_encoder=True,
                high_res_masks=high_res,
                object_score_logits=obj_score,
                current_out=cur_final,
            )

        self.out_dict["non_cond_frame_outputs"][cur_idx] = self._compact(cur_final)
        if len(self.out_dict["non_cond_frame_outputs"]) > self.max_mem_frames:
            oldest = min(self.out_dict["non_cond_frame_outputs"].keys())
            del self.out_dict["non_cond_frame_outputs"][oldest]
        return cur_idx

    def discard_memory_frame(self, frame_idx: int) -> None:
        """Evict a corrupted/bleeding frame from temporal memory so SAM 2.1 never locks onto a background object."""
        self.out_dict["non_cond_frame_outputs"].pop(frame_idx, None)


class SAM2HandMaskTracker(BaseMultiViewTracker):
    """100% Training-Free, Zero-Calibration Online Action-Guided Multi-Part Gripper Mask Tracker (Meta SAM 2.1).

    Combines SAM 2.1 Hiera-Large temporal mask propagation with zero-calibration kinematic action guidance:
      - Segments each self-discovered rigid hand part (`p_L`, `p_R`, and optional `p_W` wrist handle)
        at t=0 in both uncalibrated RGB cameras;
      - Propagates exact first-order 2D predictions `u_pred = u_prev + J_tcp @ (dp + (R - I) r_i)` for
        all K parts (including 6-DoF rotations and gripper open/close strokes!) using ONLY the probed
        4x3 translation Jacobian `J_tcp` and executed proprioceptive deltas (zero calibration, zero URDF);
      - Selects mask components consistent with `u_pred`, catches static-background latches and mask bleed
        before memory corruption, and selectively re-prompts ONLY drifted/occluded parts inside SAM 2.1's
        memory-conditioned decoder (reusing the same Hiera-Large image features with ~4 ms overhead).
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str = "cuda",
        score_thresh: float = 0.62,
        min_area_frac: float = 0.14,
        max_mem_frames: int = 16,
        predictor=None,
        action_guided: bool = True,
        rigid_3pt_guard: bool = True,
    ):
        self.checkpoint = checkpoint or os.environ.get("SAM2_CHECKPOINT", "weights/sam2.1_hiera_large.pt")
        self.model_cfg = model_cfg
        self.device = device
        self.score_thresh = float(score_thresh)
        self.min_area_frac = float(min_area_frac)
        self.max_mem_frames = int(max_mem_frames)
        self.action_guided = bool(action_guided)
        self.rigid_3pt_guard = bool(rigid_3pt_guard)
        self._pred = predictor
        self._stream1: Optional[_SingleViewSAM2Stream] = None
        self._stream2: Optional[_SingleViewSAM2Stream] = None
        self._dual_pin_buf = None
        self._dual_mean = None
        self._dual_std = None
        self._use_batch_compile_enc = os.environ.get("WIGGLE_SAM2_BATCH_COMPILE_ENC", "0").strip() in ("1", "true", "True")
        self._use_batch_track = os.environ.get("WIGGLE_SAM2_BATCH_TRACK", "0").strip() in ("1", "true", "True")
        self._use_cudagraph_enc = os.environ.get("WIGGLE_SAM2_CUDAGRAPH_ENC", "0").strip() in ("1", "true", "True")
        self._dual_out_dict: Optional[dict[str, dict]] = None
        self._dual_frame_idx: int = 0
        self._dual_H1: int = 512
        self._dual_W1: int = 512
        self._dual_H2: int = 512
        self._dual_W2: int = 512
        self._n_kpts: int = 2
        self._init_pts1: Optional[np.ndarray] = None
        self._init_pts2: Optional[np.ndarray] = None
        self._init_areas1: Optional[np.ndarray] = None
        self._init_areas2: Optional[np.ndarray] = None
        self._max_pair1: Optional[np.ndarray] = None
        self._max_pair2: Optional[np.ndarray] = None
        self._last_img1: Optional[np.ndarray] = None
        self._last_img2: Optional[np.ndarray] = None
        self._last_pts1: Optional[np.ndarray] = None
        self._last_pts2: Optional[np.ndarray] = None
        self._last_vis1: Optional[np.ndarray] = None
        self._last_vis2: Optional[np.ndarray] = None
        self.last_masks1: Optional[np.ndarray] = None
        self.last_masks2: Optional[np.ndarray] = None
        # Zero-calibration action-guided 3D rigid-hand kinematic state
        self._last_J_tcp: Optional[np.ndarray] = None        # (4, 3)
        self._lever_3d: Optional[np.ndarray] = None          # (K, 3) relative to TCP
        self._init_lever_norms: Optional[np.ndarray] = None  # (K,)
        self._jaw_axis_3d: Optional[np.ndarray] = None       # (3,) unit vector L -> R
        self._last_grip_w_m: Optional[float] = None
        self._kin_pts1: Optional[np.ndarray] = None          # (K, 2) continuous anchor even through occlusion
        self._kin_pts2: Optional[np.ndarray] = None          # (K, 2)
        self._pending_pred1: Optional[np.ndarray] = None     # (K, 2)
        self._pending_pred2: Optional[np.ndarray] = None     # (K, 2)
        self._pending_du1: Optional[np.ndarray] = None       # (K, 2)
        self._pending_du2: Optional[np.ndarray] = None       # (K, 2)
        self._pending_rot_rad: float = 0.0
        self._rigid_tcp_px: Optional[np.ndarray] = None      # (4,) consensus fingertip TCP [u1,v1,u2,v2]
        self._rigid_tcp_vis: Optional[np.ndarray] = None     # (4,) consensus visibility
        self._view_scale: np.ndarray = np.ones(2, dtype=np.float64)  # live per-view perspective scale vs _last_J_tcp
        self._init_dw_norm: Optional[np.ndarray] = None      # (2,) initial ||u_W - u_tcp|| per view at t=0
        # Telemetry counters for clean A/B diagnostics
        self.guided_reprompt_count: int = 0
        self.guided_recovered_count: int = 0
        self.guided_rejected_count: int = 0
        self.rigid_collapse_blocked_count: int = 0
        self.cross_view_audit_fixes: int = 0

    @staticmethod
    def load_shared_predictor(
        checkpoint: Optional[str] = None,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str = "cuda",
    ):
        """Load one SAM 2.1 predictor once per worker process and reuse across episodes with zero state bleed."""
        import torch  # type: ignore
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        ckpt = checkpoint or os.environ.get("SAM2_CHECKPOINT", "weights/sam2.1_hiera_large.pt")
        dev = device if torch.cuda.is_available() else "cpu"
        pred = build_sam2_video_predictor(model_cfg, ckpt, device=dev)
        pred.eval()
        if os.environ.get("WIGGLE_SAM2_BF16_CACHE", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_bf16_weight_cache(pred)
        if os.environ.get("WIGGLE_SAM2_CUDNN_SDPA", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_cudnn_sdpa(pred)
        if os.environ.get("WIGGLE_SAM2_COMPILE_MEM_ENC", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_compiled_mem_encoder(pred, target_b=6)
        if os.environ.get("WIGGLE_SAM2_FAST_MEM_ATTN", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_fast_mem_attn(pred)
        return pred

    def release_streams(self) -> None:
        """Free per-episode GPU memory buffers while keeping shared predictor weights intact."""
        self._stream1 = None
        self._stream2 = None
        self._dual_out_dict = None
        self._dual_frame_idx = 0
        self.last_masks1 = None
        self.last_masks2 = None
        self._last_img1 = None
        self._last_img2 = None

    def _ensure_model(self) -> None:
        if self._pred is not None:
            if os.environ.get("WIGGLE_SAM2_BF16_CACHE", "0").strip() in ("1", "true", "True") and str(self.device).startswith("cuda"):
                _install_sam2_bf16_weight_cache(self._pred)
            if os.environ.get("WIGGLE_SAM2_CUDNN_SDPA", "0").strip() in ("1", "true", "True") and str(self.device).startswith("cuda"):
                _install_sam2_cudnn_sdpa(self._pred)
            if os.environ.get("WIGGLE_SAM2_COMPILE_MEM_ENC", "0").strip() in ("1", "true", "True") and str(self.device).startswith("cuda"):
                _install_sam2_compiled_mem_encoder(self._pred, target_b=6)
            if os.environ.get("WIGGLE_SAM2_FAST_MEM_ATTN", "0").strip() in ("1", "true", "True") and str(self.device).startswith("cuda"):
                _install_sam2_fast_mem_attn(self._pred)
            return
        import torch  # type: ignore
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        dev = self.device if torch.cuda.is_available() else "cpu"
        self.device = dev
        self._pred = build_sam2_video_predictor(self.model_cfg, self.checkpoint, device=dev)
        self._pred.eval()
        if os.environ.get("WIGGLE_SAM2_BF16_CACHE", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_bf16_weight_cache(self._pred)
        if os.environ.get("WIGGLE_SAM2_CUDNN_SDPA", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_cudnn_sdpa(self._pred)
        if os.environ.get("WIGGLE_SAM2_COMPILE_MEM_ENC", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_compiled_mem_encoder(self._pred, target_b=6)
        if os.environ.get("WIGGLE_SAM2_FAST_MEM_ATTN", "0").strip() in ("1", "true", "True") and str(dev).startswith("cuda"):
            _install_sam2_fast_mem_attn(self._pred)

    @staticmethod
    def _largest_mask_centroid(mask: np.ndarray) -> tuple[Optional[np.ndarray], int]:
        area = int(np.count_nonzero(mask))
        if area < 8:
            return None, 0
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num <= 1:
            return None, 0
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        best_area = int(stats[best, cv2.CC_STAT_AREA])
        return np.array([float(centroids[best, 0]), float(centroids[best, 1])], dtype=np.float64), best_area

    @staticmethod
    def _select_mask_centroid(
        mask: np.ndarray,
        pred_pt: Optional[np.ndarray] = None,
        max_area: Optional[int] = None,
        search_tol: float = 36.0,
    ) -> tuple[Optional[np.ndarray], int]:
        """Select connected-component centroid, preferring clean components near `pred_pt` when action-guided."""
        if pred_pt is None:
            return SAM2HandMaskTracker._largest_mask_centroid(mask)
        area_total = int(np.count_nonzero(mask))
        if area_total < 8:
            return None, 0
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        if num <= 1:
            return None, 0
        if num == 2:
            c = np.array([float(centroids[1, 0]), float(centroids[1, 1])], dtype=np.float64)
            return c, int(stats[1, cv2.CC_STAT_AREA])

        best_near_idx = -1
        best_near_score = -1.0
        max_r = max(44.0, 1.35 * float(search_tol))
        for cid in range(1, num):
            ar = int(stats[cid, cv2.CC_STAT_AREA])
            if ar < 10:
                continue
            c = np.array([float(centroids[cid, 0]), float(centroids[cid, 1])], dtype=np.float64)
            dist = float(np.linalg.norm(c - pred_pt))
            if dist <= max_r and (max_area is None or ar <= max_area):
                sc = float(ar) / (1.0 + (dist / 14.0) ** 2)
                if sc > best_near_score:
                    best_near_score = sc
                    best_near_idx = cid
        if best_near_idx >= 1:
            c = np.array([float(centroids[best_near_idx, 0]), float(centroids[best_near_idx, 1])], dtype=np.float64)
            return c, int(stats[best_near_idx, cv2.CC_STAT_AREA])

        # No clean component near pred_pt: return largest component so Pass-2 can place a negative prompt on it!
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return np.array([float(centroids[best, 0]), float(centroids[best, 1])], dtype=np.float64), int(stats[best, cv2.CC_STAT_AREA])

    @staticmethod
    def _motion_snap_point(
        pred_pt: np.ndarray,
        prev_img: Optional[np.ndarray],
        curr_img: np.ndarray,
        du_pred: Optional[np.ndarray],
    ) -> np.ndarray:
        """Snap a kinematic prediction `pred_pt` gently onto the nearest moving foreground pixel
        within a tight local disk using RGB frame diff `|I_t - I_{t-1}|`, preventing positive prompts
        from landing on static background pixels beside a thin fingertip."""
        h, w = curr_img.shape[:2]
        px = float(np.clip(pred_pt[0], 3.0, w - 4.0))
        py = float(np.clip(pred_pt[1], 3.0, h - 4.0))
        clamped = np.array([px, py], dtype=np.float64)
        if prev_img is None or du_pred is None:
            return clamped
        move_mag = float(np.linalg.norm(du_pred))
        if move_mag < 3.5:
            return clamped

        rad = int(np.clip(round(max(10.0, 0.45 * move_mag)), 10, 18))
        x0 = max(0, int(round(px)) - rad)
        x1 = min(w, int(round(px)) + rad + 1)
        y0 = max(0, int(round(py)) - rad)
        y1 = min(h, int(round(py)) + rad + 1)
        if x1 - x0 < 5 or y1 - y0 < 5:
            return clamped

        diff = np.linalg.norm(
            curr_img[y0:y1, x0:x1].astype(np.float32) - prev_img[y0:y1, x0:x1].astype(np.float32),
            axis=2,
        )
        dmax = float(diff.max())
        if dmax < 14.0:
            return clamped

        yy, xx = np.mgrid[y0:y1, x0:x1]
        dist_sq = (xx - px) ** 2 + (yy - py) ** 2
        thr = max(14.0, 0.30 * dmax)
        sel = (diff >= thr) & (dist_sq <= float(rad * rad))
        if int(np.count_nonzero(sel)) < 6:
            return clamped

        # Proximity-weighted centroid (sigma=6px) locks onto the nearest moving finger pad without jumping to upper arm
        weights = diff[sel].astype(np.float64) * np.exp(-0.5 * dist_sq[sel].astype(np.float64) / 36.0)
        wsum = float(np.sum(weights))
        if wsum <= 1e-8:
            return clamped
        sx = float(np.sum(xx[sel].astype(np.float64) * weights) / wsum)
        sy = float(np.sum(yy[sel].astype(np.float64) * weights) / wsum)
        return np.array([float(np.clip(sx, 3.0, w - 4.0)), float(np.clip(sy, 3.0, h - 4.0))], dtype=np.float64)

    @staticmethod
    def _rot_from_delta(delta_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Parse (dp_3, R_3x3, rot_rad) from a 3-DoF, 4-DoF (yaw), or 6-DoF (rotvec) Cartesian delta."""
        d = np.asarray(delta_x, dtype=np.float64).ravel()
        dp = d[:3].copy() if d.size >= 3 else np.zeros(3, dtype=np.float64)
        if d.size >= 6:
            rv = d[3:6].copy()
        elif d.size == 4:
            rv = np.array([0.0, 0.0, float(d[3])], dtype=np.float64)
        else:
            rv = np.zeros(3, dtype=np.float64)
        ang = float(np.linalg.norm(rv))
        if ang < 1e-6:
            return dp, np.eye(3, dtype=np.float64), 0.0
        # Exact Rodrigues formula (zero external overhead, matches scipy Rotation.from_rotvec)
        k = rv / ang
        K_mat = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            dtype=np.float64,
        )
        R = np.eye(3, dtype=np.float64) + np.sin(ang) * K_mat + (1.0 - np.cos(ang)) * (K_mat @ K_mat)
        return dp, R, ang

    def _init_or_refresh_levers(
        self,
        J_tcp: np.ndarray,
        pts1: np.ndarray,
        pts2: np.ndarray,
        vis1: np.ndarray,
        vis2: np.ndarray,
        gripper_width_m: Optional[float] = None,
        ema: bool = False,
    ) -> None:
        """Estimate or strictly rigid-guarded EMA-refresh 3D hand lever arms `r_i = J_tcp^+ (u_i - u_tcp)`."""
        k = self._n_kpts
        if k < 2:
            return
        if not (bool(np.all(vis1 >= 0.35)) and bool(np.all(vis2 >= 0.35))):
            return
        u_tcp = np.concatenate([0.5 * (pts1[0] + pts1[1]), 0.5 * (pts2[0] + pts2[1])])
        levers = np.zeros((k, 3), dtype=np.float64)
        for i in range(k):
            u_i = np.concatenate([pts1[i], pts2[i]])
            du_i = u_i - u_tcp
            if self.rigid_3pt_guard and i >= 2:
                # Strict cross-view SVD epipolar check on W-to-TCP vector before touching rigid levers
                epi_w = epipolar_consistency_check(
                    J_tcp, du_i, tau_epi=(0.14 if ema else 0.32), min_disp_pixels=6.0, min_abs_epi_px=(8.0 if ema else 16.0)
                )
                if not epi_w.is_consistent:
                    return
            r_i = np.linalg.lstsq(J_tcp, du_i, rcond=None)[0]
            rn = float(np.linalg.norm(r_i))
            max_r = 0.12 if i < 2 else 0.22
            if rn > max_r or (i >= 2 and rn < 0.018):
                return
            levers[i] = r_i

        # Enforce exact parallel-jaw symmetry r_L = -r_R
        lr_cand = levers[1] - levers[0]
        levers[0] = -0.5 * lr_cand
        levers[1] = +0.5 * lr_cand

        if (not ema) or self._lever_3d is None or self._init_lever_norms is None:
            self._lever_3d = levers
            self._init_lever_norms = np.linalg.norm(levers, axis=1)
        elif self.rigid_3pt_guard:
            # Strict rigid-body invariants: NEVER allow slow single-view drift to flatten or invert r_W!
            new_norms = np.linalg.norm(levers, axis=1)
            for i in range(k):
                n0 = float(self._init_lever_norms[i])
                if i >= 2 and n0 > 0.015:
                    if not (0.80 * n0 <= float(new_norms[i]) <= 1.20 * n0):
                        return
                    r_old = self._lever_3d[i]
                    ro_n = float(np.linalg.norm(r_old))
                    if ro_n > 1e-6 and float(new_norms[i]) > 1e-6:
                        cos_sim = float(np.dot(r_old, levers[i]) / (ro_n * float(new_norms[i])))
                        if cos_sim < 0.965:  # > ~15 deg deviation from rotation-propagated rigid wrist!
                            return
                elif i < 2 and n0 > 0.015 and self._last_grip_w_m is None:
                    if not (0.65 * n0 <= float(new_norms[i]) <= 1.35 * n0):
                        return
            # Very gentle 5% drift correction + re-project onto exact calibrated physical rigid lengths!
            blended = 0.95 * self._lever_3d + 0.05 * levers
            for i in range(2, k):
                n0 = float(self._init_lever_norms[i])
                bn = float(np.linalg.norm(blended[i]))
                if n0 > 0.015 and bn > 1e-6:
                    blended[i] = blended[i] * (n0 / bn)
            lr_b = blended[1] - blended[0]
            lr_bn = float(np.linalg.norm(lr_b))
            if lr_bn > 1e-6:
                half_w = 0.5 * float(np.clip(self._last_grip_w_m, 0.004, 0.30)) if self._last_grip_w_m is not None else 0.5 * lr_bn
                ja = lr_b / lr_bn
                blended[0] = -half_w * ja
                blended[1] = +half_w * ja
            self._lever_3d = blended
        else:
            # Legacy v9.6/v9.7 behavior when rigid_3pt_guard=False
            new_norms = np.linalg.norm(levers, axis=1)
            for i in range(k):
                n0 = float(self._init_lever_norms[i])
                if n0 > 0.015 and not (0.65 * n0 <= float(new_norms[i]) <= 1.35 * n0):
                    return
            self._lever_3d = 0.85 * self._lever_3d + 0.15 * levers

        lr_vec = self._lever_3d[1] - self._lever_3d[0]
        lr_norm = float(np.linalg.norm(lr_vec))
        if lr_norm >= 0.018:
            self._jaw_axis_3d = lr_vec / lr_norm
        if gripper_width_m is not None:
            self._last_grip_w_m = float(gripper_width_m)
        elif self._last_grip_w_m is None and lr_norm >= 0.012:
            self._last_grip_w_m = lr_norm

    def _scaled_lever_offset(self, J_tcp: np.ndarray, lever_3d: np.ndarray) -> np.ndarray:
        """Project 3D hand lever arm through `J_tcp` with live per-view perspective scale compensation."""
        off4 = (J_tcp @ lever_3d).astype(np.float64)
        if self.rigid_3pt_guard:
            off4[0:2] *= float(self._view_scale[0])
            off4[2:4] *= float(self._view_scale[1])
        return off4

    def _current_area_scale(self, view_idx: int) -> float:
        """Return perspective area magnification factor (>= 1.0) relative to t=0 for view `view_idx`."""
        if (
            (not self.rigid_3pt_guard)
            or self._init_dw_norm is None
            or self._last_J_tcp is None
            or self._lever_3d is None
            or self._n_kpts < 3
        ):
            return 1.0
        n0 = float(self._init_dw_norm[view_idx])
        if n0 < 8.0:
            return 1.0
        sl = slice(0, 2) if view_idx == 0 else slice(2, 4)
        n_now = float(np.linalg.norm(self._scaled_lever_offset(self._last_J_tcp, self._lever_3d[2])[sl]))
        lin = float(np.clip(n_now / n0, 1.0, 1.85))
        return lin * lin

    def sync_kinematics(
        self,
        J: Optional[np.ndarray],
        gripper_width_m: Optional[float] = None,
    ) -> None:
        """Sync live probed Jacobian & jaw opening so 3D lever arms `(r_L, r_R, r_W)` are ready at t=0."""
        if (not self.action_guided) or J is None:
            return
        try:
            J_tcp = extract_tcp_jacobian_4x3(J)
        except Exception:
            return
        if float(np.linalg.cond(J_tcp)) >= 500.0:
            return
        self._last_J_tcp = J_tcp.copy()
        self._view_scale = np.ones(2, dtype=np.float64)
        if gripper_width_m is not None:
            self._last_grip_w_m = float(gripper_width_m)
        if (
            self._lever_3d is None
            and self._last_pts1 is not None
            and self._last_pts2 is not None
            and self._last_vis1 is not None
            and self._last_vis2 is not None
        ):
            self._init_or_refresh_levers(
                J_tcp,
                self._last_pts1,
                self._last_pts2,
                self._last_vis1,
                self._last_vis2,
                gripper_width_m=gripper_width_m,
                ema=False,
            )

    def set_action_hint(
        self,
        J: Optional[np.ndarray] = None,
        delta_x: Optional[np.ndarray] = None,
        gripper_width_m: Optional[float] = None,
    ) -> None:
        """Propagate exact first-order 2D predictions `(u_pred1, u_pred2)` for `L, R, W` from the
        robot's executed action (`delta_x`, live `J`, and/or `gripper_width_m`) before the next `update()`."""
        if not self.action_guided:
            return
        if J is not None:
            try:
                J_cand = extract_tcp_jacobian_4x3(J)
                if float(np.linalg.cond(J_cand)) < 500.0:
                    self._last_J_tcp = J_cand.copy()
            except Exception:
                pass
        if self._last_J_tcp is None or self._last_pts1 is None or self._last_pts2 is None:
            return
        assert self._last_vis1 is not None and self._last_vis2 is not None
        assert self._kin_pts1 is not None and self._kin_pts2 is not None
        J_tcp = self._last_J_tcp
        k = self._n_kpts

        if self._lever_3d is None:
            self._init_or_refresh_levers(
                J_tcp,
                self._last_pts1,
                self._last_pts2,
                self._last_vis1,
                self._last_vis2,
                gripper_width_m=gripper_width_m,
                ema=False,
            )

        # Base positions: continue chaining if multiple action hints arrived before update(), else live/kinematic anchor
        if self._pending_pred1 is not None and self._pending_pred2 is not None:
            base1 = self._pending_pred1.copy()
            base2 = self._pending_pred2.copy()
            prev_du1 = self._pending_du1.copy() if self._pending_du1 is not None else np.zeros((k, 2))
            prev_du2 = self._pending_du2.copy() if self._pending_du2 is not None else np.zeros((k, 2))
            vis_mask1 = np.ones(k, dtype=bool)
            vis_mask2 = np.ones(k, dtype=bool)
        else:
            base1 = np.where(self._last_vis1[:, None] >= 0.25, self._last_pts1, self._kin_pts1).copy()
            base2 = np.where(self._last_vis2[:, None] >= 0.25, self._last_pts2, self._kin_pts2).copy()
            prev_du1 = np.zeros((k, 2), dtype=np.float64)
            prev_du2 = np.zeros((k, 2), dtype=np.float64)
            vis_mask1 = self._last_vis1 >= 0.25
            vis_mask2 = self._last_vis2 >= 0.25

        # Estimate drift-free live rigid TCP anchor from all currently visible landmarks (e.g. W anchors occluded L/R!)
        tcp1_anchor: Optional[np.ndarray] = None
        tcp2_anchor: Optional[np.ndarray] = None
        if self._lever_3d is not None:
            est1, w1_l = [], []
            est2, w2_l = [], []
            for j in range(k):
                off4 = self._scaled_lever_offset(J_tcp, self._lever_3d[j])
                if vis_mask1[j]:
                    est1.append(base1[j] - off4[0:2])
                    w1_l.append(float(max(self._last_vis1[j], 0.25)))
                if vis_mask2[j]:
                    est2.append(base2[j] - off4[2:4])
                    w2_l.append(float(max(self._last_vis2[j], 0.25)))
            if est1:
                tcp1_anchor = np.average(np.asarray(est1), axis=0, weights=np.asarray(w1_l))
            if est2:
                tcp2_anchor = np.average(np.asarray(est2), axis=0, weights=np.asarray(w2_l))

        pred1 = base1.copy()
        pred2 = base2.copy()
        step_du1 = np.zeros((k, 2), dtype=np.float64)
        step_du2 = np.zeros((k, 2), dtype=np.float64)

        if delta_x is not None:
            dp, R, rot_ang = self._rot_from_delta(delta_x)
            self._pending_rot_rad += rot_ang
            levers_old = self._lever_3d.copy() if self._lever_3d is not None else None
            if self._lever_3d is not None and rot_ang > 1e-6:
                self._lever_3d = (R @ self._lever_3d.T).T
                if self._jaw_axis_3d is not None:
                    ja = R @ self._jaw_axis_3d
                    self._jaw_axis_3d = ja / (float(np.linalg.norm(ja)) + 1e-9)

            du_tcp4 = self._scaled_lever_offset(J_tcp, dp)
            for i in range(k):
                if levers_old is not None and self._lever_3d is not None:
                    dr_i = self._lever_3d[i] - levers_old[i]
                    du4 = self._scaled_lever_offset(J_tcp, dp + dr_i)
                    off4_new = self._scaled_lever_offset(J_tcp, self._lever_3d[i])
                    if vis_mask1[i]:
                        pred1[i] = base1[i] + du4[0:2]
                    elif tcp1_anchor is not None:
                        pred1[i] = tcp1_anchor + du_tcp4[0:2] + off4_new[0:2]
                    else:
                        pred1[i] = base1[i] + du4[0:2]

                    if vis_mask2[i]:
                        pred2[i] = base2[i] + du4[2:4]
                    elif tcp2_anchor is not None:
                        pred2[i] = tcp2_anchor + du_tcp4[2:4] + off4_new[2:4]
                    else:
                        pred2[i] = base2[i] + du4[2:4]
                    step_du1[i] = pred1[i] - base1[i]
                    step_du2[i] = pred2[i] - base2[i]
                else:
                    pred1[i] = base1[i] + du_tcp4[0:2]
                    pred2[i] = base2[i] + du_tcp4[2:4]
                    step_du1[i] = du_tcp4[0:2]
                    step_du2[i] = du_tcp4[2:4]

        if gripper_width_m is not None and k >= 2 and self._lever_3d is not None and self._jaw_axis_3d is not None:
            g_new = float(np.clip(gripper_width_m, 0.004, 0.30))
            half_new = 0.5 * g_new
            rL_old = self._lever_3d[0].copy()
            rR_old = self._lever_3d[1].copy()
            rL_new = -half_new * self._jaw_axis_3d
            rR_new = +half_new * self._jaw_axis_3d
            duL4 = self._scaled_lever_offset(J_tcp, rL_new - rL_old)
            duR4 = self._scaled_lever_offset(J_tcp, rR_new - rR_old)
            self._lever_3d[0] = rL_new
            self._lever_3d[1] = rR_new
            self._last_grip_w_m = float(gripper_width_m)

            # Anchor fingertips symmetrically around live/predicted TCP when jaw opens or closes
            dp_now = delta_x[:3] if (delta_x is not None and len(delta_x) >= 3) else np.zeros(3)
            du_dp_now = self._scaled_lever_offset(J_tcp, dp_now)
            offL_now = self._scaled_lever_offset(J_tcp, rL_new)
            offR_now = self._scaled_lever_offset(J_tcp, rR_new)
            if tcp1_anchor is not None:
                tcp1_now = tcp1_anchor + du_dp_now[0:2]
                pred1[0] = tcp1_now + offL_now[0:2]
                pred1[1] = tcp1_now + offR_now[0:2]
            else:
                pred1[0] += duL4[0:2]
                pred1[1] += duR4[0:2]
            if tcp2_anchor is not None:
                tcp2_now = tcp2_anchor + du_dp_now[2:4]
                pred2[0] = tcp2_now + offL_now[2:4]
                pred2[1] = tcp2_now + offR_now[2:4]
            else:
                pred2[0] += duL4[2:4]
                pred2[1] += duR4[2:4]
            step_du1[0] = pred1[0] - base1[0]
            step_du1[1] = pred1[1] - base1[1]
            step_du2[0] = pred2[0] - base2[0]
            step_du2[1] = pred2[1] - base2[1]

        self._pending_pred1 = pred1
        self._pending_pred2 = pred2
        self._pending_du1 = prev_du1 + step_du1
        self._pending_du2 = prev_du2 + step_du2

    def _extract_view_state(
        self,
        masks: np.ndarray,
        scores: np.ndarray,
        prev_pts: np.ndarray,
        prev_vis: np.ndarray,
        init_areas: np.ndarray,
        max_pair: np.ndarray,
        init_pts: np.ndarray,
        pred_pts: Optional[np.ndarray] = None,
        du_pred: Optional[np.ndarray] = None,
        prev_img: Optional[np.ndarray] = None,
        curr_img: Optional[np.ndarray] = None,
        score_thresh_override: Optional[float] = None,
        area_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray, bool, list[Optional[np.ndarray]]]:
        k = masks.shape[0]
        pts = prev_pts.copy()
        vis = np.zeros(k, dtype=np.float64)
        raw_centroids: list[Optional[np.ndarray]] = [None] * k
        had_bleed = False
        s_thr = float(score_thresh_override if score_thresh_override is not None else self.score_thresh)
        a_scale = float(np.clip(area_scale, 1.0, 3.5))

        fdiff: Optional[np.ndarray] = None
        if prev_img is not None and curr_img is not None and du_pred is not None:
            if float(np.max(np.linalg.norm(du_pred, axis=1))) >= 7.0:
                fdiff = np.linalg.norm(
                    curr_img.astype(np.float32) - prev_img.astype(np.float32),
                    axis=2,
                )

        img_area = int(masks.shape[1] * masks.shape[2])
        large_area_thr = 0.0055 * float(img_area)
        min_max_area_floor = int(round(0.0033 * float(img_area)))
        for i in range(k):
            ia = float(init_areas[i])
            min_frac = 0.08 if (ia >= large_area_thr and float(scores[i]) >= 0.78) else self.min_area_frac
            min_area = max(20, int(round(min_frac * ia)))
            max_mult = (2.2 if (self.rigid_3pt_guard and i >= 2) else 2.6) * a_scale
            max_area = max(min_max_area_floor, int(round(max_mult * ia)))
            du_i = du_pred[i] if du_pred is not None else None
            pred_i = pred_pts[i] if pred_pts is not None else None
            du_mag = float(np.linalg.norm(du_i)) if du_i is not None else 0.0
            kin_tol = max(24.0, 15.0 + 0.50 * du_mag)

            c, area = self._select_mask_centroid(
                masks[i],
                pred_pt=pred_i,
                max_area=max_area,
                search_tol=kin_tol,
            )
            raw_centroids[i] = c

            teleported = (
                c is not None
                and float(prev_vis[i]) > 0.10
                and float(np.linalg.norm(c - prev_pts[i])) > max(45.0, 18.0 + 1.4 * du_mag)
            )
            kin_bad = False
            if pred_i is not None and c is not None:
                if float(np.linalg.norm(c - pred_i)) > kin_tol:
                    kin_bad = True
                elif du_i is not None and du_mag >= 7.0 and float(prev_vis[i]) > 0.20:
                    obs_du = c - prev_pts[i]
                    obs_mag = float(np.linalg.norm(obs_du))
                    # Static background latch: robot moved clearly, mask stayed frozen on static pixels!
                    if obs_mag < 0.22 * du_mag and fdiff is not None:
                        hh, ww = fdiff.shape
                        px, py = int(round(c[0])), int(round(c[1]))
                        patch = fdiff[max(0, py - 4):min(hh, py + 5), max(0, px - 4):min(ww, px + 5)]
                        if patch.size == 0 or float(np.median(patch)) < 8.0:
                            kin_bad = True
                    # Strong backward jump opposite to executed robot motion
                    if float(np.dot(obs_du, du_i)) < -0.35 * (du_mag ** 2):
                        kin_bad = True

            if area > max_area or teleported or kin_bad:
                had_bleed = True
                vis[i] = 0.0
            elif c is not None and area >= min_area and float(scores[i]) >= s_thr:
                pts[i] = c
                vis[i] = float(np.clip(scores[i], 0.25, 1.0))
            else:
                vis[i] = 0.0

        # Open-jaw L/R mask collapse guard: if jaws are predicted >= 16 px apart but L & R masks merged (IoU > 0.65),
        # reject whichever fingertip sits farther from its kinematic prediction so Pass-2 separates them cleanly!
        if k >= 2 and pred_pts is not None and vis[0] > 0.05 and vis[1] > 0.05:
            if float(np.linalg.norm(pred_pts[0] - pred_pts[1])) >= 16.0:
                inter = int(np.count_nonzero(masks[0] & masks[1]))
                union = int(np.count_nonzero(masks[0] | masks[1]))
                if union > 0 and (float(inter) / float(union)) > 0.65:
                    had_bleed = True
                    e0 = float(np.linalg.norm(pts[0] - pred_pts[0]))
                    e1 = float(np.linalg.norm(pts[1] - pred_pts[1]))
                    vis[0 if e0 >= e1 else 1] = 0.0

        # Rigid 3-Point L/R <-> W Anti-Collapse, Anti-Inversion & Mask-Exclusion Gate (v9.8):
        # Blocks fingertips L/R from climbing onto the silver palm W (or palm W bleeding down onto bowl/fingers).
        if self.rigid_3pt_guard and k >= 3 and pred_pts is not None and vis[2] > 0.05:
            mh, mw = masks[2].shape[:2]
            for i in (0, 1):
                if vis[i] <= 0.05 or vis[2] <= 0.05:
                    continue
                dw_pred = pred_pts[i] - pred_pts[2]
                n_pred = float(np.linalg.norm(dw_pred))
                dw_obs = pts[i] - pts[2]
                n_obs = float(np.linalg.norm(dw_obs))
                collapsed = (n_pred >= 14.0) and (n_obs < 0.42 * n_pred)
                inverted = (
                    (n_pred >= 14.0)
                    and (n_obs >= 3.0)
                    and (float(np.dot(dw_obs, dw_pred)) / (n_obs * n_pred) < 0.15)
                )
                ix = int(np.clip(round(float(pts[i, 0])), 0, mw - 1))
                iy = int(np.clip(round(float(pts[i, 1])), 0, mh - 1))
                e_i = float(np.linalg.norm(pts[i] - pred_pts[i]))
                e_w = float(np.linalg.norm(pts[2] - pred_pts[2]))
                # Only trigger inside_w / overlap_w if fingertip actually moved toward W or off prediction
                # (never kill a healthy fingertip on prediction just because W mask bled downward onto it!)
                shifted_toward_w = (n_obs < 0.72 * n_pred) or (e_i > 12.0)
                inside_w = (n_pred >= 12.0) and shifted_toward_w and bool(masks[2][iy, ix])
                inter_w = int(np.count_nonzero(masks[i] & masks[2]))
                union_w = int(np.count_nonzero(masks[i] | masks[2]))
                overlap_w = (n_pred >= 12.0) and shifted_toward_w and (union_w > 0) and ((float(inter_w) / float(union_w)) > 0.35)
                if collapsed or inverted or inside_w or overlap_w:
                    had_bleed = True
                    self.rigid_collapse_blocked_count += 1
                    if e_w > 1.35 * e_i + 6.0:
                        vis[2] = 0.0
                    else:
                        vis[i] = 0.0

        # Pure-2D Rigid-Hand Pairwise Distance Gate (kills spurious re-detections far from the hand, e.g. elbow)
        if k >= 2:
            violations = np.zeros(k, dtype=np.int32)
            for i in range(k):
                if vis[i] <= 0.05:
                    continue
                for j in range(i + 1, k):
                    if vis[j] <= 0.05:
                        continue
                    if float(np.linalg.norm(pts[i] - pts[j])) > max_pair[i, j]:
                        violations[i] += 1
                        violations[j] += 1
            if int(np.max(violations)) > 0:
                had_bleed = True
                if k >= 3 and int(np.max(violations)) >= 2:
                    for i in range(k):
                        if violations[i] >= 2:
                            vis[i] = 0.0
                else:
                    conf_idx = [i for i in range(k) if violations[i] > 0]
                    if len(conf_idx) >= 2:
                        if pred_pts is not None:
                            bad = conf_idx[int(np.argmax([float(np.linalg.norm(pts[i] - pred_pts[i])) for i in conf_idx]))]
                        else:
                            bad = conf_idx[int(np.argmin([float(scores[i]) * (1.0 + 0.0005 * float(init_areas[i])) for i in conf_idx]))]
                        vis[bad] = 0.0
        return pts, vis, had_bleed, raw_centroids

    def _encode_dual_views(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray):
        """Batch View 1 + View 2 into a single static B=2 compiled Hiera-Large forward_image pass."""
        import torch  # type: ignore

        assert self._pred is not None
        sz = int(self._pred.image_size)
        rs1 = cv2.resize(img1_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rs2 = cv2.resize(img2_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        dev_is_cuda = str(self.device).startswith("cuda")
        if self._dual_mean is None:
            self._dual_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self._dual_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        if dev_is_cuda:
            if self._dual_pin_buf is None or self._dual_pin_buf.shape != (2, sz, sz, 3):
                self._dual_pin_buf = torch.empty((2, sz, sz, 3), dtype=torch.uint8, pin_memory=True)
            self._dual_pin_buf[0].copy_(torch.from_numpy(rs1))
            self._dual_pin_buf[1].copy_(torch.from_numpy(rs2))
            x_u8 = self._dual_pin_buf.to(self.device, non_blocking=True)
        else:
            x_u8 = torch.from_numpy(np.stack([rs1, rs2], axis=0))

        fwd_fn = _get_compiled_forward_image(self._pred) if dev_is_cuda else self._pred.forward_image
        with torch.inference_mode(), torch.autocast("cuda" if dev_is_cuda else "cpu", dtype=torch.bfloat16):
            x = (x_u8.permute(0, 3, 1, 2).float() / 255.0 - self._dual_mean) / self._dual_std
            bout = fwd_fn(x)
            fpn = bout["backbone_fpn"]
            pos = bout["vision_pos_enc"]
            exp1 = {
                "backbone_fpn": [f[0:1].expand(self._n_kpts, -1, -1, -1) for f in fpn],
                "vision_pos_enc": [(p[0:1] if p.shape[0] > 1 else p).expand(self._n_kpts, -1, -1, -1) for p in pos],
            }
            exp2 = {
                "backbone_fpn": [f[1:2].expand(self._n_kpts, -1, -1, -1) for f in fpn],
                "vision_pos_enc": [(p[1:2] if p.shape[0] > 1 else p).expand(self._n_kpts, -1, -1, -1) for p in pos],
            }
            _, vf1, vpe1, fs1 = self._pred._prepare_backbone_features(exp1)
            _, vf2, vpe2, fs2 = self._pred._prepare_backbone_features(exp2)
        return (vf1, vpe1, fs1), (vf2, vpe2, fs2)

    @staticmethod
    def _concat_compact_outputs(c1: dict, c2: dict) -> dict:
        import torch  # type: ignore

        def _cat_tensor(a, b):
            if a is None or b is None:
                return None
            return torch.cat([a, b], dim=0)

        p1 = c1.get("maskmem_pos_enc")
        p2 = c2.get("maskmem_pos_enc")
        if p1 is None or p2 is None:
            pos_out = None
        else:
            pos_out = [
                (a if (a.shape[0] == 1 and b.shape[0] == 1) else torch.cat([a, b], dim=0))
                for a, b in zip(p1, p2)
            ]
        return {
            "maskmem_features": _cat_tensor(c1.get("maskmem_features"), c2.get("maskmem_features")),
            "maskmem_pos_enc": pos_out,
            "pred_masks": _cat_tensor(c1.get("pred_masks"), c2.get("pred_masks")),
            "obj_ptr": _cat_tensor(c1.get("obj_ptr"), c2.get("obj_ptr")),
            "object_score_logits": _cat_tensor(c1.get("object_score_logits"), c2.get("object_score_logits")),
        }

    def _encode_dual_views_batched(self, img1_rgb: np.ndarray, img2_rgb: np.ndarray):
        """Encode View 1 + View 2 in one B=2 compiled forward_image pass and pack directly into B=2*K."""
        import torch  # type: ignore

        assert self._pred is not None
        sz = int(self._pred.image_size)
        rs1 = cv2.resize(img1_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        rs2 = cv2.resize(img2_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        dev_is_cuda = str(self.device).startswith("cuda")
        if self._dual_mean is None:
            self._dual_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            self._dual_std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

        if dev_is_cuda:
            if self._dual_pin_buf is None or self._dual_pin_buf.shape != (2, sz, sz, 3):
                self._dual_pin_buf = torch.empty((2, sz, sz, 3), dtype=torch.uint8, pin_memory=True)
            self._dual_pin_buf[0].copy_(torch.from_numpy(rs1))
            self._dual_pin_buf[1].copy_(torch.from_numpy(rs2))
            if self._use_cudagraph_enc:
                fwd_fn = (
                    _get_compiled_forward_image(self._pred)
                    if self._use_batch_compile_enc
                    else self._pred.forward_image
                )
                entry = _get_or_capture_dual_enc_cudagraph(
                    self._pred, sz, self._n_kpts, self.device, self._dual_pin_buf, fwd_fn
                )
                entry["static_u8"].copy_(self._dual_pin_buf, non_blocking=True)
                entry["graph"].replay()
                return entry["vf"], entry["vpe"], entry["fs"]
            x_u8 = self._dual_pin_buf.to(self.device, non_blocking=True)
        else:
            x_u8 = torch.from_numpy(np.stack([rs1, rs2], axis=0))

        fwd_fn = (
            _get_compiled_forward_image(self._pred)
            if (dev_is_cuda and self._use_batch_compile_enc)
            else self._pred.forward_image
        )
        k = self._n_kpts
        with torch.inference_mode(), torch.autocast("cuda" if dev_is_cuda else "cpu", dtype=torch.bfloat16):
            x = (x_u8.permute(0, 3, 1, 2).float() / 255.0 - self._dual_mean) / self._dual_std
            bout = fwd_fn(x)
            fpn = bout["backbone_fpn"]
            pos = bout["vision_pos_enc"]
            exp_dual = {
                "backbone_fpn": [
                    f.unsqueeze(1).expand(2, k, -1, -1, -1).reshape(2 * k, f.shape[1], f.shape[2], f.shape[3])
                    for f in fpn
                ],
                "vision_pos_enc": [
                    (
                        p[0:1].expand(2 * k, -1, -1, -1)
                        if p.shape[0] == 1
                        else p.unsqueeze(1).expand(2, k, -1, -1, -1).reshape(2 * k, p.shape[1], p.shape[2], p.shape[3])
                    )
                    for p in pos
                ],
            }
            _, vf, vpe, fs = self._pred._prepare_backbone_features(exp_dual)
        return vf, vpe, fs

    def _run_dual_track_step(
        self,
        vf,
        vpe,
        fs,
        point_inputs: Optional[dict] = None,
        run_mem_encoder: bool = False,
    ) -> dict:
        import torch  # type: ignore

        assert self._pred is not None and self._dual_out_dict is not None
        with torch.inference_mode(), torch.autocast(
            self.device if str(self.device).startswith("cuda") else "cpu", dtype=torch.bfloat16
        ):
            return self._pred.track_step(
                frame_idx=self._dual_frame_idx,
                is_init_cond_frame=False,
                current_vision_feats=vf,
                current_vision_pos_embeds=vpe,
                feat_sizes=fs,
                point_inputs=point_inputs,
                mask_inputs=None,
                output_dict=self._dual_out_dict,
                num_frames=self._dual_frame_idx + 1,
                track_in_reverse=False,
                run_mem_encoder=run_mem_encoder,
            )

    def _decode_dual_outputs(self, cur_out: dict) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        import torch  # type: ignore
        import torch.nn.functional as F  # type: ignore

        k = self._n_kpts
        logits = cur_out["pred_masks_high_res"].float()
        scores_all = torch.sigmoid(cur_out["object_score_logits"].float()).squeeze(-1).detach().cpu().numpy().astype(np.float64)
        if (self._dual_H1, self._dual_W1) == (self._dual_H2, self._dual_W2):
            logits_rs = F.interpolate(
                logits, size=(self._dual_H1, self._dual_W1), mode="bilinear", align_corners=False
            )[:, 0]
            masks_all = (logits_rs > 0.0).detach().cpu().numpy()
            return (masks_all[:k], scores_all[:k]), (masks_all[k:], scores_all[k:])
        logits_rs1 = F.interpolate(logits[:k], size=(self._dual_H1, self._dual_W1), mode="bilinear", align_corners=False)[:, 0]
        logits_rs2 = F.interpolate(logits[k:], size=(self._dual_H2, self._dual_W2), mode="bilinear", align_corners=False)[:, 0]
        m1 = (logits_rs1 > 0.0).detach().cpu().numpy()
        m2 = (logits_rs2 > 0.0).detach().cpu().numpy()
        return (m1, scores_all[:k]), (m2, scores_all[k:])

    def _build_dual_point_inputs(
        self,
        pos1: dict[int, np.ndarray],
        neg1: dict[int, list[np.ndarray]],
        pos2: dict[int, np.ndarray],
        neg2: dict[int, list[np.ndarray]],
    ) -> dict:
        import torch  # type: ignore

        assert self._pred is not None
        k = self._n_kpts
        sz = float(self._pred.image_size)
        sx1, sy1 = sz / float(self._dual_W1), sz / float(self._dual_H1)
        sx2, sy2 = sz / float(self._dual_W2), sz / float(self._dual_H2)
        max_pts = 1
        for i in range(k):
            if i in pos1:
                max_pts = max(max_pts, 1 + len(neg1.get(i, [])))
            if i in pos2:
                max_pts = max(max_pts, 1 + len(neg2.get(i, [])))

        coords_list, labels_list = [], []
        for pos_d, neg_d, sx, sy in ((pos1, neg1, sx1, sy1), (pos2, neg2, sx2, sy2)):
            for i in range(k):
                pts: list[list[float]] = []
                lbs: list[int] = []
                if i in pos_d:
                    p = pos_d[i]
                    pts.append([float(p[0]) * sx, float(p[1]) * sy])
                    lbs.append(1)
                    for np_pt in neg_d.get(i, []):
                        pts.append([float(np_pt[0]) * sx, float(np_pt[1]) * sy])
                        lbs.append(0)
                while len(pts) < max_pts:
                    pts.append([0.0, 0.0])
                    lbs.append(-1)
                coords_list.append(pts)
                labels_list.append(lbs)
        return {
            "point_coords": torch.tensor(coords_list, dtype=torch.float32, device=self.device),
            "point_labels": torch.tensor(labels_list, dtype=torch.int32, device=self.device),
        }

    def _commit_dual_guided_output(
        self,
        vf,
        fs,
        cur_base: dict,
        cur_guided: Optional[dict],
        recovered_ids: list[int],
        suppressed_ids: list[int],
    ) -> int:
        import torch  # type: ignore

        assert self._pred is not None and self._dual_out_dict is not None
        cur_idx = self._dual_frame_idx
        self._dual_frame_idx += 1
        total_objs = 2 * self._n_kpts
        if len(suppressed_ids) >= total_objs:
            return cur_idx

        if not recovered_ids and not suppressed_ids:
            pred_masks = cur_base["pred_masks"]
            high_res = cur_base["pred_masks_high_res"]
            obj_ptr = cur_base["obj_ptr"]
            obj_score = cur_base["object_score_logits"]
        else:
            pred_masks = cur_base["pred_masks"].clone()
            high_res = cur_base["pred_masks_high_res"].clone()
            obj_ptr = cur_base["obj_ptr"].clone()
            obj_score = cur_base["object_score_logits"].clone()
            if cur_guided is not None:
                for i in recovered_ids:
                    pred_masks[i] = cur_guided["pred_masks"][i]
                    high_res[i] = cur_guided["pred_masks_high_res"][i]
                    obj_ptr[i] = cur_guided["obj_ptr"][i]
                    obj_score[i] = cur_guided["object_score_logits"][i]
            no_ptr = getattr(self._pred, "no_obj_ptr", None)
            for i in suppressed_ids:
                pred_masks[i].fill_(-10.0)
                high_res[i].fill_(-10.0)
                obj_score[i].fill_(-10.0)
                if no_ptr is not None:
                    obj_ptr[i:i + 1] = no_ptr.to(device=obj_ptr.device, dtype=obj_ptr.dtype)

        cur_final = {
            "pred_masks": pred_masks,
            "pred_masks_high_res": high_res,
            "obj_ptr": obj_ptr,
            "object_score_logits": obj_score,
        }
        with torch.inference_mode(), torch.autocast(
            self.device if str(self.device).startswith("cuda") else "cpu", dtype=torch.bfloat16
        ):
            self._pred._encode_memory_in_output(
                current_vision_feats=vf,
                feat_sizes=fs,
                point_inputs=None,
                run_mem_encoder=True,
                high_res_masks=high_res,
                object_score_logits=obj_score,
                current_out=cur_final,
            )

        non_cond = self._dual_out_dict["non_cond_frame_outputs"]
        non_cond[cur_idx] = _SingleViewSAM2Stream._compact(cur_final)
        if len(non_cond) > self.max_mem_frames:
            oldest = min(non_cond.keys())
            del non_cond[oldest]
        return cur_idx

    def _prep_view_reprompt_plan(
        self,
        bad_ids: list[int],
        m1: np.ndarray,
        pts: np.ndarray,
        vis: np.ndarray,
        raw_c1: list[Optional[np.ndarray]],
        img_rgb: np.ndarray,
        prev_img: Optional[np.ndarray],
        init_areas: np.ndarray,
        pred_pts: np.ndarray,
        du_pred: Optional[np.ndarray],
        area_scale: float,
    ) -> tuple[list[int], list[int], dict[int, np.ndarray], dict[int, list[np.ndarray]]]:
        k = self._n_kpts
        h_img, w_img = img_rgb.shape[:2]
        pred_tcp = 0.5 * (pred_pts[0] + pred_pts[1]) if k >= 2 else pred_pts[0]
        jaw_px = float(np.linalg.norm(pred_pts[0] - pred_pts[1])) if k >= 2 else 0.0

        pre_suppressed_ids: list[int] = []
        prompt_ids: list[int] = []
        for i in bad_ids:
            if self.rigid_3pt_guard and k >= 3 and i < 2 and vis[2] > 0.25:
                px_p = int(np.clip(round(float(pred_pts[i, 0])), 0, w_img - 1))
                py_p = int(np.clip(round(float(pred_pts[i, 1])), 0, h_img - 1))
                dist_pred_w = float(np.linalg.norm(pred_pts[i] - pts[2]))
                w_compact = int(np.count_nonzero(m1[2])) <= int(
                    round(1.45 * float(np.clip(area_scale, 1.0, 3.5)) * float(init_areas[2]))
                )
                in_w_mask = bool(m1[2][py_p, px_p]) and w_compact and (dist_pred_w < 20.0)
                too_close_w = dist_pred_w < 10.0
                if in_w_mask or too_close_w:
                    pre_suppressed_ids.append(i)
                    self.guided_rejected_count += 1
                    continue
            prompt_ids.append(i)

        pos_pts: dict[int, np.ndarray] = {}
        neg_lists: dict[int, list[np.ndarray]] = {}
        for i in prompt_ids:
            du_i = du_pred[i] if du_pred is not None else None
            p_pos = self._motion_snap_point(pred_pts[i], prev_img, img_rgb, du_i)
            pos_pts[i] = p_pos
            negs: list[np.ndarray] = []
            for j in range(k):
                if j == i:
                    continue
                sib = pts[j] if vis[j] > 0.20 else pred_pts[j]
                if float(np.linalg.norm(sib - p_pos)) >= 8.0:
                    negs.append(np.clip(sib, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            if raw_c1[i] is not None and float(np.linalg.norm(raw_c1[i] - p_pos)) >= 18.0:
                negs.append(np.clip(raw_c1[i], [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            if i >= 2 and k >= 3:
                w_vec = p_pos - pred_tcp
                if float(np.linalg.norm(w_vec)) >= 6.0:
                    negs.append(np.clip(p_pos + 1.35 * w_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
                    if self.rigid_3pt_guard:
                        negs.append(np.clip(pred_tcp - 0.55 * w_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            elif i < 2:
                if jaw_px >= 14.0:
                    f_vec = p_pos - pred_tcp
                    if float(np.linalg.norm(f_vec)) >= 5.0:
                        negs.append(np.clip(p_pos + 1.15 * f_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
                if self.rigid_3pt_guard and k >= 3 and vis[2] > 0.20:
                    w_up = pts[2] - 0.35 * (p_pos - pts[2])
                    if float(np.linalg.norm(w_up - p_pos)) >= 10.0:
                        negs.append(np.clip(w_up, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            neg_lists[i] = negs
        return pre_suppressed_ids, prompt_ids, pos_pts, neg_lists

    def _verify_view_reprompt(
        self,
        prompt_ids: list[int],
        pre_suppressed_ids: list[int],
        m1: np.ndarray,
        m2: np.ndarray,
        sc2: np.ndarray,
        pts: np.ndarray,
        vis: np.ndarray,
        prev_pts: np.ndarray,
        init_areas: np.ndarray,
        max_pair: np.ndarray,
        init_pts: np.ndarray,
        pred_pts: np.ndarray,
        du_pred: Optional[np.ndarray],
        prev_img: Optional[np.ndarray],
        img_rgb: np.ndarray,
        area_scale: float,
    ) -> tuple[np.ndarray, list[int], list[int]]:
        k = self._n_kpts
        h_img, w_img = img_rgb.shape[:2]
        self.guided_reprompt_count += len(prompt_ids)
        pts2, vis2, _, _ = self._extract_view_state(
            m2,
            sc2,
            prev_pts,
            np.zeros(k, dtype=np.float64),
            init_areas,
            max_pair,
            init_pts,
            pred_pts=pred_pts,
            du_pred=du_pred,
            prev_img=prev_img,
            curr_img=img_rgb,
            score_thresh_override=min(0.45, self.score_thresh),
            area_scale=area_scale,
        )
        masks_final = m1.copy()
        recovered_ids: list[int] = []
        suppressed_ids: list[int] = list(pre_suppressed_ids)
        for i in prompt_ids:
            if vis2[i] > 0.05:
                pair_ok = True
                for j in range(k):
                    if j != i and vis[j] > 0.05 and float(np.linalg.norm(pts2[i] - pts[j])) > max_pair[i, j]:
                        pair_ok = False
                        break
                if pair_ok and self.rigid_3pt_guard and k >= 3 and i < 2 and vis[2] > 0.05:
                    dw_pred = pred_pts[i] - pred_pts[2]
                    n_pred = float(np.linalg.norm(dw_pred))
                    dw_obs = pts2[i] - pts[2]
                    n_obs = float(np.linalg.norm(dw_obs))
                    ix = int(np.clip(round(float(pts2[i, 0])), 0, w_img - 1))
                    iy = int(np.clip(round(float(pts2[i, 1])), 0, h_img - 1))
                    shifted_w2 = (n_obs < 0.72 * n_pred) or (float(np.linalg.norm(pts2[i] - pred_pts[i])) > 12.0)
                    if n_pred >= 14.0 and (
                        n_obs < 0.42 * n_pred
                        or (n_obs >= 3.0 and float(np.dot(dw_obs, dw_pred)) / (n_obs * n_pred) < 0.15)
                        or (shifted_w2 and bool(m1[2][iy, ix]))
                    ):
                        pair_ok = False
                        self.rigid_collapse_blocked_count += 1
                if pair_ok:
                    pts[i] = pts2[i]
                    vis[i] = float(np.clip(sc2[i], 0.30, 1.0))
                    masks_final[i] = m2[i]
                    recovered_ids.append(i)
                    self.guided_recovered_count += 1
                    continue
            suppressed_ids.append(i)
            self.guided_rejected_count += 1
        return masks_final, recovered_ids, suppressed_ids

    def _update_dual_views_batched(
        self,
        batch: CameraBatch,
        pred1: Optional[np.ndarray],
        pred2: Optional[np.ndarray],
        du1: Optional[np.ndarray],
        du2: Optional[np.ndarray],
    ) -> tuple[
        tuple[np.ndarray, np.ndarray, np.ndarray, bool],
        tuple[np.ndarray, np.ndarray, np.ndarray, bool],
    ]:
        """Run View 1 + View 2 together as one B=2*K batch across encoder, memory_attention, decoder, and mem_encoder."""
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None
        assert self._init_areas1 is not None and self._init_areas2 is not None
        assert self._max_pair1 is not None and self._max_pair2 is not None
        assert self._init_pts1 is not None and self._init_pts2 is not None
        assert self._dual_out_dict is not None

        k = self._n_kpts
        area_s1 = self._current_area_scale(0)
        area_s2 = self._current_area_scale(1)
        vf, vpe, fs = self._encode_dual_views_batched(batch.view1, batch.view2)

        # Case A: unguided / initial probe steps (no kinematic predictions yet)
        if (not self.action_guided) or (pred1 is None) or (pred2 is None):
            cur = self._run_dual_track_step(vf, vpe, fs, point_inputs=None, run_mem_encoder=True)
            (m1, sc1), (m2, sc2) = self._decode_dual_outputs(cur)
            pts1, vis1, bleed1, _ = self._extract_view_state(
                m1, sc1, self._last_pts1, self._last_vis1, self._init_areas1, self._max_pair1, self._init_pts1, area_scale=area_s1
            )
            pts2, vis2, bleed2, _ = self._extract_view_state(
                m2, sc2, self._last_pts2, self._last_vis2, self._init_areas2, self._max_pair2, self._init_pts2, area_scale=area_s2
            )
            if not bleed1 and not bleed2:
                cur_idx = self._dual_frame_idx
                self._dual_frame_idx += 1
                non_cond = self._dual_out_dict["non_cond_frame_outputs"]
                non_cond[cur_idx] = _SingleViewSAM2Stream._compact(cur)
                if len(non_cond) > self.max_mem_frames:
                    del non_cond[min(non_cond.keys())]
            elif bleed1 and bleed2:
                self._dual_frame_idx += 1
            else:
                sup_ids = list(range(0, k)) if bleed1 else list(range(k, 2 * k))
                self._commit_dual_guided_output(vf, fs, cur, None, recovered_ids=[], suppressed_ids=sup_ids)
            return (pts1, vis1, m1, False), (pts2, vis2, m2, False)

        # Case B: action-guided servo steps — single B=2*K Pass-1 + optional single B=2*K Pass-2 + single B=2*K mem_encoder
        cur1 = self._run_dual_track_step(vf, vpe, fs, point_inputs=None, run_mem_encoder=False)
        (m1_1, sc1_1), (m1_2, sc1_2) = self._decode_dual_outputs(cur1)

        pts1, vis1, _, raw_c1_1 = self._extract_view_state(
            m1_1,
            sc1_1,
            self._last_pts1,
            self._last_vis1,
            self._init_areas1,
            self._max_pair1,
            self._init_pts1,
            pred_pts=pred1,
            du_pred=du1,
            prev_img=self._last_img1,
            curr_img=batch.view1,
            area_scale=area_s1,
        )
        pts2, vis2, _, raw_c1_2 = self._extract_view_state(
            m1_2,
            sc1_2,
            self._last_pts2,
            self._last_vis2,
            self._init_areas2,
            self._max_pair2,
            self._init_pts2,
            pred_pts=pred2,
            du_pred=du2,
            prev_img=self._last_img2,
            curr_img=batch.view2,
            area_scale=area_s2,
        )

        bad1 = [i for i in range(k) if vis1[i] <= 0.05]
        bad2 = [i for i in range(k) if vis2[i] <= 0.05]
        clean1 = not bad1
        clean2 = not bad2

        if clean1 and clean2:
            self._commit_dual_guided_output(vf, fs, cur1, None, recovered_ids=[], suppressed_ids=[])
            return (pts1, vis1, m1_1, True), (pts2, vis2, m1_2, True)

        if bad1:
            pre_sup1, prompt_ids1, pos1, neg1 = self._prep_view_reprompt_plan(
                bad1, m1_1, pts1, vis1, raw_c1_1, batch.view1, self._last_img1, self._init_areas1, pred1, du1, area_s1
            )
        else:
            pre_sup1, prompt_ids1, pos1, neg1 = [], [], {}, {}

        if bad2:
            pre_sup2, prompt_ids2, pos2, neg2 = self._prep_view_reprompt_plan(
                bad2, m1_2, pts2, vis2, raw_c1_2, batch.view2, self._last_img2, self._init_areas2, pred2, du2, area_s2
            )
        else:
            pre_sup2, prompt_ids2, pos2, neg2 = [], [], {}, {}

        if not prompt_ids1 and not prompt_ids2:
            sup_all = list(pre_sup1) + [k + i for i in pre_sup2]
            self._commit_dual_guided_output(vf, fs, cur1, None, recovered_ids=[], suppressed_ids=sup_all)
            return (pts1, vis1, m1_1, clean1), (pts2, vis2, m1_2, clean2)

        pt_in_dual = self._build_dual_point_inputs(pos1, neg1, pos2, neg2)
        cur2 = self._run_dual_track_step(vf, vpe, fs, point_inputs=pt_in_dual, run_mem_encoder=False)
        (m2_1, sc2_1), (m2_2, sc2_2) = self._decode_dual_outputs(cur2)

        if prompt_ids1:
            masks_final1, rec1, sup1 = self._verify_view_reprompt(
                prompt_ids1,
                pre_sup1,
                m1_1,
                m2_1,
                sc2_1,
                pts1,
                vis1,
                self._last_pts1,
                self._init_areas1,
                self._max_pair1,
                self._init_pts1,
                pred1,
                du1,
                self._last_img1,
                batch.view1,
                area_s1,
            )
        else:
            masks_final1, rec1, sup1 = m1_1, [], list(pre_sup1)

        if prompt_ids2:
            masks_final2, rec2, sup2 = self._verify_view_reprompt(
                prompt_ids2,
                pre_sup2,
                m1_2,
                m2_2,
                sc2_2,
                pts2,
                vis2,
                self._last_pts2,
                self._init_areas2,
                self._max_pair2,
                self._init_pts2,
                pred2,
                du2,
                self._last_img2,
                batch.view2,
                area_s2,
            )
        else:
            masks_final2, rec2, sup2 = m1_2, [], list(pre_sup2)

        rec_all = list(rec1) + [k + i for i in rec2]
        sup_all = list(sup1) + [k + i for i in sup2]
        self._commit_dual_guided_output(vf, fs, cur1, cur2, recovered_ids=rec_all, suppressed_ids=sup_all)
        return (pts1, vis1, masks_final1, clean1), (pts2, vis2, masks_final2, clean2)

    def _update_single_view(
        self,
        stream: _SingleViewSAM2Stream,
        img_rgb: np.ndarray,
        prev_img: Optional[np.ndarray],
        prev_pts: np.ndarray,
        prev_vis: np.ndarray,
        init_areas: np.ndarray,
        max_pair: np.ndarray,
        init_pts: np.ndarray,
        pred_pts: Optional[np.ndarray],
        du_pred: Optional[np.ndarray],
        area_scale: float = 1.0,
        pre_encoded: Optional[tuple] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Run single-encode Pass-1 tracking + selective Pass-2 action-guided SAM 2.1 re-prompting."""
        if (not self.action_guided) or (pred_pts is None):
            (m1, sc1), fidx = stream.step(img_rgb, pre_encoded=pre_encoded)
            pts, vis, bleed, _ = self._extract_view_state(
                m1, sc1, prev_pts, prev_vis, init_areas, max_pair, init_pts, area_scale=area_scale
            )
            if bleed:
                stream.discard_memory_frame(fidx)
            return pts, vis, m1, False

        # Single Hiera-Large vision encode reused by Pass 1 and optional Pass 2!
        vf, vpe, fs = pre_encoded if pre_encoded is not None else stream.encode_frame(img_rgb)
        cur1 = stream.run_track_step(vf, vpe, fs, point_inputs=None, run_mem_encoder=False)
        m1, sc1 = stream._decode(cur1)

        pts, vis, _, raw_c1 = self._extract_view_state(
            m1,
            sc1,
            prev_pts,
            prev_vis,
            init_areas,
            max_pair,
            init_pts,
            pred_pts=pred_pts,
            du_pred=du_pred,
            prev_img=prev_img,
            curr_img=img_rgb,
            area_scale=area_scale,
        )
        k = self._n_kpts
        bad_ids = [i for i in range(k) if vis[i] <= 0.05]
        if not bad_ids:
            stream.commit_guided_output(vf, fs, cur1, None, recovered_ids=[], suppressed_ids=[])
            return pts, vis, m1, True

        # Pass 2: selectively re-prompt ONLY drifted/occluded landmarks inside SAM 2.1's memory-conditioned decoder!
        h_img, w_img = img_rgb.shape[:2]
        pred_tcp = 0.5 * (pred_pts[0] + pred_pts[1]) if k >= 2 else pred_pts[0]
        jaw_px = float(np.linalg.norm(pred_pts[0] - pred_pts[1])) if k >= 2 else 0.0

        # True self-occlusion guard (v9.8): if a fingertip's kinematic prediction lies directly inside
        # the healthy palm mask W (or < 10 px from W), it is physically hidden behind the palm from this
        # camera — commit native `-10.0` no_obj_ptr occlusion instead of hallucinating a fake tip on W!
        pre_suppressed_ids: list[int] = []
        prompt_ids: list[int] = []
        for i in bad_ids:
            if self.rigid_3pt_guard and k >= 3 and i < 2 and vis[2] > 0.25:
                px_p = int(np.clip(round(float(pred_pts[i, 0])), 0, w_img - 1))
                py_p = int(np.clip(round(float(pred_pts[i, 1])), 0, h_img - 1))
                dist_pred_w = float(np.linalg.norm(pred_pts[i] - pts[2]))
                w_compact = int(np.count_nonzero(m1[2])) <= int(round(1.45 * float(np.clip(area_scale, 1.0, 3.5)) * float(init_areas[2])))
                in_w_mask = bool(m1[2][py_p, px_p]) and w_compact and (dist_pred_w < 20.0)
                too_close_w = dist_pred_w < 10.0
                if in_w_mask or too_close_w:
                    pre_suppressed_ids.append(i)
                    self.guided_rejected_count += 1
                    continue
            prompt_ids.append(i)

        if not prompt_ids:
            stream.commit_guided_output(
                vf,
                fs,
                cur1,
                None,
                recovered_ids=[],
                suppressed_ids=pre_suppressed_ids,
            )
            return pts, vis, m1, False

        pos_pts: dict[int, np.ndarray] = {}
        neg_lists: dict[int, list[np.ndarray]] = {}

        for i in prompt_ids:
            du_i = du_pred[i] if du_pred is not None else None
            p_pos = self._motion_snap_point(pred_pts[i], prev_img, img_rgb, du_i)
            pos_pts[i] = p_pos
            negs: list[np.ndarray] = []
            # 1) Sibling landmarks (only when separated >= 8 px so closed jaws don't cancel each other)
            for j in range(k):
                if j == i:
                    continue
                sib = pts[j] if vis[j] > 0.20 else pred_pts[j]
                if float(np.linalg.norm(sib - p_pos)) >= 8.0:
                    negs.append(np.clip(sib, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            # 2) Drifted/bled Pass-1 blob centroid (explicitly suppresses black bowl / elbow / palm latch!)
            if raw_c1[i] is not None and float(np.linalg.norm(raw_c1[i] - p_pos)) >= 18.0:
                negs.append(np.clip(raw_c1[i], [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            # 3) Outer forearm / held-object / palm-edge geometric guard
            if i >= 2 and k >= 3:
                w_vec = p_pos - pred_tcp
                if float(np.linalg.norm(w_vec)) >= 6.0:
                    negs.append(np.clip(p_pos + 1.35 * w_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
                    if self.rigid_3pt_guard:
                        # Suppress downward bleed of palm W onto fingertips / held silver bowl
                        negs.append(np.clip(pred_tcp - 0.55 * w_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            elif i < 2:
                if jaw_px >= 14.0:
                    f_vec = p_pos - pred_tcp
                    if float(np.linalg.norm(f_vec)) >= 5.0:
                        negs.append(np.clip(p_pos + 1.15 * f_vec, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
                if self.rigid_3pt_guard and k >= 3 and vis[2] > 0.20:
                    # Suppress upper palm edge so L/R never re-attach onto W
                    w_up = pts[2] - 0.35 * (p_pos - pts[2])
                    if float(np.linalg.norm(w_up - p_pos)) >= 10.0:
                        negs.append(np.clip(w_up, [2.0, 2.0], [w_img - 3.0, h_img - 3.0]))
            neg_lists[i] = negs

        pt_in = stream.build_point_inputs(pos_pts, neg_lists)
        cur2 = stream.run_track_step(vf, vpe, fs, point_inputs=pt_in, run_mem_encoder=False)
        m2, sc2 = stream._decode(cur2)
        self.guided_reprompt_count += len(prompt_ids)

        # Verify Pass-2 masks for prompt_ids against the same kinematic + area + rigid-hand checks
        # (slightly gentler score floor 0.45 during large-rotation re-acquisition).
        pts2, vis2, _, _ = self._extract_view_state(
            m2,
            sc2,
            prev_pts,
            np.zeros(k, dtype=np.float64),  # bypass prev_vis static check on freshly re-acquired points
            init_areas,
            max_pair,
            init_pts,
            pred_pts=pred_pts,
            du_pred=du_pred,
            prev_img=prev_img,
            curr_img=img_rgb,
            score_thresh_override=min(0.45, self.score_thresh),
            area_scale=area_scale,
        )

        masks_final = m1.copy()
        recovered_ids: list[int] = []
        suppressed_ids: list[int] = list(pre_suppressed_ids)
        for i in prompt_ids:
            if vis2[i] > 0.05:
                # Ensure newly recovered point respects pairwise rigid distance AND L/R <-> W separation!
                pair_ok = True
                for j in range(k):
                    if j != i and vis[j] > 0.05 and float(np.linalg.norm(pts2[i] - pts[j])) > max_pair[i, j]:
                        pair_ok = False
                        break
                if pair_ok and self.rigid_3pt_guard and k >= 3 and i < 2 and vis[2] > 0.05:
                    dw_pred = pred_pts[i] - pred_pts[2]
                    n_pred = float(np.linalg.norm(dw_pred))
                    dw_obs = pts2[i] - pts[2]
                    n_obs = float(np.linalg.norm(dw_obs))
                    ix = int(np.clip(round(float(pts2[i, 0])), 0, w_img - 1))
                    iy = int(np.clip(round(float(pts2[i, 1])), 0, h_img - 1))
                    shifted_w2 = (n_obs < 0.72 * n_pred) or (float(np.linalg.norm(pts2[i] - pred_pts[i])) > 12.0)
                    if n_pred >= 14.0 and (
                        n_obs < 0.42 * n_pred
                        or (n_obs >= 3.0 and float(np.dot(dw_obs, dw_pred)) / (n_obs * n_pred) < 0.15)
                        or (shifted_w2 and bool(m1[2][iy, ix]))
                    ):
                        pair_ok = False
                        self.rigid_collapse_blocked_count += 1
                if pair_ok:
                    pts[i] = pts2[i]
                    vis[i] = float(np.clip(sc2[i], 0.30, 1.0))
                    masks_final[i] = m2[i]
                    recovered_ids.append(i)
                    self.guided_recovered_count += 1
                    continue
            suppressed_ids.append(i)
            self.guided_rejected_count += 1

        stream.commit_guided_output(
            vf,
            fs,
            cur1,
            cur2,
            recovered_ids=recovered_ids,
            suppressed_ids=suppressed_ids,
        )
        return pts, vis, masks_final, False

    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
        fg_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
    ) -> TrackingState:
        self._ensure_model()
        p1 = np.asarray(kpts_view1, dtype=np.float64).reshape(-1, 2).copy()
        p2 = np.asarray(kpts_view2, dtype=np.float64).reshape(-1, 2).copy()
        self._n_kpts = p1.shape[0]
        fg1 = fg_masks[0] if fg_masks is not None else None
        fg2 = fg_masks[1] if fg_masks is not None else None

        self._stream1 = _SingleViewSAM2Stream(self._pred, self._n_kpts, device=self.device, max_mem_frames=self.max_mem_frames)
        self._stream2 = _SingleViewSAM2Stream(self._pred, self._n_kpts, device=self.device, max_mem_frames=self.max_mem_frames)

        if self._use_batch_compile_enc:
            enc1, enc2 = self._encode_dual_views(batch.view1, batch.view2)
            m1, sc1 = self._stream1.initialize(batch.view1, p1, fg_mask=fg1, pre_encoded=enc1)
            m2, sc2 = self._stream2.initialize(batch.view2, p2, fg_mask=fg2, pre_encoded=enc2)
        else:
            m1, sc1 = self._stream1.initialize(batch.view1, p1, fg_mask=fg1)
            m2, sc2 = self._stream2.initialize(batch.view2, p2, fg_mask=fg2)
        self.last_masks1, self.last_masks2 = m1, m2

        self._dual_H1, self._dual_W1 = batch.view1.shape[:2]
        self._dual_H2, self._dual_W2 = batch.view2.shape[:2]
        if (
            self._use_batch_track
            and str(self.device).startswith("cuda")
            and not getattr(self._pred, "non_overlap_masks", False)
            and 0 in self._stream1.out_dict["cond_frame_outputs"]
            and 0 in self._stream2.out_dict["cond_frame_outputs"]
        ):
            c0_1 = self._stream1.out_dict["cond_frame_outputs"][0]
            c0_2 = self._stream2.out_dict["cond_frame_outputs"][0]
            self._dual_out_dict = {
                "cond_frame_outputs": {0: self._concat_compact_outputs(c0_1, c0_2)},
                "non_cond_frame_outputs": {},
            }
            self._dual_frame_idx = 1
            self._stream1.out_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
            self._stream2.out_dict = {"cond_frame_outputs": {}, "non_cond_frame_outputs": {}}
        else:
            self._dual_out_dict = None
            self._dual_frame_idx = 0

        # Initialize each landmark at its clean segmented mask centroid (falls back to discovered point if tiny).
        # If SAM2 floods onto a large uniform-color gripper palm/arm (area > 400px & centroid pulled > 8px
        # away from the causally discovered distal fingertip), restrict centroid to a tight local pad window
        # around the discovered fingertip so the TCP stays locked on the true pinch tips!
        c1, a1 = p1.copy(), np.zeros(self._n_kpts, dtype=np.float64)
        c2, a2 = p2.copy(), np.zeros(self._n_kpts, dtype=np.float64)
        def _local_centroid(mask: np.ndarray, anchor: np.ndarray, rad: int = 18) -> tuple[Optional[np.ndarray], int]:
            mh, mw = mask.shape[:2]
            ax, ay = int(round(float(anchor[0]))), int(round(float(anchor[1])))
            x0, x1 = max(0, ax - rad), min(mw, ax + rad + 1)
            y0, y1 = max(0, ay - rad), min(mh, ay + rad + 1)
            sub = mask[y0:y1, x0:x1]
            ys_l, xs_l = np.nonzero(sub)
            if len(xs_l) < 12:
                return None, 0
            return np.array([float(xs_l.mean() + x0), float(ys_l.mean() + y0)], dtype=np.float64), int(len(xs_l))

        for i in range(self._n_kpts):
            pt1, ar1 = self._largest_mask_centroid(m1[i])
            if pt1 is not None and ar1 >= 20:
                if ar1 > 400 and float(np.linalg.norm(pt1 - p1[i])) > 8.0:
                    lpt1, lar1 = _local_centroid(m1[i], p1[i])
                    c1[i], a1[i] = (lpt1, float(lar1)) if lpt1 is not None else (p1[i].copy(), float(ar1))
                else:
                    c1[i], a1[i] = pt1, float(ar1)
            else:
                a1[i] = 120.0
            pt2, ar2 = self._largest_mask_centroid(m2[i])
            if pt2 is not None and ar2 >= 20:
                if ar2 > 400 and float(np.linalg.norm(pt2 - p2[i])) > 8.0:
                    lpt2, lar2 = _local_centroid(m2[i], p2[i])
                    c2[i], a2[i] = (lpt2, float(lar2)) if lpt2 is not None else (p2[i].copy(), float(ar2))
                else:
                    c2[i], a2[i] = pt2, float(ar2)
            else:
                a2[i] = 120.0

        self._init_pts1, self._init_pts2 = c1.copy(), c2.copy()
        self._init_areas1, self._init_areas2 = a1.copy(), a2.copy()
        self._max_pair1 = CoTracker3OnlineTracker._rigid_pair_bounds(c1)
        self._max_pair2 = CoTracker3OnlineTracker._rigid_pair_bounds(c2)
        # Resolution-relative fingertip-to-fingertip bound (scales cleanly with jaw width & image resolution)
        if self._n_kpts >= 2:
            d01_1 = float(np.linalg.norm(c1[0] - c1[1]))
            d01_2 = float(np.linalg.norm(c2[0] - c2[1]))
            s1_min = float(min(batch.shape1))
            s2_min = float(min(batch.shape2))
            self._max_pair1[0, 1] = self._max_pair1[1, 0] = max(2.1 * d01_1, 0.15 * s1_min)
            self._max_pair2[0, 1] = self._max_pair2[1, 0] = max(2.1 * d01_2, 0.15 * s2_min)
        self._last_img1, self._last_img2 = batch.view1.copy(), batch.view2.copy()
        self._last_pts1, self._last_pts2 = c1.copy(), c2.copy()
        self._last_vis1 = np.clip(sc1, 0.5, 1.0)
        self._last_vis2 = np.clip(sc2, 0.5, 1.0)
        # Reset kinematic state cleanly for the new episode/re-init
        self._kin_pts1, self._kin_pts2 = c1.copy(), c2.copy()
        self._lever_3d = None
        self._init_lever_norms = None
        self._jaw_axis_3d = None
        self._last_grip_w_m = None
        self._pending_pred1 = None
        self._pending_pred2 = None
        self._pending_du1 = None
        self._pending_du2 = None
        self._pending_rot_rad = 0.0
        self._rigid_tcp_px = None
        self._rigid_tcp_vis = None
        self._view_scale = np.ones(2, dtype=np.float64)
        if self._n_kpts >= 3:
            tcp1_0 = 0.5 * (c1[0] + c1[1])
            tcp2_0 = 0.5 * (c2[0] + c2[1])
            self._init_dw_norm = np.array(
                [float(np.linalg.norm(c1[2] - tcp1_0)), float(np.linalg.norm(c2[2] - tcp2_0))],
                dtype=np.float64,
            )
        else:
            self._init_dw_norm = None
        return self._pack()

    def push_frame(self, batch: CameraBatch) -> None:
        """No-op for SAM 2.1: online object-mask tracking steps directly per servo tick without substep buffering."""
        return

    def _cross_view_audit_and_consensus(
        self,
        pts1: np.ndarray,
        vis1: np.ndarray,
        m1: np.ndarray,
        pts2: np.ndarray,
        vis2: np.ndarray,
        m2: np.ndarray,
        pred1: Optional[np.ndarray],
        pred2: Optional[np.ndarray],
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Perspective-scale-invariant cross-view SVD epipolar self-audit + rigid-hand consensus TCP (v9.8.2).

        1. Verifies that the observed palm-to-TCP vector `(u_W - u_tcp)` across View 1 and View 2
           respects true rigid-hand geometry (detecting collapse, inversion, extreme blow-up, or
           off-axis drift) and scale-compensated cross-view SVD epipolar consistency — without ever
           false-rejecting healthy landmarks under normal perspective magnification (e.g. approaching
           the front camera where `||u_W - u_tcp||` scales radially along `dw_pred`).
        2. Computes the exact scale-invariant fingertip midpoint `0.5*(u_L + u_R)` whenever both
           fingertips are healthy (simultaneously adapting live per-view perspective scale `s_v`),
           and falls back seamlessly to `u_W - s_v * (J_tcp @ r_W)` when L/R are occluded!
        """
        if (not self.rigid_3pt_guard) or (self._last_J_tcp is None) or (self._lever_3d is None):
            return None, None
        J_tcp = self._last_J_tcp
        levers = self._lever_3d
        k = self._n_kpts

        def _geom_check(dw_obs: np.ndarray, dw_pred_v: np.ndarray) -> dict[str, float | bool]:
            n_pred = float(np.linalg.norm(dw_pred_v))
            n_obs = float(np.linalg.norm(dw_obs))
            if n_pred < 10.0:
                return {"broken": False, "scale_healthy": True, "score": 0.0, "cos": 1.0, "perp": 0.0}
            u_hat = dw_pred_v / n_pred
            proj = float(np.dot(dw_obs, u_hat))
            perp = float(np.linalg.norm(dw_obs - proj * u_hat))
            cos_v = (proj / n_obs) if n_obs >= 3.0 else -1.0
            collapsed = n_obs < 0.45 * n_pred
            inverted = cos_v < 0.20
            exploded = n_obs > max(2.35 * n_pred, n_pred + 48.0)
            perp_bad = perp > max(22.0, 0.60 * n_pred)
            broken = collapsed or inverted or exploded or perp_bad
            scale_healthy = (
                (not broken)
                and (cos_v >= 0.45)
                and (0.48 * n_pred <= n_obs <= max(2.25 * n_pred, n_pred + 42.0))
                and (perp <= max(20.0, 0.50 * n_pred))
            )
            scale_pen = max(0.0, 0.55 * n_pred - n_obs) + max(0.0, n_obs - max(2.0 * n_pred, n_pred + 36.0))
            inv_pen = max(0.0, (0.45 - cos_v) * n_pred)
            return {
                "broken": broken,
                "scale_healthy": scale_healthy,
                "score": float(perp + scale_pen + inv_pen),
                "cos": float(cos_v),
                "perp": float(perp),
            }

        # Step 1: Perspective-invariant cross-view epipolar audit on W-to-TCP (requires k >= 3)
        if k >= 3:
            dw_pred4 = self._scaled_lever_offset(J_tcp, levers[2])
            dw_pred = (dw_pred4[0:2], dw_pred4[2:4])

            def _view_tip_tcp(pts_v: np.ndarray, vis_v: np.ndarray, v_idx: int) -> Optional[np.ndarray]:
                sl = slice(0, 2) if v_idx == 0 else slice(2, 4)
                tips = [pts_v[i] - self._scaled_lever_offset(J_tcp, levers[i])[sl] for i in (0, 1) if vis_v[i] > 0.20]
                if not tips:
                    return None
                return np.mean(np.asarray(tips), axis=0)

            tip1 = _view_tip_tcp(pts1, vis1, 0)
            tip2 = _view_tip_tcp(pts2, vis2, 1)
            if tip1 is not None and tip2 is not None and vis1[2] > 0.20 and vis2[2] > 0.20:
                dw_obs1 = pts1[2] - tip1
                dw_obs2 = pts2[2] - tip2
                g1 = _geom_check(dw_obs1, dw_pred[0])
                g2 = _geom_check(dw_obs2, dw_pred[1])
                dw_obs_norm4 = np.concatenate([
                    dw_obs1 / max(float(self._view_scale[0]), 0.35),
                    dw_obs2 / max(float(self._view_scale[1]), 0.35),
                ])
                epi = epipolar_consistency_check(J_tcp, dw_obs_norm4, tau_epi=0.28, min_disp_pixels=10.0, min_abs_epi_px=14.0)
                need_fix = bool(g1["broken"]) or bool(g2["broken"]) or (
                    (not epi.is_consistent) and not (bool(g1["scale_healthy"]) and bool(g2["scale_healthy"]))
                )
                if need_fix:
                    bad_views: list[int] = []
                    if bool(g1["broken"]):
                        bad_views.append(0)
                    if bool(g2["broken"]):
                        bad_views.append(1)
                    if not bad_views:
                        s1 = float(g1["score"])
                        s2 = float(g2["score"])
                        bad_views.append(0 if s1 >= s2 else 1)
                    for bv in bad_views:
                        pts_b = pts1 if bv == 0 else pts2
                        vis_b = vis1 if bv == 0 else vis2
                        m_b = m1 if bv == 0 else m2
                        pr_b = pred1 if bv == 0 else pred2
                        # Decide whether W drifted or L/R drifted
                        w_culprit = False
                        if pr_b is not None:
                            tip_errs = [float(np.linalg.norm(pts_b[i] - pr_b[i])) for i in (0, 1) if vis_b[i] > 0.20]
                            e_tips = float(np.mean(tip_errs)) if tip_errs else 999.0
                            e_w = float(np.linalg.norm(pts_b[2] - pr_b[2]))
                            w_culprit = e_w > 1.35 * e_tips + 6.0
                        else:
                            mh, mw = m_b[2].shape[:2]
                            any_in_w = any(
                                vis_b[i] > 0.20 and bool(m_b[2][
                                    int(np.clip(round(float(pts_b[i, 1])), 0, mh - 1)),
                                    int(np.clip(round(float(pts_b[i, 0])), 0, mw - 1)),
                                ])
                                for i in (0, 1)
                            )
                            dw_b = dw_obs1 if bv == 0 else dw_obs2
                            w_culprit = (not any_in_w) and (
                                float(np.linalg.norm(dw_b)) > max(1.75 * float(np.linalg.norm(dw_pred[bv])), float(np.linalg.norm(dw_pred[bv])) + 30.0)
                            )
                        if w_culprit:
                            vis_b[2] = 0.0
                        else:
                            vis_b[0] = 0.0
                            vis_b[1] = 0.0
                        self.cross_view_audit_fixes += 1

        # Step 2: Per-view rigid-hand consensus TCP from all healthy visible landmarks
        tcp_out = np.zeros(4, dtype=np.float64)
        vis_out = np.zeros(4, dtype=np.float64)
        for v_idx, (pts_v, vis_v) in enumerate(((pts1, vis1), (pts2, vis2))):
            sl = slice(0, 2) if v_idx == 0 else slice(2, 4)
            ids = [i for i in range(k) if vis_v[i] > 0.20]
            if not ids:
                tcp_out[sl] = 0.5 * (pts_v[0] + pts_v[1]) if k >= 2 else pts_v[0]
                vis_out[sl] = 0.0
                continue
            votes = {i: pts_v[i] - self._scaled_lever_offset(J_tcp, levers[i])[sl] for i in ids}
            # Scale-aware 3-landmark outlier rejection (never drops healthy W under pure perspective scaling!)
            if len(ids) == 3:
                d01 = float(np.linalg.norm(votes[0] - votes[1]))
                d02 = float(np.linalg.norm(votes[0] - votes[2]))
                d12 = float(np.linalg.norm(votes[1] - votes[2]))
                dw_pred_v = self._scaled_lever_offset(J_tcp, levers[2])[sl]
                n_pred_w = float(np.linalg.norm(dw_pred_v))
                out_thr = max(24.0, 0.55 * n_pred_w)
                outlier: Optional[int] = None
                if d01 <= 16.0 and d02 > out_thr and d12 > out_thr:
                    gw = _geom_check(pts_v[2] - 0.5 * (pts_v[0] + pts_v[1]), dw_pred_v)
                    if not bool(gw["scale_healthy"]):
                        outlier = 2
                elif d02 <= 16.0 and d01 > out_thr and d12 > out_thr:
                    outlier = 1
                elif d12 <= 16.0 and d01 > out_thr and d02 > out_thr:
                    outlier = 0
                if outlier is not None:
                    vis_v[outlier] = 0.0
                    ids = [i for i in ids if i != outlier]
                    self.cross_view_audit_fixes += 1

            # When both fingertips L & R are healthy, their midpoint is EXACT & 100% invariant to J_tcp scale!
            if (0 in ids) and (1 in ids):
                tcp_v = 0.5 * (pts_v[0] + pts_v[1])
                tcp_out[sl] = tcp_v
                vis_out[sl] = float(max(vis_v[0], vis_v[1]))
                # Smoothly track live per-view perspective scale s_v from healthy (W - TCP) vs raw J_tcp @ r_W
                if k >= 3 and (2 in ids):
                    dw_raw = (J_tcp @ levers[2])[sl]
                    n_raw = float(np.linalg.norm(dw_raw))
                    dw_obs = pts_v[2] - tcp_v
                    n_obs = float(np.linalg.norm(dw_obs))
                    if n_raw >= 10.0 and n_obs >= 5.0:
                        cos_raw = float(np.dot(dw_obs, dw_raw) / (n_obs * n_raw))
                        ratio = n_obs / n_raw
                        if cos_raw >= 0.70 and 0.55 <= ratio <= 2.30:
                            self._view_scale[v_idx] = float(
                                np.clip(0.75 * float(self._view_scale[v_idx]) + 0.25 * ratio, 0.55, 2.25)
                            )
            else:
                # One or both fingertips occluded: seamlessly anchor fingertip TCP from healthy sibling / palm W!
                w_arr = np.array([float(vis_v[i]) for i in ids], dtype=np.float64)
                v_arr = np.asarray([votes[i] for i in ids], dtype=np.float64)
                tcp_out[sl] = np.average(v_arr, axis=0, weights=w_arr)
                vis_out[sl] = float(np.max(w_arr))
        return tcp_out, vis_out

    def update(self, batch: CameraBatch) -> TrackingState:
        assert self._stream1 is not None and self._stream2 is not None
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._init_areas1 is not None and self._init_areas2 is not None
        assert self._max_pair1 is not None and self._max_pair2 is not None
        assert self._init_pts1 is not None and self._init_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None

        pred1, pred2 = self._pending_pred1, self._pending_pred2
        du1, du2 = self._pending_du1, self._pending_du2
        self._pending_pred1 = None
        self._pending_pred2 = None
        self._pending_du1 = None
        self._pending_du2 = None
        self._pending_rot_rad = 0.0

        # Skip redundant GPU passes when called twice on an unchanged frame (e.g. probe start/end)
        if self._last_img1 is not None:
            d1 = float(np.max(np.abs(self._last_img1.astype(np.int16) - batch.view1.astype(np.int16))))
            d2 = float(np.max(np.abs(self._last_img2.astype(np.int16) - batch.view2.astype(np.int16))))
            if d1 < 2.0 and d2 < 2.0:
                return self._pack()

        if self._dual_out_dict is not None:
            (pts1, vis1, m1, clean1), (pts2, vis2, m2, clean2) = self._update_dual_views_batched(
                batch, pred1, pred2, du1, du2
            )
        else:
            if self._use_batch_compile_enc:
                enc1, enc2 = self._encode_dual_views(batch.view1, batch.view2)
            else:
                enc1 = enc2 = None

            pts1, vis1, m1, clean1 = self._update_single_view(
                self._stream1,
                batch.view1,
                self._last_img1,
                self._last_pts1,
                self._last_vis1,
                self._init_areas1,
                self._max_pair1,
                self._init_pts1,
                pred1,
                du1,
                area_scale=self._current_area_scale(0),
                pre_encoded=enc1,
            )
            pts2, vis2, m2, clean2 = self._update_single_view(
                self._stream2,
                batch.view2,
                self._last_img2,
                self._last_pts2,
                self._last_vis2,
                self._init_areas2,
                self._max_pair2,
                self._init_pts2,
                pred2,
                du2,
                area_scale=self._current_area_scale(1),
                pre_encoded=enc2,
            )

        # Cross-view SVD epipolar audit + rigid-hand consensus TCP (v9.8.2)
        self._rigid_tcp_px, self._rigid_tcp_vis = self._cross_view_audit_and_consensus(
            pts1, vis1, m1, pts2, vis2, m2, pred1, pred2
        )

        self._last_pts1, self._last_vis1, self.last_masks1 = pts1, vis1, m1
        self._last_pts2, self._last_vis2, self.last_masks2 = pts2, vis2, m2

        # Maintain drift-free kinematic anchor `_kin_pts` even across long occlusions:
        # if a landmark is occluded while rigid consensus TCP is healthy (e.g. from palm W),
        # lock `_kin_pts[i]` directly to `rigid_tcp + s_v * (J_tcp @ r_i)` instead of open-loop prediction!
        if self._kin_pts1 is not None and self._kin_pts2 is not None:
            have_rig = (
                self.rigid_3pt_guard
                and self._rigid_tcp_px is not None
                and self._rigid_tcp_vis is not None
                and self._last_J_tcp is not None
                and self._lever_3d is not None
            )
            for i in range(self._n_kpts):
                off_i = self._scaled_lever_offset(self._last_J_tcp, self._lever_3d[i]) if have_rig else None
                if vis1[i] >= 0.25:
                    self._kin_pts1[i] = pts1[i]
                elif have_rig and off_i is not None and float(self._rigid_tcp_vis[0]) >= 0.20:
                    self._kin_pts1[i] = self._rigid_tcp_px[0:2] + off_i[0:2]
                elif pred1 is not None:
                    self._kin_pts1[i] = pred1[i]

                if vis2[i] >= 0.25:
                    self._kin_pts2[i] = pts2[i]
                elif have_rig and off_i is not None and float(self._rigid_tcp_vis[2]) >= 0.20:
                    self._kin_pts2[i] = self._rigid_tcp_px[2:4] + off_i[2:4]
                elif pred2 is not None:
                    self._kin_pts2[i] = pred2[i]

        # Gently EMA-refresh rigid 3D lever arms ONLY on crisp, un-prompted Pass-1 frames
        if clean1 and clean2 and self._last_J_tcp is not None:
            self._init_or_refresh_levers(
                self._last_J_tcp, pts1, pts2, vis1, vis2, gripper_width_m=self._last_grip_w_m, ema=True
            )

        self._last_img1, self._last_img2 = batch.view1.copy(), batch.view2.copy()
        return self._pack()

    def _pack(self) -> TrackingState:
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None
        pixels = np.concatenate([self._last_pts1.reshape(-1), self._last_pts2.reshape(-1)])
        v1 = np.clip(self._last_vis1, 0.0, 1.0)
        v2 = np.clip(self._last_vis2, 0.0, 1.0)
        vis = np.concatenate([np.repeat(v1, 2), np.repeat(v2, 2)])
        return TrackingState(
            pixels=pixels.astype(np.float64),
            visibility=vis.astype(np.float64),
            rigid_tcp_pixels=(None if self._rigid_tcp_px is None else self._rigid_tcp_px.copy()),
            rigid_tcp_visibility=(None if self._rigid_tcp_vis is None else self._rigid_tcp_vis.copy()),
        )


class GroundTruthNoisyTracker(BaseMultiViewTracker):
    """Controlled-noise tracker for simulation benchmarks & Theorem 1/2/3 verification.

    Reads exact 2D keypoint projections from a simulation environment (still exposing ZERO
    camera parameters to Wiggle-to-Click!) and adds exact Gaussian pixel noise N(0, sigma_pix^2)
    plus simulated camera occlusion visibility masks.
    """

    def __init__(
        self,
        env,
        mode: str = "fingertips",  # "fingertips" (4-DoF), "tool_tip" (3-DoF), "tcp" (3-DoF)
        sigma_pix: float = 0.35,
        seed: int = 0,
    ):
        self.env = env
        self.mode = mode
        self.sigma_pix = sigma_pix
        self.rng = np.random.default_rng(seed)

    def initialize(
        self,
        batch: CameraBatch,
        kpts_view1: np.ndarray,
        kpts_view2: np.ndarray,
    ) -> TrackingState:
        return self.update(batch)

    def update(self, batch: CameraBatch) -> TrackingState:
        pixels, vis = self.env.get_true_tracked_pixels(mode=self.mode)
        if self.sigma_pix > 0.0:
            pixels = pixels + self.rng.normal(0.0, self.sigma_pix, size=pixels.shape)
        return TrackingState(pixels=pixels.astype(np.float64), visibility=vis.astype(np.float64))
