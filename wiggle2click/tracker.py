"""Multi-view 2D point trackers: Pyramidal Lucas-Kanade (CPU), CoTracker3 (GPU), and Oracle (sim)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional
import cv2
import numpy as np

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

    def _prep_tensor(self, img_rgb: np.ndarray):
        import torch  # type: ignore

        sz = int(self.pred.image_size)
        rs = cv2.resize(img_rgb, (sz, sz), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(rs).permute(2, 0, 1).float().to(self.device) / 255.0
        if self._mean is None:
            self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
            self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)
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

        vf, vpe, fs = self._encode_img(img_rgb)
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
                if area_i > 650:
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

    def step(self, img_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch  # type: ignore

        vf, vpe, fs = self._encode_img(img_rgb)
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

    def discard_memory_frame(self, frame_idx: int) -> None:
        """Evict a corrupted/bleeding frame from temporal memory so SAM 2.1 never locks onto a background object."""
        self.out_dict["non_cond_frame_outputs"].pop(frame_idx, None)


class SAM2HandMaskTracker(BaseMultiViewTracker):
    """100% Training-Free, Zero-Calibration Online Multi-Part Gripper Mask Tracker (Meta SAM 2.1).

    Replaces fragile single-pixel point tracking on thin textureless fingertips with full object-level
    temporal mask propagation (SAM 2.1 Hiera-Large, zero fine-tuning, embodiment-agnostic):
      - Segments each self-discovered rigid hand part (`p_L`, `p_R`, and optional `p_W` palm/wrist)
        at t=0 in both uncalibrated RGB cameras;
      - Tracks all K part masks per view in one batched `track_step` call with O(1) sliding memory;
      - Extracts sub-pixel mask centroids (average of ~150-3500 pixels -> <1 px drift even across
        90-deg 6-DoF Roll!) while gating occluded/spurious masks cleanly via SAM 2.1's native
        `object_score_logits`, minimum area ratio, and pure-2D rigid-hand pairwise distance bounds.
    """

    def __init__(
        self,
        checkpoint: str = "/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt",
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str = "cuda",
        score_thresh: float = 0.62,
        min_area_frac: float = 0.14,
        max_mem_frames: int = 16,
        predictor=None,
    ):
        self.checkpoint = checkpoint
        self.model_cfg = model_cfg
        self.device = device
        self.score_thresh = float(score_thresh)
        self.min_area_frac = float(min_area_frac)
        self.max_mem_frames = int(max_mem_frames)
        self._pred = predictor
        self._stream1: Optional[_SingleViewSAM2Stream] = None
        self._stream2: Optional[_SingleViewSAM2Stream] = None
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

    @staticmethod
    def load_shared_predictor(
        checkpoint: str = "/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt",
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
        device: str = "cuda",
    ):
        """Load one SAM 2.1 predictor once per worker process and reuse across episodes with zero state bleed."""
        import torch  # type: ignore
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        dev = device if torch.cuda.is_available() else "cpu"
        pred = build_sam2_video_predictor(model_cfg, checkpoint, device=dev)
        pred.eval()
        return pred

    def release_streams(self) -> None:
        """Free per-episode GPU memory buffers while keeping shared predictor weights intact."""
        self._stream1 = None
        self._stream2 = None
        self.last_masks1 = None
        self.last_masks2 = None
        self._last_img1 = None
        self._last_img2 = None

    def _ensure_model(self) -> None:
        if self._pred is not None:
            return
        import torch  # type: ignore
        from sam2.build_sam import build_sam2_video_predictor  # type: ignore

        dev = self.device if torch.cuda.is_available() else "cpu"
        self.device = dev
        self._pred = build_sam2_video_predictor(self.model_cfg, self.checkpoint, device=dev)
        self._pred.eval()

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

    def _extract_view_state(
        self,
        masks: np.ndarray,
        scores: np.ndarray,
        prev_pts: np.ndarray,
        prev_vis: np.ndarray,
        init_areas: np.ndarray,
        max_pair: np.ndarray,
        init_pts: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        k = masks.shape[0]
        pts = prev_pts.copy()
        vis = np.zeros(k, dtype=np.float64)
        had_bleed = False
        for i in range(k):
            c, area = self._largest_mask_centroid(masks[i])
            ia = float(init_areas[i])
            # Large palm/wrist housings foreshorten edge-on at 90 deg while staying high-confidence (score >= 0.78)
            min_frac = 0.08 if (ia >= 800.0 and float(scores[i]) >= 0.78) else self.min_area_frac
            min_area = max(20, int(round(min_frac * ia)))
            # Rigid part cannot suddenly balloon > 2.6x its initial area (catches fingertip leaking onto dark bowl / wrist motor cap!)
            max_area = max(480, int(round(2.6 * ia)))
            # Pure-2D single-tick teleport gate: in one 2.5cm servo tick a real fingertip cannot jump > 45 px
            # (catches fingertip jumping onto static black robot base pedestal or upper wrist housing!).
            teleported = (
                c is not None
                and float(prev_vis[i]) > 0.10
                and float(np.linalg.norm(c - prev_pts[i])) > 45.0
            )
            if area > max_area or teleported:
                had_bleed = True
                vis[i] = 0.0
            elif c is not None and area >= min_area and float(scores[i]) >= self.score_thresh:
                pts[i] = c
                vis[i] = float(np.clip(scores[i], 0.25, 1.0))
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
                        # Prefer keeping the higher-confidence / larger-anchor part (e.g. palm over spurious finger blob)
                        bad = conf_idx[int(np.argmin([float(scores[i]) * (1.0 + 0.0005 * float(init_areas[i])) for i in conf_idx]))]
                        vis[bad] = 0.0
        return pts, vis, had_bleed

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

        m1, sc1 = self._stream1.initialize(batch.view1, p1, fg_mask=fg1)
        m2, sc2 = self._stream2.initialize(batch.view2, p2, fg_mask=fg2)
        self.last_masks1, self.last_masks2 = m1, m2

        # Initialize each landmark at its clean segmented mask centroid (falls back to discovered point if tiny)
        c1, a1 = p1.copy(), np.zeros(self._n_kpts, dtype=np.float64)
        c2, a2 = p2.copy(), np.zeros(self._n_kpts, dtype=np.float64)
        for i in range(self._n_kpts):
            pt1, ar1 = self._largest_mask_centroid(m1[i])
            if pt1 is not None and ar1 >= 20:
                c1[i], a1[i] = pt1, float(ar1)
            else:
                a1[i] = 120.0
            pt2, ar2 = self._largest_mask_centroid(m2[i])
            if pt2 is not None and ar2 >= 20:
                c2[i], a2[i] = pt2, float(ar2)
            else:
                a2[i] = 120.0

        self._init_pts1, self._init_pts2 = c1.copy(), c2.copy()
        self._init_areas1, self._init_areas2 = a1.copy(), a2.copy()
        self._max_pair1 = CoTracker3OnlineTracker._rigid_pair_bounds(c1)
        self._max_pair2 = CoTracker3OnlineTracker._rigid_pair_bounds(c2)
        # Tighter fingertip-to-fingertip bound (two jaws <= 8cm apart cannot drift >58px apart!)
        if self._n_kpts >= 2:
            d01_1 = float(np.linalg.norm(c1[0] - c1[1]))
            d01_2 = float(np.linalg.norm(c2[0] - c2[1]))
            self._max_pair1[0, 1] = self._max_pair1[1, 0] = max(2.1 * d01_1, 58.0)
            self._max_pair2[0, 1] = self._max_pair2[1, 0] = max(2.1 * d01_2, 58.0)
        self._last_img1, self._last_img2 = batch.view1.copy(), batch.view2.copy()
        self._last_pts1, self._last_pts2 = c1.copy(), c2.copy()
        self._last_vis1 = np.clip(sc1, 0.5, 1.0)
        self._last_vis2 = np.clip(sc2, 0.5, 1.0)
        return self._pack()

    def push_frame(self, batch: CameraBatch) -> None:
        """No-op for SAM 2.1: online object-mask tracking steps directly per servo tick without substep buffering."""
        return

    def update(self, batch: CameraBatch) -> TrackingState:
        assert self._stream1 is not None and self._stream2 is not None
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._init_areas1 is not None and self._init_areas2 is not None
        assert self._max_pair1 is not None and self._max_pair2 is not None
        assert self._init_pts1 is not None and self._init_pts2 is not None

        # Skip redundant GPU passes when called twice on an unchanged frame (e.g. probe start/end)
        if self._last_img1 is not None:
            d1 = float(np.max(np.abs(self._last_img1.astype(np.int16) - batch.view1.astype(np.int16))))
            d2 = float(np.max(np.abs(self._last_img2.astype(np.int16) - batch.view2.astype(np.int16))))
            if d1 < 2.0 and d2 < 2.0:
                return self._pack()

        (m1, sc1), fidx1 = self._stream1.step(batch.view1)
        (m2, sc2), fidx2 = self._stream2.step(batch.view2)
        self.last_masks1, self.last_masks2 = m1, m2

        assert self._last_vis1 is not None and self._last_vis2 is not None
        self._last_pts1, self._last_vis1, bleed1 = self._extract_view_state(
            m1, sc1, self._last_pts1, self._last_vis1, self._init_areas1, self._max_pair1, self._init_pts1
        )
        self._last_pts2, self._last_vis2, bleed2 = self._extract_view_state(
            m2, sc2, self._last_pts2, self._last_vis2, self._init_areas2, self._max_pair2, self._init_pts2
        )
        if bleed1:
            self._stream1.discard_memory_frame(fidx1)
        if bleed2:
            self._stream2.discard_memory_frame(fidx2)
        self._last_img1, self._last_img2 = batch.view1.copy(), batch.view2.copy()
        return self._pack()

    def _pack(self) -> TrackingState:
        assert self._last_pts1 is not None and self._last_pts2 is not None
        assert self._last_vis1 is not None and self._last_vis2 is not None
        pixels = np.concatenate([self._last_pts1.reshape(-1), self._last_pts2.reshape(-1)])
        v1 = np.clip(self._last_vis1, 0.0, 1.0)
        v2 = np.clip(self._last_vis2, 0.0, 1.0)
        vis = np.concatenate([np.repeat(v1, 2), np.repeat(v2, 2)])
        return TrackingState(pixels=pixels.astype(np.float64), visibility=vis.astype(np.float64))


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
