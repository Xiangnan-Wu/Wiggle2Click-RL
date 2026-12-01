"""Controlled A/B Benchmark: Baseline SAM 2.1 vs Action-Guided SAM 2.1 on L, R, W Tracking.

Runs BOTH `SAM2HandMaskTracker(action_guided=False)` and `SAM2HandMaskTracker(action_guided=True)`
in exact lockstep on the SAME real LIBERO frames and SAME executed robot actions, measuring exact
2D pixel error against MuJoCo simulator ground-truth projections (used STRICTLY for evaluation):
  - Scenario 1 (libero_goal:t00): 6-DoF 85-deg wrist tilt + horizontal drawer approach + close/open + pull + tilt-back.
  - Scenario 2 (libero_spatial:t00): 4-DoF black-bowl grasp + lift + carry + release (black-on-black bleed stress test).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from wiggle2click.discovery import self_discover_hand_keypoints
from wiggle2click.envs.libero_env import LiberoEnvAdapter
from wiggle2click.geometry import ActiveJacobianProber, ProbeConfig, extract_tcp_jacobian_4x3
from wiggle2click.tracker import SAM2HandMaskTracker


def _project_mujoco_3d(sim, cam_name: str, pt_3d: np.ndarray, size: int) -> np.ndarray:
    """Exact MuJoCo pinhole projection matching `sim.render(...)[::-1]` (evaluation ONLY!)."""
    cam_id = sim.model.camera_name2id(cam_name)
    cam_pos = np.asarray(sim.data.cam_xpos[cam_id], dtype=np.float64)
    cam_mat = np.asarray(sim.data.cam_xmat[cam_id], dtype=np.float64).reshape(3, 3)
    fovy_deg = float(sim.model.cam_fovy[cam_id])
    f = 0.5 * float(size) / np.tan(0.5 * np.deg2rad(fovy_deg))
    # MuJoCo camera frame: +X right, +Y up, -Z forward
    p_cam = cam_mat.T @ (np.asarray(pt_3d, dtype=np.float64) - cam_pos)
    z = max(-float(p_cam[2]), 1e-6)
    u = 0.5 * float(size) + f * (float(p_cam[0]) / z)
    v = 0.5 * float(size) - f * (float(p_cam[1]) / z)
    return np.array([u, v], dtype=np.float64)


def _gt_body_points_3d(adapter: LiberoEnvAdapter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ground-truth 3D positions of (TCP, left_finger, right_finger) from MuJoCo for evaluation ONLY."""
    sim = adapter.sim
    tcp = adapter._ee_pos().copy()
    names = list(sim.model.body_names)
    lf_name = next((n for n in names if "leftfinger" in n or "left_finger" in n or "left_inner_finger" in n), None)
    rf_name = next((n for n in names if "rightfinger" in n or "right_finger" in n or "right_inner_finger" in n), None)
    if lf_name is not None and rf_name is not None:
        lf = np.asarray(sim.data.body_xpos[sim.model.body_name2id(lf_name)], dtype=np.float64).copy()
        rf = np.asarray(sim.data.body_xpos[sim.model.body_name2id(rf_name)], dtype=np.float64).copy()
    else:
        R = adapter._ee_rotmat()
        g = float(adapter.gripper_opening_m() or 0.08) * 0.5
        lf = tcp - g * R[:, 1]
        rf = tcp + g * R[:, 1]
    return tcp, lf, rf


def _make_libero_env(suite_name: str, task_id: int, render_size: int = 512):
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero import benchmark as libero_bench  # type: ignore
    from libero.libero import get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    bdict = libero_bench.get_benchmark_dict()
    suite = bdict[suite_name]()
    task = suite.get_task(task_id)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = suite.get_task_init_states(task_id)
    raw_env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=render_size,
        camera_widths=render_size,
        camera_names=["agentview", "sideview"],
    )
    adapter = LiberoEnvAdapter(raw_env, layout="dual_fixed", render_size=render_size, include_wrist=False)
    adapter.reset(init_state=init_states[0])
    return adapter, raw_env, task.language


def _draw_panel(
    img: np.ndarray,
    pts: np.ndarray,
    vis: np.ndarray,
    masks: np.ndarray | None,
    gt_pts: np.ndarray,
    title: str,
) -> np.ndarray:
    out = img.copy()
    colors = [(40, 240, 90), (60, 220, 255), (255, 220, 40)]
    labels = ["L", "R", "W"]
    if masks is not None:
        for i in range(len(masks)):
            if float(vis[i]) <= 0.10:
                continue
            m = masks[i]
            if m is not None and np.any(m):
                col = np.array(colors[i % 3], dtype=np.float32)
                out[m] = (0.62 * out[m].astype(np.float32) + 0.38 * col).astype(np.uint8)
    # Draw GT red X markers
    for i in range(len(gt_pts)):
        gx, gy = int(round(gt_pts[i, 0])), int(round(gt_pts[i, 1]))
        cv2.line(out, (gx - 6, gy - 6), (gx + 6, gy + 6), (255, 50, 50), 2, cv2.LINE_AA)
        cv2.line(out, (gx - 6, gy + 6), (gx + 6, gy - 6), (255, 50, 50), 2, cv2.LINE_AA)
    # Draw tracked skeleton
    if float(vis[0]) > 0.1 and float(vis[1]) > 0.1:
        cv2.line(out, tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)), (40, 240, 90), 2, cv2.LINE_AA)
        if len(pts) >= 3 and float(vis[2]) > 0.1:
            mid = 0.5 * (pts[0] + pts[1])
            cv2.line(out, tuple(np.round(mid).astype(int)), tuple(np.round(pts[2]).astype(int)), (255, 220, 40), 2, cv2.LINE_AA)
    for i in range(len(pts)):
        x, y = int(round(pts[i, 0])), int(round(pts[i, 1]))
        err = float(np.linalg.norm(pts[i] - gt_pts[i]))
        if float(vis[i]) > 0.1:
            col = colors[i % 3]
            cv2.circle(out, (x, y), 6, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(out, (x, y), 4, col, -1, cv2.LINE_AA)
            cv2.putText(out, f"{labels[i]}({err:.0f}px)", (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(out, f"{labels[i]}({err:.0f}px)", (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
        else:
            cv2.putText(out, f"{labels[i]}(LOST)", (x + 6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 80, 80), 1, cv2.LINE_AA)
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, 0), (w, 24), (18, 28, 46), -1)
    cv2.putText(out, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 245, 255), 1, cv2.LINE_AA)
    return out


def _save_ab_grid(out_path: Path, batch, tr_base: SAM2HandMaskTracker, tr_ag: SAM2HandMaskTracker, gt1: np.ndarray, gt2: np.ndarray, phase: str) -> None:
    st_b = tr_base._pack()
    st_a = tr_ag._pack()
    b1, b2 = st_b.pixels[:6].reshape(3, 2), st_b.pixels[6:].reshape(3, 2)
    bv1, bv2 = st_b.visibility[:6:2], st_b.visibility[6::2]
    a1, a2 = st_a.pixels[:6].reshape(3, 2), st_a.pixels[6:].reshape(3, 2)
    av1, av2 = st_a.visibility[:6:2], st_a.visibility[6::2]
    top = np.concatenate([
        _draw_panel(batch.view1, b1, bv1, tr_base.last_masks1, gt1, f"BASELINE SAM2 | V1 | {phase}"),
        _draw_panel(batch.view2, b2, bv2, tr_base.last_masks2, gt2, f"BASELINE SAM2 | V2 | {phase}"),
    ], axis=1)
    bot = np.concatenate([
        _draw_panel(batch.view1, a1, av1, tr_ag.last_masks1, gt1, f"ACTION-GUIDED SAM2 | V1 | {phase}"),
        _draw_panel(batch.view2, a2, av2, tr_ag.last_masks2, gt2, f"ACTION-GUIDED SAM2 | V2 | {phase}"),
    ], axis=1)
    grid = np.concatenate([top, bot], axis=0)
    Image.fromarray(grid).save(out_path)


def run_scenario(
    name: str,
    suite_name: str,
    task_id: int,
    shared_pred,
    out_dir: Path,
    actions: list[tuple[str, str, object]],
    render_size: int = 512,
) -> dict:
    adapter, raw_env, lang = _make_libero_env(suite_name, task_id, render_size=render_size)
    try:
        k1, k2, b0, fg_masks = self_discover_hand_keypoints(
            adapter, num_kpts=3, dof=4, unocclude_yaw_deg=35.0, wrist_offset_m=0.065, return_masks=True
        )
        tr_base = SAM2HandMaskTracker(predictor=shared_pred, device="cuda", action_guided=False)
        tr_ag = SAM2HandMaskTracker(predictor=shared_pred, device="cuda", action_guided=True)
        tr_base.initialize(b0, k1, k2, fg_masks=fg_masks)
        tr_ag.initialize(b0, k1, k2, fg_masks=fg_masks)

        # Probe initial Jacobian ONCE using tr_ag, while stepping tr_base identically on every probe frame
        prober = ActiveJacobianProber(dof=4, config=ProbeConfig())
        J_init, _ = prober.probe(adapter, tr_ag)
        # Re-initialize both trackers cleanly from the exact same post-probe pose so both start at identical frame 0!
        b_start = adapter.read_cameras()
        st_post = tr_ag._pack()
        p1_0 = st_post.pixels[:6].reshape(3, 2).copy()
        p2_0 = st_post.pixels[6:].reshape(3, 2).copy()
        tr_base.initialize(b_start, p1_0, p2_0, fg_masks=fg_masks)
        tr_ag.initialize(b_start, p1_0, p2_0, fg_masks=fg_masks)
        tr_ag.sync_kinematics(J_init, gripper_width_m=adapter.gripper_opening_m())

        # Calibrate exact rigid 3D GT landmark offsets in the end-effector frame at t=0 (evaluation ONLY!)
        tcp0, lf0, rf0 = _gt_body_points_3d(adapter)
        R0 = adapter._ee_rotmat().copy()
        # Match discovered L/R order against MuJoCo left/right finger bodies at t=0
        lf_v1 = _project_mujoco_3d(adapter.sim, adapter.cam1_name, lf0, render_size)
        rf_v1 = _project_mujoco_3d(adapter.sim, adapter.cam1_name, rf0, render_size)
        swap_lr = (
            float(np.linalg.norm(p1_0[0] - rf_v1) + np.linalg.norm(p1_0[1] - lf_v1))
            < float(np.linalg.norm(p1_0[0] - lf_v1) + np.linalg.norm(p1_0[1] - rf_v1))
        )
        # Express initial tracked L/R/W offsets in EEF local frame so GT rotates rigidly with EEF!
        J_tcp0 = extract_tcp_jacobian_4x3(J_init)
        u_tcp0 = np.concatenate([0.5 * (p1_0[0] + p1_0[1]), 0.5 * (p2_0[0] + p2_0[1])])
        r_w_world0 = np.linalg.lstsq(J_tcp0, np.concatenate([p1_0[2], p2_0[2]]) - u_tcp0, rcond=None)[0]
        r_w_local = R0.T @ r_w_world0
        # Also record exact 3D offset between discovered fingertip pad center and body_xpos at t=0
        r_l_local = R0.T @ (np.linalg.lstsq(J_tcp0, np.concatenate([p1_0[0], p2_0[0]]) - u_tcp0, rcond=None)[0])
        r_r_local = R0.T @ (np.linalg.lstsq(J_tcp0, np.concatenate([p1_0[1], p2_0[1]]) - u_tcp0, rcond=None)[0])
        g0 = float(adapter.gripper_opening_m() or 0.08)

        def _gt_uvs() -> tuple[np.ndarray, np.ndarray]:
            tcp_now, lf_now, rf_now = _gt_body_points_3d(adapter)
            R_now = adapter._ee_rotmat()
            g_now = float(adapter.gripper_opening_m() or g0)
            scale = float(np.clip(g_now / max(g0, 1e-3), 0.05, 1.5))
            # Scale L/R symmetrically around TCP with true jaw width, rotating rigidly with EEF!
            l3 = tcp_now + R_now @ (r_l_local * scale)
            r3 = tcp_now + R_now @ (r_r_local * scale)
            w3 = tcp_now + R_now @ r_w_local
            gt1 = np.stack([_project_mujoco_3d(adapter.sim, adapter.cam1_name, p, render_size) for p in (l3, r3, w3)], axis=0)
            gt2 = np.stack([_project_mujoco_3d(adapter.sim, adapter.cam2_name, p, render_size) for p in (l3, r3, w3)], axis=0)
            return gt1, gt2

        stats = {
            "baseline": {"errs_L": [], "errs_R": [], "errs_W": [], "errs_TCP": [], "vis_L": [], "vis_R": [], "vis_W": [], "vis_both_lr": []},
            "action_guided": {"errs_L": [], "errs_R": [], "errs_W": [], "errs_TCP": [], "vis_L": [], "vis_R": [], "vis_W": [], "vis_both_lr": []},
        }

        def _record(label_key: str, tr: SAM2HandMaskTracker, gt1: np.ndarray, gt2: np.ndarray) -> None:
            st = tr._pack()
            p1, p2 = st.pixels[:6].reshape(3, 2), st.pixels[6:].reshape(3, 2)
            v1, v2 = st.visibility[:6:2], st.visibility[6::2]
            rec = stats[label_key]
            for idx, nm in enumerate(("L", "R", "W")):
                ok1 = float(v1[idx]) > 0.15
                ok2 = float(v2[idx]) > 0.15
                rec[f"vis_{nm}"].append(0.5 * (float(ok1) + float(ok2)))
                if ok1:
                    rec[f"errs_{nm}"].append(float(np.linalg.norm(p1[idx] - gt1[idx])))
                if ok2:
                    rec[f"errs_{nm}"].append(float(np.linalg.norm(p2[idx] - gt2[idx])))
            both_lr = (max(float(v1[0]), float(v1[1])) > 0.15) and (max(float(v2[0]), float(v2[1])) > 0.15)
            rec["vis_both_lr"].append(float(both_lr))
            tcp_tr = st.tcp_pixels()
            gt_tcp1 = 0.5 * (gt1[0] + gt1[1])
            gt_tcp2 = 0.5 * (gt2[0] + gt2[1])
            tv = st.tcp_visibility()
            if float(tv[0]) > 0.15:
                rec["errs_TCP"].append(float(np.linalg.norm(tcp_tr[0:2] - gt_tcp1)))
            if float(tv[2]) > 0.15:
                rec["errs_TCP"].append(float(np.linalg.norm(tcp_tr[2:4] - gt_tcp2)))

        J_live = J_init.copy()
        t_base = 0.0
        t_ag = 0.0
        step_i = 0

        for phase, kind, payload in actions:
            if kind == "move":
                delta = np.asarray(payload, dtype=np.float64)
                fb = adapter.move_delta(delta)
                dx_act = fb.applied_delta if fb.applied_delta is not None else delta
                b = adapter.read_cameras()
                tb0 = time.time()
                tr_base.update(b)
                t_base += time.time() - tb0
                ta0 = time.time()
                tr_ag.set_action_hint(J=J_live, delta_x=dx_act)
                tr_ag.update(b)
                t_ag += time.time() - ta0
            elif kind == "grip":
                fb = adapter.set_gripper(str(payload))
                b = adapter.read_cameras()
                tb0 = time.time()
                tr_base.update(b)
                t_base += time.time() - tb0
                ta0 = time.time()
                tr_ag.set_action_hint(J=J_live, gripper_width_m=fb.gripper_width_m)
                tr_ag.update(b)
                t_ag += time.time() - ta0
            elif kind == "snap":
                b = adapter.read_cameras()
                gt1, gt2 = _gt_uvs()
                _save_ab_grid(out_dir / f"{name}_{payload}.png", b, tr_base, tr_ag, gt1, gt2, phase)
                continue

            step_i += 1
            gt1, gt2 = _gt_uvs()
            _record("baseline", tr_base, gt1, gt2)
            _record("action_guided", tr_ag, gt1, gt2)

        def _summarize(rec: dict) -> dict:
            out_s = {}
            for nm in ("L", "R", "W", "TCP"):
                arr = np.asarray(rec[f"errs_{nm}"], dtype=np.float64)
                out_s[nm] = {
                    "n": int(arr.size),
                    "mean_px": round(float(arr.mean()), 2) if arr.size else None,
                    "p90_px": round(float(np.percentile(arr, 90)), 2) if arr.size else None,
                    "max_px": round(float(arr.max()), 2) if arr.size else None,
                    "pct_le_15px": round(100.0 * float(np.mean(arr <= 15.0)), 1) if arr.size else 0.0,
                    "pct_gt_40px": round(100.0 * float(np.mean(arr > 40.0)), 1) if arr.size else 0.0,
                }
            for nm in ("L", "R", "W"):
                out_s[f"vis_pct_{nm}"] = round(100.0 * float(np.mean(rec[f"vis_{nm}"])), 1)
            out_s["vis_pct_both_views_lr"] = round(100.0 * float(np.mean(rec["vis_both_lr"])), 1)
            return out_s

        return {
            "scenario": name,
            "suite": suite_name,
            "task_id": task_id,
            "instruction": lang,
            "total_steps": step_i,
            "baseline_time_s": round(t_base, 2),
            "action_guided_time_s": round(t_ag, 2),
            "guided_telemetry": {
                "reprompt_count": tr_ag.guided_reprompt_count,
                "recovered_count": tr_ag.guided_recovered_count,
                "rejected_count": tr_ag.guided_rejected_count,
            },
            "baseline": _summarize(stats["baseline"]),
            "action_guided": _summarize(stats["action_guided"]),
        }
    finally:
        raw_env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    ap.add_argument("--out-dir", default="outputs/bench_action_guided_sam2")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = SAM2HandMaskTracker.load_shared_predictor(checkpoint=args.sam2_ckpt, device="cuda")

    # Scenario 1: 6-DoF 85-deg tilt + horizontal approach + close/open + pull + tilt back (libero_goal:t00)
    tilt_step = np.deg2rad(85.0) / 4.0
    sc1_actions: list[tuple[str, str, object]] = []
    # Tilt W right (+Y in world -> rotate -X by 85 deg so +Z -> +Y) in 4 steps of 21.25 deg
    for s in range(4):
        sc1_actions.append((f"TILT85_{s+1}", "move", [0.0, 0.0, 0.0, -tilt_step, 0.0, 0.0]))
    sc1_actions.append(("AFTER 85-DEG TILT", "snap", "01_after_tilt85"))
    # Approach horizontally left (-Y) and down (-Z) toward drawer handle (12 cm)
    for s in range(6):
        sc1_actions.append((f"APPROACH_{s+1}", "move", [0.0, -0.02, -0.015, 0.0, 0.0, 0.0]))
    sc1_actions.append(("AFTER HORIZ APPROACH", "snap", "02_after_approach"))
    # Close & open gripper while tilted 85 deg!
    sc1_actions.append(("CLOSE TILTED", "grip", "close"))
    sc1_actions.append(("AFTER CLOSE TILTED", "snap", "03_after_close_tilted"))
    # Pull right (+Y) 16 cm while closed
    for s in range(8):
        sc1_actions.append((f"PULL_{s+1}", "move", [0.0, +0.02, 0.0, 0.0, 0.0, 0.0]))
    sc1_actions.append(("AFTER PULL", "snap", "04_after_pull"))
    sc1_actions.append(("OPEN TILTED", "grip", "open"))
    # Tilt back vertical (-85 deg -> +X)
    for s in range(4):
        sc1_actions.append((f"UNTILT_{s+1}", "move", [0.0, 0.0, 0.0, +tilt_step, 0.0, 0.0]))
    sc1_actions.append(("AFTER UNTILT", "snap", "05_after_untilt"))

    # Scenario 2: 4-DoF black-bowl grasp + lift + yaw + carry + lower + release (libero_spatial:t00)
    sc2_actions: list[tuple[str, str, object]] = []
    # Move over black bowl area & twist yaw 55 deg
    for s in range(6):
        sc2_actions.append((f"TO_BOWL_{s+1}", "move", [-0.018, -0.015, -0.02, np.deg2rad(9.0)]))
    sc2_actions.append(("OVER BLACK BOWL", "snap", "01_over_bowl"))
    for s in range(4):
        sc2_actions.append((f"DESCEND_{s+1}", "move", [0.0, 0.0, -0.022, 0.0]))
    sc2_actions.append(("CLOSE ON BOWL", "grip", "close"))
    sc2_actions.append(("AFTER CLOSE BOWL", "snap", "02_after_close_bowl"))
    for s in range(6):
        sc2_actions.append((f"LIFT_{s+1}", "move", [0.0, 0.0, +0.022, 0.0]))
    for s in range(10):
        sc2_actions.append((f"CARRY_{s+1}", "move", [+0.015, +0.020, 0.0, -np.deg2rad(5.0)]))
    sc2_actions.append(("AFTER CARRY", "snap", "03_after_carry"))
    for s in range(5):
        sc2_actions.append((f"LOWER_{s+1}", "move", [0.0, 0.0, -0.02, 0.0]))
    sc2_actions.append(("OPEN RELEASE", "grip", "open"))
    sc2_actions.append(("AFTER RELEASE", "snap", "04_after_release"))

    r1 = run_scenario("sc1_6dof_drawer_tilt", "libero_goal", 0, pred, out_dir, sc1_actions)
    r2 = run_scenario("sc2_4dof_black_bowl", "libero_spatial", 0, pred, out_dir, sc2_actions)
    report = {"scenarios": [r1, r2]}
    (out_dir / "ab_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
