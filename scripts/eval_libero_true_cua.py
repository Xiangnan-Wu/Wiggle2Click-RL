"""Zero-Hack Genuine Multi-Turn Computer-Use Agent (CUA) Evaluator on LIBERO.

Strictly NO task-specific macros, NO object keyword rules, NO LIBERO asset hints in prompts:
  - Uses `WiggleToClickAgent` with the 5 atomic GUI actions (`click`, `pinch`, `drag`, `gripper`, `done`).
  - The VLM itself observes cursor-overlaid dual RGB views every turn, reasons in CoT, emits one atomic
    GUI action, observes the updated scene & feedback, and decides every next step until completion.
  - Saves complete auditable traces: every turn's raw `<think>` CoT, parsed GUI JSON, rendered observation
    PNG, and full dual-view H.264 rollout video (`rollout.mp4`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from wiggle2click.agent import TurnTrace, WiggleToClickAgent, WiggleToClickConfig
from wiggle2click.envs.libero_env import LiberoEnvAdapter
from wiggle2click.geometry import ProbeConfig
from wiggle2click.servo import BroydenServoConfig
from wiggle2click.tracker import SAM2HandMaskTracker
from wiggle2click.types import CameraBatch
from wiggle2click.vlm import OpenAICompatibleGUIAgent


class MultiTurnVideoRecorder:
    """Streams dual-view H.264 rollout video with SAM 2.1 masks and live multi-turn CUA banners."""

    def __init__(self, out_path: Path, size: int = 512, fps: int = 16, header: str = ""):
        self.out_path = out_path
        self.size = size
        self.header = header
        self.header_h = 34
        self.sep_w = 4
        self.out_w = size * 2 + self.sep_w
        self.out_h = size + self.header_h
        self.phase = "INIT"
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.out_w}x{self.out_h}", "-r", str(fps), "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ]
        self._proc: Optional[subprocess.Popen] = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    @staticmethod
    def _annotate(img: np.ndarray, pts: Optional[np.ndarray], vis: Optional[np.ndarray], masks: Optional[np.ndarray], title: str) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        colors = [(40, 240, 90), (60, 220, 255), (255, 220, 40)]
        labels = ["L", "R", "W"]
        if masks is not None:
            for i in range(len(masks)):
                if vis is not None and i < len(vis) and float(vis[i]) <= 0.10:
                    continue
                m = masks[i]
                if m is not None and np.any(m):
                    col = np.array(colors[i % len(colors)], dtype=np.float32)
                    out[m] = (0.68 * out[m].astype(np.float32) + 0.32 * col).astype(np.uint8)
        if pts is not None:
            pts2 = pts.reshape(-1, 2)
            for i, p in enumerate(pts2):
                if vis is not None and i < len(vis) and float(vis[i]) <= 0.10:
                    continue
                x, y = int(round(p[0])), int(round(p[1]))
                col = colors[i % len(colors)]
                cv2.circle(out, (x, y), 5, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(out, (x, y), 3, col, -1, cv2.LINE_AA)
                cv2.putText(out, labels[i % 3], (x + 5, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
            if len(pts2) >= 2:
                mid = 0.5 * (pts2[0] + pts2[1])
                mx, my = int(round(mid[0])), int(round(mid[1]))
                cv2.circle(out, (mx, my), 6, (40, 245, 90), 2, cv2.LINE_AA)
                cv2.line(out, (mx - 10, my), (mx + 10, my), (40, 245, 90), 1, cv2.LINE_AA)
                cv2.line(out, (mx, my - 10), (mx, my + 10), (40, 245, 90), 1, cv2.LINE_AA)
        cv2.rectangle(out, (0, h - 22), (min(w, 8 * len(title) + 16), h), (20, 35, 60), -1)
        cv2.putText(out, title, (6, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def add_frame(self, batch: CameraBatch, tracker: Optional[SAM2HandMaskTracker] = None, repeat: int = 1) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        c1 = c2 = v1 = v2 = m1 = m2 = None
        if tracker is not None and getattr(tracker, "_last_pts1", None) is not None:
            st = tracker._pack()
            half = len(st.pixels) // 2
            c1, c2 = st.pixels[:half], st.pixels[half:]
            v1, v2 = st.visibility[:half:2], st.visibility[half::2]
            m1 = getattr(tracker, "last_masks1", None)
            m2 = getattr(tracker, "last_masks2", None)
        im1 = self._annotate(batch.view1, c1, v1, m1, "VIEW 1 (agentview)")
        im2 = self._annotate(batch.view2, c2, v2, m2, "VIEW 2 (sideview)")
        sep = np.full((self.size, self.sep_w, 3), 235, dtype=np.uint8)
        canvas = np.full((self.out_h, self.out_w, 3), 24, dtype=np.uint8)
        canvas[self.header_h:, :] = np.concatenate([im1, sep, im2], axis=1)
        label = f"{self.header} | {self.phase}"
        cv2.putText(canvas, label[:134], (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 245, 255), 1, cv2.LINE_AA)
        raw = canvas.tobytes()
        try:
            for _ in range(max(1, repeat)):
                self._proc.stdin.write(raw)
        except BrokenPipeError:
            pass

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            self._proc = None


def run_true_cua_episode(
    suite_name: str,
    task_id: int,
    trial: int,
    base_url: str,
    model: str,
    out_dir: Path,
    sam2_ckpt: str,
    shared_predictor: Any = None,
    max_turns: int = 12,
    enable_thinking: bool = True,
    max_tokens: int = 2048,
    render_size: int = 512,
    device: str = "cuda",
) -> dict:
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    t0 = time.time()
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    inits = suite.get_task_init_states(task_id)
    init_state = inits[trial % len(inits)]

    ep_dir = out_dir / f"{suite_name}_t{task_id:02d}_tr{trial:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=render_size, camera_widths=render_size)
    raw.seed(42 + trial)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=render_size)
    tracker: Optional[SAM2HandMaskTracker] = None
    rec: Optional[MultiTurnVideoRecorder] = None

    try:
        adapter.reset(init_state=init_state)
        for _ in range(10):
            adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)
        # Note: on floor-level arenas (ws_z < 0.85m), robosuite's default sideview sits at z=1.49m facing a wall
        ws_z = float(adapter._ee_pos()[2])
        sideview_adjusted = False
        if ws_z < 0.85:
            cid = adapter.sim.model.camera_name2id("sideview")
            adapter.sim.model.cam_pos[cid, 2] -= (1.15 - ws_z)
            adapter.sim.forward()
            sideview_adjusted = True

        rec = MultiTurnVideoRecorder(
            ep_dir / "rollout.mp4",
            size=render_size,
            fps=16,
            header=f"True-CUA ({model}) | {suite_name} T{task_id:02d} tr{trial}",
        )
        tick = [0]

        def _on_substep(b: CameraBatch) -> None:
            tick[0] += 1
            if tick[0] % 2 == 0 and rec is not None:
                rec.add_frame(b, tracker=tracker)

        adapter.on_substep_callback = _on_substep
        rec.phase = "INIT: SELF-DISCOVERY & PROBING"
        rec.add_frame(adapter.read_cameras(), repeat=6)

        tracker = SAM2HandMaskTracker(checkpoint=sam2_ckpt, device=device, predictor=shared_predictor)
        vlm = OpenAICompatibleGUIAgent(
            model=model,
            base_url=base_url,
            temperature=0.6,
            top_p=0.95,
            presence_penalty=0.5,
            repetition_penalty=1.08,
            max_tokens=max_tokens,
            grounding_max_tokens=1024,
            enable_thinking=enable_thinking,
            timeout=180.0,
        )
        cfg = WiggleToClickConfig(
            dof=4,
            mode="hand_keypoints",
            max_vlm_turns=max_turns,
            tau_epi=0.22,
            hover_meters=0.11,
            unocclude_yaw_deg=35.0,
            draw_coord_grid=False,
            early_stop_on_success=True,
            probe=ProbeConfig(delta_trans=0.025, delta_rot=np.deg2rad(12.0), method="central"),
            servo=BroydenServoConfig(
                alpha=0.55,
                max_step_trans=0.025,
                max_step_rot=np.deg2rad(12.0),
                pixel_tol=3.0,
                max_servo_steps=45,
                reprobe_residual_thresh=0.45,
                reprobe_streak_thresh=2,
                max_reprobes_per_cmd=2,
            ),
        )
        agent = WiggleToClickAgent(vlm=vlm, tracker=tracker, config=cfg)

        def _render_grounding_overlay(base_img: np.ndarray, g_info: dict, size_px: int) -> np.ndarray:
            out = base_img.copy()
            sep_w = max(0, out.shape[1] - 2 * size_px)
            v2_x0 = size_px + sep_w

            def _box_px(box: list[float], x_off: int) -> tuple[int, int, int, int]:
                x1 = int(round(box[0] * (size_px - 1) / 1000.0)) + x_off
                y1 = int(round(box[1] * (size_px - 1) / 1000.0))
                x2 = int(round(box[2] * (size_px - 1) / 1000.0)) + x_off
                y2 = int(round(box[3] * (size_px - 1) / 1000.0))
                return x1, y1, x2, y2

            def _pt_px(pt: list[float], x_off: int) -> tuple[int, int]:
                return (
                    int(round(pt[0] * (size_px - 1) / 1000.0)) + x_off,
                    int(round(pt[1] * (size_px - 1) / 1000.0)),
                )

            if "bbox_v1" in g_info and "bbox_v2" in g_info:
                x1, y1, x2, y2 = _box_px(g_info["bbox_v1"], 0)
                cv2.rectangle(out, (x1, y1), (x2, y2), (40, 220, 255), 2, cv2.LINE_AA)
                cv2.putText(out, str(g_info.get("query", ""))[:28], (x1, max(14, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (40, 220, 255), 1, cv2.LINE_AA)
                bx1, by1, bx2, by2 = _box_px(g_info["bbox_v2"], v2_x0)
                cv2.rectangle(out, (bx1, by1), (bx2, by2), (40, 220, 255), 2, cv2.LINE_AA)
            if g_info.get("epipolar_line_v2"):
                seg = g_info["epipolar_line_v2"]
                p0 = (int(seg[0][0]) + v2_x0, int(seg[0][1]))
                p1 = (int(seg[1][0]) + v2_x0, int(seg[1][1]))
                cv2.line(out, p0, p1, (30, 255, 80), 2, cv2.LINE_AA)
            if "center_v1_norm1000" in g_info and "center_v2_norm1000" in g_info:
                cv2.circle(out, _pt_px(g_info["center_v1_norm1000"], 0), 5, (255, 165, 30), -1, cv2.LINE_AA)
                cv2.circle(out, _pt_px(g_info["center_v2_norm1000"], v2_x0), 5, (255, 165, 30), -1, cv2.LINE_AA)
            if "pt1_v1_norm1000" in g_info and "pt2_v1_norm1000" in g_info:
                p1 = _pt_px(g_info["pt1_v1_norm1000"], 0)
                p2 = _pt_px(g_info["pt2_v1_norm1000"], 0)
                cv2.line(out, p1, p2, (255, 60, 200), 2, cv2.LINE_AA)
                cv2.circle(out, p1, 5, (255, 60, 200), -1, cv2.LINE_AA)
                cv2.circle(out, p2, 5, (255, 60, 200), -1, cv2.LINE_AA)
            if "pinch_center_v2_norm1000" in g_info:
                cv2.circle(out, _pt_px(g_info["pinch_center_v2_norm1000"], v2_x0), 6, (255, 60, 200), 2, cv2.LINE_AA)
            return out

        def _on_turn(trace: TurnTrace, prompt_img: np.ndarray) -> None:
            Image.fromarray(prompt_img).save(ep_dir / f"turn_{trace.turn:02d}_obs.png")
            if isinstance(trace.grounding_info, dict) and "bbox_v1" in trace.grounding_info:
                g_img = _render_grounding_overlay(prompt_img, trace.grounding_info, render_size)
                Image.fromarray(g_img).save(ep_dir / f"turn_{trace.turn:02d}_grounded.png")
            if rec is not None:
                rec.phase = f"T{trace.turn}: {trace.action.upper()} | {trace.outcome_message[:48]}"
                rec.add_frame(adapter.read_cameras(), tracker=tracker, repeat=10)
            print(
                f"  [Turn {trace.turn:02d}] action={trace.action} cmd={json.dumps(trace.command, ensure_ascii=False)} "
                f"-> {trace.outcome_message} | ok={trace.is_success_after} ({trace.vlm_time_s:.1f}s)",
                flush=True,
            )

        log = agent.run_episode(adapter, task.language, on_turn_callback=_on_turn)
        success = bool(adapter.is_success())
        if rec is not None:
            rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'} ({log.turns} turns)"
            rec.add_frame(adapter.read_cameras(), tracker=tracker, repeat=20)
            rec.close()
            rec = None

        b_end = adapter.read_cameras()
        Image.fromarray(np.concatenate([b_end.view1, b_end.view2], axis=1)).save(ep_dir / "final_frame.png")

        res = {
            "mode": "true_multiturn_cua_zero_hack",
            "suite": suite_name,
            "task_id": task_id,
            "trial": trial,
            "instruction": task.language,
            "model": model,
            "enable_thinking": enable_thinking,
            "sideview_height_adjusted": sideview_adjusted,
            "success": success,
            "turns": log.turns,
            "total_servo_steps": log.total_servo_steps,
            "total_sim_steps": adapter.sim_steps,
            "total_reprobes": log.total_reprobes,
            "epipolar_rejections": log.epipolar_rejections,
            "total_vlm_time_s": round(sum(t.vlm_time_s for t in log.traces), 2),
            "total_time_s": round(time.time() - t0, 2),
            "video_path": str(ep_dir / "rollout.mp4"),
            "traces": [asdict(t) for t in log.traces],
        }
        (ep_dir / "trajectory.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
        return res
    finally:
        if rec is not None:
            rec.close()
        if tracker is not None:
            tracker.release_streams()
        try:
            adapter.close()
        except Exception:
            pass
        gc.collect()
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-Hack Multi-Turn CUA Evaluator on LIBERO")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[
            "libero_object:2:0",
            "libero_goal:1:0",
            "libero_goal:6:0",
            "libero_spatial:0:0",
        ],
        help="List of suite:task_id:trial specs",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:18020/v1")
    parser.add_argument("--model", default="qwen35-9b")
    parser.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    parser.add_argument("--out-dir", default="outputs/true_multiturn_cua_pilot")
    parser.add_argument("--max-turns", type=int, default=12)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_pred = SAM2HandMaskTracker.load_shared_predictor(checkpoint=args.sam2_ckpt, device=args.device)

    results = []
    for spec in args.tasks:
        suite_name, tid_s, tr_s = spec.split(":")
        tid, tr = int(tid_s), int(tr_s)
        print(f"\n=== Running True Multi-Turn CUA: {suite_name} t{tid:02d} trial {tr} ===", flush=True)
        r = run_true_cua_episode(
            suite_name=suite_name,
            task_id=tid,
            trial=tr,
            base_url=args.base_url,
            model=args.model,
            out_dir=out_dir,
            sam2_ckpt=args.sam2_ckpt,
            shared_predictor=shared_pred,
            max_turns=args.max_turns,
            enable_thinking=(not args.no_thinking),
            max_tokens=args.max_tokens,
            device=args.device,
        )
        results.append(r)
        print(
            f"=== Result {suite_name} t{tid:02d}: success={r['success']} turns={r['turns']} "
            f"epi_rej={r['epipolar_rejections']} time={r['total_time_s']}s ===",
            flush=True,
        )

    summary = {
        "mode": "true_multiturn_cua_zero_hack",
        "model": args.model,
        "enable_thinking": not args.no_thinking,
        "num_episodes": len(results),
        "num_success": sum(1 for r in results if r["success"]),
        "success_rate_pct": round(100.0 * sum(1 for r in results if r["success"]) / max(len(results), 1), 2),
        "episodes": [
            {
                "suite": r["suite"],
                "task_id": r["task_id"],
                "trial": r["trial"],
                "instruction": r["instruction"],
                "success": r["success"],
                "turns": r["turns"],
                "epipolar_rejections": r["epipolar_rejections"],
                "total_servo_steps": r["total_servo_steps"],
                "total_sim_steps": r["total_sim_steps"],
                "total_time_s": r["total_time_s"],
            }
            for r in results
        ],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("\n" + json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
