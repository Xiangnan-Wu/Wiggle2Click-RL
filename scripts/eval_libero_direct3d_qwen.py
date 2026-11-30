"""Vanilla Zero-Shot Qwen3.5-9B Direct-3D Closed-Loop Baseline on Full 4-Suite LIBERO.

Apples-to-apples ablation against `scripts/eval_libero_gui_sam2.py` (Wiggle-to-Click + SAM 2.1):
  - IDENTICAL 4 LIBERO suites (libero_spatial, libero_object, libero_goal, libero_10),
    exact same 10 tasks x 25 trials (1,000 episodes), exact same seeds & init_states;
  - IDENTICAL Qwen3.5-9B model (`enable_thinking=True`, same vLLM endpoints);
  - IDENTICAL dual uncalibrated 512x512 RGB views (`agentview` + height-matched `sideview`,
    zero camera intrinsics/extrinsics, zero depth, zero URDF);
  - IDENTICAL `LiberoEnvAdapter` closed-loop Cartesian stepping & physics settling;
  - ONLY removes Wiggle-to-Click (no active Jacobian probing, no SAM 2.1 hand tracker,
    no 2D GUI cursor / Broyden visual servoing, no SVD epipolar check). Instead, Qwen3.5-9B
    directly outputs 6-DoF Cartesian deltas + gripper commands in a 12-turn visual closed loop.
  - Saves complete per-episode JSON & action logs (no video files, per user request).
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import gc
import io
import json
import os
from pathlib import Path
import re
import time
import traceback
from typing import Any, Optional

import numpy as np
from openai import OpenAI
from PIL import Image
from scipy.spatial.transform import Rotation

from wiggle2click.envs.libero_env import LiberoEnvAdapter


DEFAULT_SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _b64_png(img_rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(img_rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _call_qwen_action_json(
    client: OpenAI,
    model: str,
    messages: list[dict],
    max_tokens: int = 1400,
    enable_thinking: bool = True,
) -> tuple[dict, float]:
    """Call Qwen3.5-9B with identical thinking+fallback protocol to Wiggle-to-Click."""
    t0 = time.time()
    txt = ""
    last_err: Optional[Exception] = None
    modes = (True, False) if enable_thinking else (False,)
    for use_think in modes:
        try:
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=max_tokens if use_think else 380,
                extra_body={"chat_template_kwargs": {"enable_thinking": use_think}},
                messages=messages,
                timeout=180.0,
            )
            msg = resp.choices[0].message
            txt = (msg.content or "").strip()
            if not txt:
                extra = getattr(msg, "model_extra", None) or {}
                txt = (getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or "").strip()
            cleaned = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
            for blob in (cleaned, txt):
                blob_fix = re.sub(r"(:\s*)\+(?=\d)", r"\1", blob)
                for pat in (r"```(?:json)?\s*(\{.*?\})\s*```", r"(\{[^{}]*\})", r"(\{.*\})"):
                    for m in reversed(list(re.finditer(pat, blob_fix, flags=re.DOTALL))):
                        try:
                            obj = json.loads(m.group(1))
                            if isinstance(obj, dict) and any(k in obj for k in ("dx_cm", "dy_cm", "dz_cm", "gripper")):
                                return obj, time.time() - t0
                        except Exception:
                            continue
            # Regex fallback for minor formatting glitches (supports leading + signs)
            out: dict[str, Any] = {}
            for key in ("dx_cm", "dy_cm", "dz_cm", "droll_deg", "dpitch_deg", "dyaw_deg"):
                m_num = re.search(rf'"{key}"\s*:\s*([+-]?\d+(?:\.\d+)?)', cleaned or txt)
                if m_num:
                    out[key] = float(m_num.group(1))
            m_g = re.search(r'"gripper"\s*:\s*"(open|close)"', cleaned or txt, flags=re.IGNORECASE)
            if m_g:
                out["gripper"] = m_g.group(1).lower()
            m_d = re.search(r'"done"\s*:\s*(true|false)', cleaned or txt, flags=re.IGNORECASE)
            if m_d:
                out["done"] = m_d.group(1).lower() == "true"
            if len(out) >= 2:
                return out, time.time() - t0
        except Exception as e:
            last_err = e
            time.sleep(1.5)
    raise ValueError(f"Failed to parse Direct-3D action JSON ({last_err}): {txt[-260:]!r}")


def run_episode_direct3d(
    suite_name: str,
    task_id: int,
    trial: int,
    base_url: str,
    model: str,
    out_dir: Path,
    max_turns: int = 12,
    enable_thinking: bool = True,
    suite_obj: Any = None,
    init_states: Any = None,
) -> dict:
    """Run one LIBERO episode with vanilla Qwen3.5-9B directly predicting 6-DoF deltas."""
    from libero.libero import benchmark, get_libero_path  # type: ignore
    from libero.libero.envs import OffScreenRenderEnv  # type: ignore

    t_ep0 = time.time()
    size = 512
    suite = suite_obj if suite_obj is not None else benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    inits = init_states if init_states is not None else suite.get_task_init_states(task_id)
    init_state = inits[trial % len(inits)]

    task_dir = out_dir / suite_name / f"t{task_id:02d}"
    task_dir.mkdir(parents=True, exist_ok=True)
    res_path = task_dir / f"trial_{trial:02d}.json"

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    raw = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=size, camera_widths=size)
    raw.seed(42 + trial)

    adapter = LiberoEnvAdapter(raw, layout="dual_fixed", cam1_name="agentview", cam2_name="sideview", render_size=size)
    vlm_total_s = 0.0
    turns_taken = 0
    parse_fallbacks = 0
    actions_log: list[dict] = []
    history_lines: list[str] = []
    success = False
    err_msg: Optional[str] = None

    try:
        adapter.reset(init_state=init_state)
        # Exact same 10-step settling phase as Wiggle-to-Click
        for _ in range(10):
            adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, -1.0)
        # Exact same floor/low-table sideview height match (zero calib exposed!)
        ws_z = float(adapter._ee_pos()[2])
        if ws_z < 0.85:
            cid = adapter.sim.model.camera_name2id("sideview")
            adapter.sim.model.cam_pos[cid, 2] -= (1.15 - ws_z)
            adapter.sim.forward()

        home_pos = adapter._ee_pos().copy()
        R0 = adapter._ee_rotmat().copy()
        gripper_state = "open"
        client = OpenAI(base_url=base_url, api_key="EMPTY")

        for turn in range(1, max_turns + 1):
            turns_taken = turn
            batch = adapter.read_cameras()
            rel_cm = (adapter._ee_pos() - home_pos) * 100.0
            rel_rpy = np.rad2deg(Rotation.from_matrix(adapter._ee_rotmat() @ R0.T).as_euler("xyz", degrees=False))

            hist_str = (
                "\n".join(history_lines[-6:])
                if history_lines
                else "(none yet — robot hand is at home ~25 cm above workspace)"
            )
            prompt = (
                f'You are directly controlling a 6-DoF Franka Panda robot arm from two uncalibrated RGB views.\n'
                f'Task: "{task.language}"\n'
                f'Turn: {turn}/{max_turns} | Gripper: {gripper_state}\n'
                f'Current hand offset from home: pos=({rel_cm[0]:+.1f}, {rel_cm[1]:+.1f}, {rel_cm[2]:+.1f}) cm, '
                f'rpy=({rel_rpy[0]:+.0f}, {rel_rpy[1]:+.0f}, {rel_rpy[2]:+.0f}) deg.\n'
                f'Recent actions:\n{hist_str}\n\n'
                "Coordinate convention for the next Cartesian delta action:\n"
                "- dx_cm in [-12, +12]: +forward toward front of table (downward in Image 1, leftward in Image 2), -backward toward robot base\n"
                "- dy_cm in [-12, +12]: +right in Image 1, -left in Image 1\n"
                "- dz_cm in [-12, +12]: +up, -down toward table/floor (workspace surface is ~25 cm below home)\n"
                "- droll_deg, dpitch_deg, dyaw_deg in [-45, +45]: optional wrist rotation delta in degrees (use 0 if top-down grasp)\n"
                '- gripper: "open" or "close"\n'
                "- done: true ONLY after the full task is completely finished\n"
                "Keep your reasoning brief (under 200 words) so you always finish with ONLY one valid JSON object:\n"
                '{"obs": "brief visual check", "dx_cm": 0.0, "dy_cm": 0.0, "dz_cm": 0.0, '
                '"droll_deg": 0.0, "dpitch_deg": 0.0, "dyaw_deg": 0.0, "gripper": "open", "done": false}'
            )
            msgs = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Image 1 (front-top view):"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view1)}"}},
                        {"type": "text", "text": "Image 2 (side view):"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64_png(batch.view2)}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            try:
                act, dt = _call_qwen_action_json(
                    client, model, msgs, max_tokens=1400, enable_thinking=enable_thinking
                )
                vlm_total_s += dt
            except Exception:
                parse_fallbacks += 1
                act = {
                    "dx_cm": 0.0, "dy_cm": 0.0, "dz_cm": 0.0,
                    "droll_deg": 0.0, "dpitch_deg": 0.0, "dyaw_deg": 0.0,
                    "gripper": gripper_state, "done": False,
                }

            def _f(k: str, lo: float, hi: float) -> float:
                try:
                    return float(np.clip(float(act.get(k, 0.0)), lo, hi))
                except Exception:
                    return 0.0

            dx_cm = _f("dx_cm", -12.0, 12.0)
            dy_cm = _f("dy_cm", -12.0, 12.0)
            dz_cm = _f("dz_cm", -12.0, 12.0)
            droll = _f("droll_deg", -45.0, 45.0)
            dpitch = _f("dpitch_deg", -45.0, 45.0)
            dyaw = _f("dyaw_deg", -45.0, 45.0)
            req_grip = "close" if "close" in str(act.get("gripper", gripper_state)).lower() else "open"
            done_flag = bool(act.get("done", False))

            delta_pos = np.array([dx_cm, dy_cm, dz_cm], dtype=np.float64) / 100.0
            delta_rot = np.deg2rad(np.array([droll, dpitch, dyaw], dtype=np.float64))
            n_sub = max(
                1,
                int(np.ceil(float(np.linalg.norm(delta_pos)) / 0.025)),
                int(np.ceil(float(np.linalg.norm(delta_rot)) / np.deg2rad(12.0))),
            )
            step_vec = np.concatenate([delta_pos / n_sub, delta_rot / n_sub])
            for _ in range(n_sub):
                adapter.move_delta(step_vec)

            if req_grip != gripper_state:
                adapter.set_gripper(req_grip)
                gripper_state = req_grip

            actions_log.append({
                "turn": turn,
                "obs": str(act.get("obs", ""))[:120],
                "dx_cm": round(dx_cm, 2),
                "dy_cm": round(dy_cm, 2),
                "dz_cm": round(dz_cm, 2),
                "dRPY_deg": [round(droll, 1), round(dpitch, 1), round(dyaw, 1)],
                "gripper": req_grip,
                "done": done_flag,
            })
            history_lines.append(
                f"Turn {turn}: dpos=({dx_cm:+.1f},{dy_cm:+.1f},{dz_cm:+.1f})cm, "
                f"dRPY=({droll:+.0f},{dpitch:+.0f},{dyaw:+.0f})deg, grip={req_grip}"
            )

            if adapter.is_success():
                success = True
                break
            if done_flag:
                break

        # Exact same 20-step post-episode physics settling as Wiggle-to-Click
        for _ in range(20):
            adapter._inner_step(adapter._ee_pos(), adapter._rot_ref, adapter._gripper_cmd)
        success = bool(success or adapter.is_success())

    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        try:
            adapter.close()
        except Exception:
            pass
        gc.collect()

    res = {
        "suite": suite_name,
        "task_id": task_id,
        "trial": trial,
        "instruction": task.language,
        "method": "direct3d_qwen35_9b",
        "model": model,
        "enable_thinking": bool(enable_thinking),
        "max_turns": int(max_turns),
        "success": bool(success),
        "turns_taken": int(turns_taken),
        "parse_fallbacks": int(parse_fallbacks),
        "vlm_time_s": round(vlm_total_s, 2),
        "total_time_s": round(time.time() - t_ep0, 2),
        "actions_log": actions_log,
        "error": err_msg,
    }
    tmp_json = res_path.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(res, indent=2, ensure_ascii=False))
    os.replace(tmp_json, res_path)
    return res


def build_manifest(suites: list[str], tasks: list[int], trials: list[int], out_dir: Path) -> list[dict]:
    jobs: list[dict] = []
    for tr in trials:
        for s in suites:
            for tid in tasks:
                res_p = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
                if res_p.exists():
                    try:
                        if json.loads(res_p.read_text()).get("error") is None:
                            continue
                    except Exception:
                        pass
                jobs.append({"suite": s, "task_id": tid, "trial": tr})
    return jobs


def claim_next_job(queue_file: Path, lock_file: Path) -> dict | None:
    with open(lock_file, "a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            if not queue_file.exists():
                return None
            lines = queue_file.read_text().splitlines()
            if not lines:
                return None
            job = json.loads(lines[0])
            queue_file.write_text("\n".join(lines[1:]) + ("\n" if len(lines) > 1 else ""))
            return job
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def aggregate_report(out_dir: Path, suites: list[str], n_tasks: int, n_trials: int) -> dict:
    summary: dict = {
        "method": "direct3d_qwen35_9b",
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "expected_total": len(suites) * n_tasks * n_trials,
        "completed": 0,
        "successes": 0,
        "errors": 0,
        "suites": {},
    }
    for s in suites:
        s_comp = s_succ = s_err = 0
        tasks_map = {}
        for tid in range(n_tasks):
            t_comp = t_succ = 0
            instr = ""
            t_dir = out_dir / s / f"t{tid:02d}"
            if t_dir.exists():
                for tr in range(n_trials):
                    jp = t_dir / f"trial_{tr:02d}.json"
                    if not jp.exists():
                        continue
                    try:
                        d = json.loads(jp.read_text())
                    except Exception:
                        continue
                    t_comp += 1
                    if d.get("instruction"):
                        instr = d["instruction"]
                    if d.get("success"):
                        t_succ += 1
                    if d.get("error"):
                        s_err += 1
            s_comp += t_comp
            s_succ += t_succ
            tasks_map[f"t{tid:02d}"] = {
                "instruction": instr,
                "completed": t_comp,
                "success": t_succ,
                "sr_pct": round(100.0 * t_succ / t_comp, 1) if t_comp > 0 else 0.0,
            }
        summary["completed"] += s_comp
        summary["successes"] += s_succ
        summary["errors"] += s_err
        summary["suites"][s] = {
            "completed": s_comp,
            "success": s_succ,
            "sr_pct": round(100.0 * s_succ / s_comp, 1) if s_comp > 0 else 0.0,
            "tasks": tasks_map,
        }
    summary["overall_sr_pct"] = (
        round(100.0 * summary["successes"] / summary["completed"], 2)
        if summary["completed"] > 0 else 0.0
    )
    rep_p = out_dir / "summary_report.json"
    tmp_p = out_dir / "summary_report.json.tmp"
    tmp_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    os.replace(tmp_p, rep_p)
    return summary


def run_worker(args: argparse.Namespace) -> None:
    from libero.libero import benchmark  # type: ignore

    out_dir = Path(args.out_dir)
    queue_file = out_dir / "_queue.jsonl"
    lock_file = out_dir / "_queue.lock"
    print(f"[D3-Worker {args.worker_id:02d}] Ready -> {args.base_url} (think={not args.no_thinking}, turns={args.max_turns})", flush=True)

    suite_cache: dict[str, tuple[object, dict[int, object]]] = {}
    bd = benchmark.get_benchmark_dict()
    done_cnt = 0

    while True:
        job = claim_next_job(queue_file, lock_file)
        if job is None:
            print(f"[D3-Worker {args.worker_id:02d}] Queue empty after {done_cnt} episodes. Exiting cleanly.", flush=True)
            break
        s, tid, tr = job["suite"], int(job["task_id"]), int(job["trial"])
        res_p = out_dir / s / f"t{tid:02d}" / f"trial_{tr:02d}.json"
        if res_p.exists():
            try:
                if json.loads(res_p.read_text()).get("error") is None:
                    continue
            except Exception:
                pass
        if s not in suite_cache:
            suite_cache[s] = (bd[s](), {})
        s_obj, init_map = suite_cache[s]
        if tid not in init_map:
            init_map[tid] = s_obj.get_task_init_states(tid)

        t0 = time.time()
        res = run_episode_direct3d(
            suite_name=s,
            task_id=tid,
            trial=tr,
            base_url=args.base_url,
            model=args.model,
            out_dir=out_dir,
            max_turns=args.max_turns,
            enable_thinking=not args.no_thinking,
            suite_obj=s_obj,
            init_states=init_map[tid],
        )
        done_cnt += 1
        st = "SUCCESS" if res["success"] else ("ERROR" if res.get("error") else "FAIL")
        print(
            f"[D3-W{args.worker_id:02d}] {s} T{tid:02d} tr{tr:02d} -> {st} "
            f"(turns={res['turns_taken']}, vlm={res['vlm_time_s']}s, tot={time.time()-t0:.1f}s)",
            flush=True,
        )
        if done_cnt % 4 == 0:
            try:
                aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials)
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init_queue")
    p_init.add_argument("--out-dir", required=True)
    p_init.add_argument("--suites", nargs="+", default=DEFAULT_SUITES)
    p_init.add_argument("--tasks", nargs="+", type=int, default=list(range(10)))
    p_init.add_argument("--trials", nargs="+", type=int, default=list(range(25)))

    p_work = sub.add_parser("worker")
    p_work.add_argument("--worker-id", type=int, required=True)
    p_work.add_argument("--out-dir", required=True)
    p_work.add_argument("--base-url", required=True)
    p_work.add_argument("--model", default="qwen35-9b")
    p_work.add_argument("--max-turns", type=int, default=12)
    p_work.add_argument("--no-thinking", action="store_true")
    p_work.add_argument("--n-trials", type=int, default=25)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--out-dir", required=True)
    p_rep.add_argument("--n-trials", type=int, default=25)

    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "init_queue":
        jobs = build_manifest(args.suites, args.tasks, args.trials, out_dir)
        q_file = out_dir / "_queue.jsonl"
        q_file.write_text("\n".join(json.dumps(j) for j in jobs) + ("\n" if jobs else ""))
        print(f"Initialized Direct-3D queue with {len(jobs)} pending episodes at {q_file}", flush=True)
    elif args.cmd == "worker":
        run_worker(args)
    elif args.cmd == "report":
        rep = aggregate_report(out_dir, DEFAULT_SUITES, 10, args.n_trials)
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
