"""Controlled 12-Task A/B Rollout Comparison on LIBERO (Spatial / Object / Goal — 4 tasks each, no LIBERO-10):
  - Arm A (`v985b_orig`): Original `v9.8.5b` harness inference via `eval_libero_true_cua.run_true_cua_episode`
    (single-turn latest 3 images + text Execution history, temp=0.6, top_p=0.95, presence=0.5, rep=1.08,
    thinking fallback, format-error recovery).
  - Arm B (`pear_rl_rollout`): Exact PEAR RL multi-turn rollout via `WiggleLiberoEnv`
    (cumulative multi-turn [system, user_1, asst_1(<think>+JSON), user_2, ...], temp=1.0, top_p=1.0,
    no penalties, max_turn_tokens=2048, episode response_budget=40960, patched JsonBlockToolParser,
    immediate termination on NoToolCall / InvalidAction / budget).

Both arms share the EXACT same 12 tasks, trial=0, 16-turn max horizon, 512x512 + 256x256 resolution,
100% real zero-calibration SAM2HandMaskTracker(rigid_3pt_guard=True), Qwen3.5-9B model, and record full
annotated H.264 MP4 diagnostic videos for every episode.
"""

from __future__ import annotations

import argparse
import base64
import gc
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback
import types
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

from scripts.eval_libero_true_cua import MultiTurnVideoRecorder, run_true_cua_episode
from wiggle2click.tracker import SAM2HandMaskTracker
from wiggle2click.types import CameraBatch
from wiggle2click.vlm import PURE_SYSTEM_PROMPT

# 12 diverse, evenly distributed tasks (4 per non-long suite, trial=0)
DEFAULT_12_TASKS: list[tuple[str, int, int]] = [
    # libero_spatial (4)
    ("libero_spatial", 1, 0),
    ("libero_spatial", 3, 0),
    ("libero_spatial", 7, 0),
    ("libero_spatial", 9, 0),
    # libero_object (4)
    ("libero_object", 2, 0),
    ("libero_object", 4, 0),
    ("libero_object", 6, 0),
    ("libero_object", 7, 0),
    # libero_goal (4)
    ("libero_goal", 1, 0),
    ("libero_goal", 2, 0),
    ("libero_goal", 7, 0),
    ("libero_goal", 8, 0),
]

JSON_BLOCK_PATTERN = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


def _install_pear_shim() -> tuple[type, type]:
    """Install minimal in-memory PEAR protocol/sim base classes so `WiggleLiberoEnv` runs cleanly in LIBERO venv."""
    if "pear.sim.env" in sys.modules:
        return sys.modules["pear.agent_loop.protocol"].InvalidAction, sys.modules["pear.sim.env"].EpisodeLost

    pear_pkg = types.ModuleType("pear")
    pear_agent_loop = types.ModuleType("pear.agent_loop")
    pear_protocol = types.ModuleType("pear.agent_loop.protocol")
    pear_sim = types.ModuleType("pear.sim")
    pear_sim_env = types.ModuleType("pear.sim.env")
    pear_sim_process = types.ModuleType("pear.sim.process")
    pear_sim_schemas = types.ModuleType("pear.sim.schemas")

    class InvalidAction(ValueError):
        pass

    class EpisodeLost(RuntimeError):
        pass

    class BaseEnv:
        SYSTEM_PROMPT_TEMPLATE = None
        ENVIRONMENT_PROMPT = ""
        SCHEMA: dict = {}
        CAMERAS: tuple = ()
        LOG_KEYS: tuple = ()

    class StatefulEnv(BaseEnv):
        OPEN_OP = "open"
        STEP_OP = "step"
        CLOSE_OP = "close"
        WARM_UP_OP = "warm"
        REUSE_PROCESS = False
        CLOSE_TIMEOUT_S = 30.0

    class SimulatorProcess:
        PEAR_ROOT = Path(__file__).resolve().parents[1]

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class ServerContext:
        def __init__(self, config, log_dir, gpu_ids, log):
            self.config = config
            self.log_dir = log_dir
            self.gpu_ids = gpu_ids
            self.log = log

    pear_protocol.InvalidAction = InvalidAction
    pear_sim_env.BaseEnv = BaseEnv
    pear_sim_env.StatefulEnv = StatefulEnv
    pear_sim_env.EpisodeLost = EpisodeLost
    pear_sim_process.SimulatorProcess = SimulatorProcess
    pear_sim_schemas.EnvResult = dict
    pear_sim_schemas.ServerContext = ServerContext

    for name, mod in (
        ("pear", pear_pkg),
        ("pear.agent_loop", pear_agent_loop),
        ("pear.agent_loop.protocol", pear_protocol),
        ("pear.sim", pear_sim),
        ("pear.sim.env", pear_sim_env),
        ("pear.sim.process", pear_sim_process),
        ("pear.sim.schemas", pear_sim_schemas),
    ):
        sys.modules[name] = mod

    return InvalidAction, EpisodeLost


def _load_wiggle_libero_env_cls():
    _install_pear_shim()
    mod_path = Path(__file__).resolve().parents[1] / "pear_bridge/wiggle_libero/env.py"
    spec = importlib.util.spec_from_file_location("pear_wiggle_libero_env_ab", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.WiggleLiberoEnv


def _extract_last_json_object(answer: str) -> Optional[str]:
    """Exact mirror of patched `JsonBlockToolParser._extract_last_json_object`."""
    decoder = json.JSONDecoder()
    candidates: list[str] = []
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(.*?)```", answer, flags=re.DOTALL))):
        candidates.append(m.group(1).strip())
    candidates.append(answer)
    for blob in candidates:
        cleaned = re.sub(r",\s*([\}\]])", r"\1", blob)
        best: Optional[str] = None
        idx = 0
        while True:
            pos = cleaned.find("{", idx)
            if pos < 0:
                break
            try:
                obj, end = decoder.raw_decode(cleaned, pos)
                if isinstance(obj, dict):
                    best = cleaned[pos:end]
                idx = end
            except json.JSONDecodeError:
                idx = pos + 1
        if best is not None:
            return best
    return None


def _parse_pear_tool_call(answer: str) -> dict[str, Any]:
    """Exact mirror of patched `Qwen3_8ToolParser.parse()` on the post-</think> answer string."""
    blocks = JSON_BLOCK_PATTERN.findall(answer)
    if blocks:
        try:
            parsed = json.loads(blocks[-1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass
    extracted = _extract_last_json_object(answer)
    if extracted is not None:
        return json.loads(extracted)
    raise ValueError(f"no valid JSON block found in answer tail: {answer[-200:]!r}")


def _pil_to_data_url(im: Image.Image) -> str:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _obs_blocks_to_openai_content(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for blk in blocks:
        if blk["type"] == "text":
            out.append({"type": "text", "text": blk["text"]})
        elif blk["type"] == "image":
            out.append({"type": "image_url", "image_url": {"url": _pil_to_data_url(blk["image"])}})
    return out


def _extract_reasoning(msg: Any) -> str:
    extra = getattr(msg, "model_extra", None) or {}
    return str(
        getattr(msg, "reasoning", None)
        or getattr(msg, "reasoning_content", None)
        or extra.get("reasoning")
        or extra.get("reasoning_content")
        or ""
    ).strip()


def run_pear_rl_rollout_episode(
    suite_name: str,
    task_id: int,
    trial_id: int,
    planner_url: str,
    grounder_url: str,
    model: str,
    sam2_ckpt: str,
    shared_predictor: Any,
    out_dir: Path,
    max_turns: int = 16,
    max_turn_tokens: int = 2048,
    response_budget: int = 40960,
    temperature: float = 1.0,
    top_p: float = 1.0,
    vlm_timeout: float = 300.0,
    video_crf: int = 26,
    video_substep_stride: int = 4,
) -> dict[str, Any]:
    """Run one episode using the EXACT PEAR RL Rollout protocol (`WiggleLiberoEnv` + cumulative multi-turn chat)."""
    from openai import OpenAI  # type: ignore

    InvalidAction, _ = _install_pear_shim()
    WiggleLiberoEnv = _load_wiggle_libero_env_cls()
    WiggleLiberoEnv._shared_sam2_predictor = shared_predictor

    os.environ["WIGGLE_TRACKER_TYPE"] = "sam2"
    os.environ["SAM2_CHECKPOINT"] = sam2_ckpt
    os.environ["WIGGLE_GROUNDING_MODE"] = "frozen_grounder"
    os.environ["WIGGLE_GROUNDER_URL"] = grounder_url
    os.environ["WIGGLE_GROUNDER_MODEL"] = model
    os.environ["WIGGLE_MAX_TURNS"] = str(max_turns)
    os.environ["WIGGLE_RENDER_SIZE"] = "512"
    os.environ["WIGGLE_WRIST_RENDER_SIZE"] = "256"

    ep_dir = out_dir / f"{suite_name}_t{task_id:02d}_tr{trial_id:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    res_json_p = ep_dir / "trajectory.json"
    vid_p = ep_dir / "rollout.mp4"
    final_frame_p = ep_dir / "final_frame.png"

    t0 = time.time()
    client = OpenAI(base_url=planner_url, api_key="EMPTY")
    env = WiggleLiberoEnv(suite=suite_name, task_id=task_id, trial_id=trial_id)
    rec: Optional[MultiTurnVideoRecorder] = None

    try:
        res0 = env.open()
        instruction = res0["instruction"]
        obs0 = WiggleLiberoEnv.format_observation(res0, "")
        assert obs0 is not None and env.adapter is not None and env.agent is not None

        # Hook identical MultiTurnVideoRecorder onto env.adapter + env.agent
        rec = MultiTurnVideoRecorder(
            vid_p,
            size=512,
            fps=16,
            header=f"PEAR-RL-Rollout ({model}) | {suite_name} T{task_id:02d} tr{trial_id}",
            crf=video_crf,
        )
        tick = [0]
        stride = max(1, int(video_substep_stride))
        turn_counter = [0]

        def _on_substep(b: CameraBatch) -> None:
            tick[0] += 1
            if tick[0] % stride == 0 and rec is not None:
                rec.add_frame(b, tracker=env.tracker)

        def _on_servo_target(phase: str, target_px: Optional[np.ndarray], g_info: Optional[dict]) -> None:
            if rec is not None:
                lbl = f"T{turn_counter[0] + 1}: {phase}"
                if isinstance(g_info, dict) and g_info.get("query"):
                    lbl += f" | '{str(g_info['query'])[:26]}'"
                rec.set_target(lbl, target_px, g_info)
                rec.add_frame(env.adapter.read_cameras(), tracker=env.tracker, repeat=(6 if target_px is not None else 3))

        env.adapter.on_substep_callback = _on_substep
        env.agent._target_cb = _on_servo_target
        rec.phase = "INIT READY (PEAR MULTI-TURN)"
        rec.add_frame(env.adapter.read_cameras(), tracker=env.tracker, repeat=6)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PURE_SYSTEM_PROMPT},
            {"role": "user", "content": _obs_blocks_to_openai_content(obs0)},
        ]

        traces: list[dict[str, Any]] = []
        cum_response_tokens = 0
        prompt_tokens_init: Optional[int] = None
        max_prompt_tokens = 0
        total_vlm_time_s = 0.0
        total_ground_time_s = 0.0
        total_servo_steps = 0
        total_reprobes = 0
        epipolar_rejections = 0
        end_reason = "env"
        parse_error: Optional[str] = None
        success = False
        turns_executed = 0

        for turn in range(max_turns):
            rem_budget = response_budget - cum_response_tokens
            if rem_budget <= 0:
                end_reason = "budget"
                break
            turn_cap = min(max_turn_tokens, rem_budget)

            tv0 = time.time()
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=turn_cap,
                timeout=vlm_timeout,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            )
            vlm_dt = time.time() - tv0
            total_vlm_time_s += vlm_dt

            usage = getattr(resp, "usage", None)
            p_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            c_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            if prompt_tokens_init is None:
                prompt_tokens_init = p_toks
            max_prompt_tokens = max(max_prompt_tokens, p_toks)
            # Exact PEAR response_mask length = (current total prompt + completion) - initial prompt_ids
            cum_response_tokens = max(cum_response_tokens + c_toks, (p_toks + c_toks) - (prompt_tokens_init or 0))

            msg = resp.choices[0].message
            finish_reason = resp.choices[0].finish_reason
            content = (msg.content or "").strip()
            reasoning = _extract_reasoning(msg)

            # Check if response budget exhausted on this turn (exact PearAgentLoop line 145)
            if cum_response_tokens >= response_budget:
                end_reason = "budget"
                traces.append({
                    "turn": turn + 1,
                    "finish_reason": finish_reason,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "cum_response_tokens": cum_response_tokens,
                    "vlm_time_s": round(vlm_dt, 2),
                    "raw_reasoning": reasoning,
                    "raw_content": content,
                    "error": "response_budget_exhausted",
                })
                break

            # Exact patched Qwen3_8ToolParser: answer is text after </think> (content if reasoning_parser split it)
            if reasoning and content:
                answer_text = content
            elif "</think>" in (content or ""):
                answer_text = content.rpartition("</think>")[2]
            elif finish_reason == "length" and not content:
                # Ran out of max_turn_tokens while still inside <think> -> NoToolCall (exact PEAR!)
                answer_text = ""
            else:
                answer_text = content

            try:
                action_dict = _parse_pear_tool_call(answer_text)
                WiggleLiberoEnv.validate_action(action_dict)
            except (ValueError, InvalidAction) as exc:
                end_reason = "parse"
                parse_error = f"{type(exc).__name__}: {exc} (finish_reason={finish_reason}, c_toks={c_toks})"
                traces.append({
                    "turn": turn + 1,
                    "finish_reason": finish_reason,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "cum_response_tokens": cum_response_tokens,
                    "vlm_time_s": round(vlm_dt, 2),
                    "raw_reasoning": reasoning,
                    "raw_content": content,
                    "parse_error": parse_error,
                })
                if rec is not None:
                    rec.phase = f"T{turn + 1}: PARSE_FAIL ({finish_reason}, {c_toks}tok)"
                    rec.add_frame(env.adapter.read_cameras(), tracker=env.tracker, repeat=12)
                break

            # Execute action via WiggleLiberoEnv.step()
            turn_counter[0] = turn + 1
            res = env.step(action_dict)
            turns_executed = turn + 1
            total_ground_time_s += float(res.get("grounding_time_s", 0.0) or 0.0)
            total_servo_steps += int(res.get("servo_steps", 0) or 0)
            total_reprobes += int(res.get("reprobes", 0) or 0)
            if res.get("epipolar_rejected"):
                epipolar_rejections += 1
            step_ok = bool(res["done"] and sum(float(r) for r in res["rewards"]) > 0.0)
            if step_ok:
                success = True

            traces.append({
                "turn": turn + 1,
                "finish_reason": finish_reason,
                "prompt_tokens": p_toks,
                "completion_tokens": c_toks,
                "cum_response_tokens": cum_response_tokens,
                "vlm_time_s": round(vlm_dt, 2),
                "grounding_time_s": float(res.get("grounding_time_s", 0.0) or 0.0),
                "action": action_dict.get("action"),
                "raw_action": action_dict,
                "resolved_command": res.get("resolved_command"),
                "outcome": res.get("outcome"),
                "servo_steps": int(res.get("servo_steps", 0) or 0),
                "reprobes": int(res.get("reprobes", 0) or 0),
                "epipolar_rejected": bool(res.get("epipolar_rejected", False)),
                "done": bool(res["done"]),
                "success_after": step_ok,
                "raw_reasoning": reasoning,
                "raw_content": content,
            })
            if rec is not None:
                rec.phase = f"T{turn + 1}: {str(action_dict.get('action', '')).upper()} | {str(res.get('outcome', ''))[:44]}"
                rec.add_frame(env.adapter.read_cameras(), tracker=env.tracker, repeat=8)
                rec.set_target(rec.phase, None, None)

            if res["done"]:
                end_reason = "env"
                break

            # Append assistant turn with <think>...</think> embedded in standard OpenAI `content`
            # (parsed & preserved verbatim on every turn by pear_keep_think.jinja -> exact PEAR continuous tokens!)
            full_asst_content = f"<think>\n{reasoning}\n</think>\n\n{content}" if reasoning else content
            messages.append({"role": "assistant", "content": full_asst_content})
            next_obs = WiggleLiberoEnv.format_observation(res, "")
            if next_obs is None:
                end_reason = "env"
                break
            messages.append({"role": "user", "content": _obs_blocks_to_openai_content(next_obs)})

        # Finalize video & final frame
        if env.adapter is not None:
            b_end = env.adapter.read_cameras()
            img_end = Image.fromarray(np.concatenate([b_end.view1, b_end.view2], axis=1))
            img_end.save(final_frame_p)
            if rec is not None:
                rec.phase = f"FINAL: {'SUCCESS' if success else 'FAIL'} ({turns_executed}T, {end_reason})"
                rec.add_frame(b_end, tracker=env.tracker, repeat=12)
                rec.close()
                rec = None

        result = {
            "arm": "pear_rl_rollout",
            "suite": suite_name,
            "task_id": task_id,
            "trial": trial_id,
            "instruction": instruction,
            "model": model,
            "success": bool(success),
            "end_reason": end_reason,
            "parse_error": parse_error,
            "error": None,
            "turns": turns_executed,
            "total_servo_steps": total_servo_steps,
            "total_reprobes": total_reprobes,
            "epipolar_rejections": epipolar_rejections,
            "max_prompt_tokens": max_prompt_tokens,
            "cum_response_tokens": cum_response_tokens,
            "total_vlm_time_s": round(total_vlm_time_s + total_ground_time_s, 2),
            "planner_vlm_time_s": round(total_vlm_time_s, 2),
            "grounder_vlm_time_s": round(total_ground_time_s, 2),
            "total_time_s": round(time.time() - t0, 2),
            "video_path": str(vid_p),
            "final_frame_path": str(final_frame_p),
            "traces": traces,
        }
        tmp_j = res_json_p.with_suffix(".json.tmp")
        tmp_j.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        os.replace(tmp_j, res_json_p)
        return result
    except Exception as exc:
        err_result = {
            "arm": "pear_rl_rollout",
            "suite": suite_name,
            "task_id": task_id,
            "trial": trial_id,
            "success": False,
            "end_reason": "exception",
            "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-600:]}",
            "turns": 0,
            "total_time_s": round(time.time() - t0, 2),
            "video_path": str(vid_p) if vid_p.exists() else None,
        }
        res_json_p.write_text(json.dumps(err_result, indent=2, ensure_ascii=False))
        return err_result
    finally:
        if rec is not None:
            try:
                rec.close()
            except Exception:
                pass
        env.close()


def run_worker(args: argparse.Namespace) -> None:
    specs = []
    for sp in args.specs:
        s, tid_s, tr_s = sp.split(":")
        specs.append((s, int(tid_s), int(tr_s)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[AB-Worker arm={args.arm}] Loading SAM 2.1 on CUDA={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"(EGL={os.environ.get('MUJOCO_EGL_DEVICE_ID')}) | {len(specs)} tasks",
        flush=True,
    )
    shared_pred = SAM2HandMaskTracker.load_shared_predictor(checkpoint=args.sam2_ckpt, device="cuda")

    for suite, tid, tr in specs:
        ep_dir = out_dir / f"{suite}_t{tid:02d}_tr{tr:02d}"
        res_p = ep_dir / "trajectory.json"
        if res_p.exists() and not args.overwrite:
            try:
                prev = json.loads(res_p.read_text())
                if prev.get("error") is None:
                    print(f"[SKIP] {args.arm} {suite} t{tid:02d} -> success={prev['success']}", flush=True)
                    continue
            except Exception:
                pass

        t0 = time.time()
        if args.arm == "v985b":
            res = run_true_cua_episode(
                suite_name=suite,
                task_id=tid,
                trial=tr,
                base_url=args.planner_url,
                model=args.model,
                out_dir=out_dir,
                sam2_ckpt=args.sam2_ckpt,
                shared_predictor=shared_pred,
                max_turns=args.max_turns,
                enable_thinking=True,
                max_tokens=args.max_turn_tokens,
                render_size=512,
                device="cuda",
                episode_dir=ep_dir,
                result_json_path=res_p,
                video_mode="all",
                video_crf=26,
                video_substep_stride=4,
                save_turn_pngs=False,
                save_final_frame=True,
                vlm_timeout=300.0,
                verbose=False,
                prompt_mode="pure",
                rigid_3pt_guard=True,
                experiment_tag="ab_arm_a_v985b_pure_16t",
            )
            tag = "SUCCESS" if res["success"] else "FAIL"
            print(
                f"[Arm A v9.8.5b] {suite} t{tid:02d} -> {tag} "
                f"(turns={res['turns']}, vlm={res['total_vlm_time_s']}s, tot={time.time()-t0:.1f}s)",
                flush=True,
            )
        else:
            res = run_pear_rl_rollout_episode(
                suite_name=suite,
                task_id=tid,
                trial_id=tr,
                planner_url=args.planner_url,
                grounder_url=args.grounder_url,
                model=args.model,
                sam2_ckpt=args.sam2_ckpt,
                shared_predictor=shared_pred,
                out_dir=out_dir,
                max_turns=args.max_turns,
                max_turn_tokens=args.max_turn_tokens,
                response_budget=args.response_budget,
                temperature=args.temperature,
                top_p=args.top_p,
                vlm_timeout=300.0,
                video_crf=26,
                video_substep_stride=4,
            )
            tag = "SUCCESS" if res["success"] else f"FAIL({res.get('end_reason')})"
            print(
                f"[Arm B PEAR-RL] {suite} t{tid:02d} -> {tag} "
                f"(turns={res['turns']}, max_ptok={res.get('max_prompt_tokens', 0)}, "
                f"vlm={res.get('total_vlm_time_s', 0)}s, tot={time.time()-t0:.1f}s"
                f"{', parse_err=' + str(res.get('parse_error', ''))[:60] if res.get('parse_error') else ''})",
                flush=True,
            )

        gc.collect()
        try:
            import torch  # type: ignore
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def build_report(root_dir: Path, tasks: list[tuple[str, int, int]]) -> dict[str, Any]:
    arm_a_dir = root_dir / "arm_a_v985b"
    arm_b_dir = root_dir / "arm_b_pear_rl"

    rows = []
    suites = ("libero_spatial", "libero_object", "libero_goal")
    per_suite = {s: {"n": 0, "a_succ": 0, "b_succ": 0} for s in suites}

    for suite, tid, tr in tasks:
        ep_name = f"{suite}_t{tid:02d}_tr{tr:02d}"
        pa = arm_a_dir / ep_name / "trajectory.json"
        pb = arm_b_dir / ep_name / "trajectory.json"
        da = json.loads(pa.read_text()) if pa.exists() else {}
        db = json.loads(pb.read_text()) if pb.exists() else {}

        sa = bool(da.get("success", False))
        sb = bool(db.get("success", False))
        per_suite[suite]["n"] += 1
        per_suite[suite]["a_succ"] += int(sa)
        per_suite[suite]["b_succ"] += int(sb)
        rows.append({
            "suite": suite,
            "task_id": tid,
            "trial": tr,
            "instruction": da.get("instruction") or db.get("instruction") or "",
            "arm_a_success": sa,
            "arm_a_turns": da.get("turns"),
            "arm_a_time_s": da.get("total_time_s"),
            "arm_a_video": f"arm_a_v985b/{ep_name}/rollout.mp4",
            "arm_b_success": sb,
            "arm_b_turns": db.get("turns"),
            "arm_b_end_reason": db.get("end_reason"),
            "arm_b_parse_error": db.get("parse_error"),
            "arm_b_max_prompt_tokens": db.get("max_prompt_tokens"),
            "arm_b_time_s": db.get("total_time_s"),
            "arm_b_video": f"arm_b_pear_rl/{ep_name}/rollout.mp4",
        })

    n_tot = len(rows)
    a_tot = sum(1 for r in rows if r["arm_a_success"])
    b_tot = sum(1 for r in rows if r["arm_b_success"])
    b_parse_fails = sum(1 for r in rows if r["arm_b_end_reason"] == "parse")
    b_budget_fails = sum(1 for r in rows if r["arm_b_end_reason"] == "budget")

    summary = {
        "num_tasks": n_tot,
        "arm_a_v985b": {"successes": a_tot, "sr_pct": round(100.0 * a_tot / max(n_tot, 1), 1)},
        "arm_b_pear_rl": {
            "successes": b_tot,
            "sr_pct": round(100.0 * b_tot / max(n_tot, 1), 1),
            "parse_terminations": b_parse_fails,
            "budget_terminations": b_budget_fails,
        },
        "per_suite": per_suite,
        "tasks": rows,
    }
    (root_dir / "ab_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = [
        "# 12-Task LIBERO A/B Rollout Report: Original `v9.8.5b` vs PEAR RL Rollout",
        "",
        f"- **Arm A (`v9.8.5b` Original Harness, 16T, single-turn 3 imgs + text history, temp=0.6)**: **{a_tot} / {n_tot} ({summary['arm_a_v985b']['sr_pct']}%)**",
        f"- **Arm B (`PEAR RL Rollout`, 16T, cumulative multi-turn + `<think>`, temp=1.0, top_p=1.0)**: **{b_tot} / {n_tot} ({summary['arm_b_pear_rl']['sr_pct']}%)** *(parse kills: {b_parse_fails}, budget kills: {b_budget_fails})*",
        "",
        "## Per-Suite Summary",
        "| Suite | Tasks | Arm A (`v9.8.5b`) | Arm B (`PEAR RL Rollout`) |",
        "|---|---:|---:|---:|",
    ]
    for s in suites:
        st = per_suite[s]
        lines.append(
            f"| `{s}` | {st['n']} | **{st['a_succ']}/{st['n']}** ({100.0*st['a_succ']/max(st['n'],1):.0f}%) | "
            f"**{st['b_succ']}/{st['n']}** ({100.0*st['b_succ']/max(st['n'],1):.0f}%) |"
        )
    lines.extend([
        f"| **Total** | **{n_tot}** | **{a_tot}/{n_tot} ({summary['arm_a_v985b']['sr_pct']}%)** | **{b_tot}/{n_tot} ({summary['arm_b_pear_rl']['sr_pct']}%)** |",
        "",
        "## Per-Task Breakdown",
        "| Suite / Task | Instruction | Arm A (`v9.8.5b`) | Arm B (`PEAR RL`) | Arm B Max Tok / End |",
        "|---|---|---|---|---|",
    ])
    for r in rows:
        a_str = f"{'PASS' if r['arm_a_success'] else 'FAIL'} ({r['arm_a_turns']}T, {r['arm_a_time_s']}s)"
        b_str = f"{'PASS' if r['arm_b_success'] else 'FAIL'} ({r['arm_b_turns']}T, {r['arm_b_time_s']}s)"
        b_meta = f"{r['arm_b_max_prompt_tokens']} / {r['arm_b_end_reason']}"
        lines.append(f"| `{r['suite']}:t{r['task_id']:02d}` | {r['instruction']} | {a_str} | {b_str} | {b_meta} |")

    (root_dir / "AB_REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="12-Task LIBERO A/B Rollout Comparison: v9.8.5b vs PEAR RL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    pw = sub.add_parser("worker")
    pw.add_argument("--arm", required=True, choices=["v985b", "pear_rl"])
    pw.add_argument("--specs", nargs="+", required=True)
    pw.add_argument("--out-dir", required=True)
    pw.add_argument("--planner-url", required=True)
    pw.add_argument("--grounder-url", default="http://127.0.0.1:18020/v1")
    pw.add_argument("--model", default="qwen35-9b")
    pw.add_argument("--sam2-ckpt", default="/home/wxn/cgvm_pilot_20261030/weights/sam2.1_hiera_large.pt")
    pw.add_argument("--max-turns", type=int, default=16)
    pw.add_argument("--max-turn-tokens", type=int, default=2048)
    pw.add_argument("--response-budget", type=int, default=40960)
    pw.add_argument("--temperature", type=float, default=1.0)
    pw.add_argument("--top-p", type=float, default=1.0)
    pw.add_argument("--overwrite", action="store_true")

    pr = sub.add_parser("report")
    pr.add_argument("--root-dir", required=True)

    args = parser.parse_args()
    if args.cmd == "worker":
        run_worker(args)
    else:
        build_report(Path(args.root_dir), DEFAULT_12_TASKS)


if __name__ == "__main__":
    main()
