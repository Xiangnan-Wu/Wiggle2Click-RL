"""Paired Step20 validation. Default: verify the frozen design only, no server or simulator."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

import runpy

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs/executor"
# Read the original manifest builder without importing OpenCV/robot backends on a laptop.
validation = runpy.run_path(str(ROOT / "wiggle2click/libero_validation.py"))
expected, manifest = validation["expected"], validation["manifest"]
JOB = "wiggle-v0"


def settings(arm):
    return dict(s.split("=", 1) for s in (CFG / f"{arm}.env").read_text().splitlines() if s)


def messages(cls, result):
    parts = []
    for block in cls.format_observation(result, ""):
        if block["type"] == "text":
            parts.append(block)
        else:
            buf = io.BytesIO()
            block["image"].save(buf, format="PNG")
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": uri}})
    return [{"role": "system", "content": cls.SYSTEM_PROMPT_TEMPLATE},
            {"role": "user", "content": parts}]


def episode(client, cls, key, args):
    from wiggle2click.vlm import parse_planner_command, PlannerFormatError
    start = time.perf_counter()
    suite, task, trial = key
    env = cls(suite, task, trial)
    trace, success, reason, tokens = [], False, "max_turns", 0
    try:
        result = env.open()
        env.agent.vlm.grounding_max_tokens = 256  # validation proxy cap
        for turn in range(1, env.max_turns+1):
            response = client.chat.completions.create(
                model=args.model, messages=messages(cls, result), temperature=0., top_p=1.,
                max_tokens=8192-tokens, extra_body={"top_k": -1, "chat_template_kwargs": {"enable_thinking": True}})
            choice = response.choices[0]
            tokens += response.usage.completion_tokens
            if tokens >= 8192:
                reason = "budget"
                break
            msg = choice.message
            if (getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)) and "</think>" not in (msg.content or ""):
                raise RuntimeError("Use a server preserving raw think boundaries for strict parsing")
            try:
                action, cmd = parse_planner_command(msg.content or "", thinking=True, finish_reason=choice.finish_reason)
            except PlannerFormatError:
                reason = "parse_failure"
                break
            result = env.step(action)
            row = dict(action=cmd.action, turn=turn, executor=result["executor"],
                       reason=result["exit_reason"], moves=result["servo_steps"])
            if cmd.action == "gripper" and cmd.gripper_state == "close":
                feedback = result["outcome"]
                row["empty"] = "EMPTY GRASP" in feedback if "finger gap" in feedback else None
            trace.append(row)
            if result["done"]:
                success = any(r > 0 for r in result["rewards"])
                reason = "success" if success else "env_end"
                break
    finally:
        env.close()
    return dict(arm=args.arm, job=JOB, checkpoint=args.model, global_step=20, rollout_id=uuid.uuid4().hex,
                suite=suite, task_id=task, trial_id=trial, success=success, turns=turn,
                seconds=time.perf_counter()-start, end_reason=reason, actions=trace)


def run_arm(args):
    from openai import OpenAI
    from wiggle_libero.env import WiggleLiberoEnv
    client = OpenAI(base_url=args.url, api_key=os.getenv("WIGGLE_GROUNDER_API_KEY", "EMPTY"))
    if args.model not in {m.id for m in client.models.list().data}:
        raise ValueError("Server must advertise the exact Step20 model path, no generic alias")
    with (args.output / f"{args.arm}.jsonl").open("x") as out:
        for key in sorted(expected()):
            print(json.dumps(episode(client, WiggleLiberoEnv, key, args), allow_nan=False), file=out, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--url", help="Dedicated OpenAI v1 endpoint; same weights for both roles")
    parser.add_argument("--model", help="Full exported HF path including job and global_step_20")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--candidate", choices=["V1","V2","V3","V4","V5"], default="V5")
    parser.add_argument("--arm", choices=["V0","V1","V2","V3","V4","V5"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = (CFG / "libero_val400.json").read_bytes()
    if json.loads(data) != manifest() or len(expected()) != 400:
        raise ValueError("Monitor manifest mismatch")
    cfg = json.loads((CFG / "Step20.json").read_text())
    if hashlib.sha256(data).hexdigest() != cfg["manifest_sha256"] or cfg["job"] != JOB:
        raise ValueError("Source mismatch")
    print(JOB, "step=20", "400 unique states per arm", cfg["manifest_sha256"], "V0 vs", args.candidate)
    if not args.execute:
        return
    if not args.url or not args.output or not args.model or not {JOB, "global_step_20"} <= set(Path(args.model).parts):
        parser.error("Need --url --output --model with source job and global_step_20 path components")
    if args.arm:
        run_arm(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    arms = ["V0", args.candidate]
    # Independent processes: never leak environmental state between arms.
    for arm in arms:
        env = {**os.environ, **cfg["env"], **settings(arm), "WIGGLE_GROUNDER_URL": args.url,
               "WIGGLE_GROUNDER_MODEL": args.model}
        subprocess.run([sys.executable, *sys.argv, "--arm", arm], check=True, env=env)
    from executor_stats import compare
    compare(*(args.output / f"{arm}.jsonl" for arm in arms), args.output)


if __name__ == "__main__":
    main()
