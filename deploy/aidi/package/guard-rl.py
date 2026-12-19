"""Stop a broken simulator retry loop even when Ray keeps the job alive."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def check(run, idle_since, now):
    try:
        with (run / "train.log").open("rb") as f:
            f.seek(max(0, os.fstat(f.fileno()).st_size - 512_000))
            if f.read().count(b"RuntimeError: The MUJOCO_EGL_DEVICE_ID") >= 3:
                raise RuntimeError("repeated LIBERO EGL device failures")
        p = json.loads((run / "progress.json").read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return idle_since
    s, e = p["stats"], p["engine_metrics"]
    if (p["trainer"]["phase"] == "step" and s.get("inflight_groups")
            and not (s["finished"] or s["available_groups"] or e["running"]
                     or e["waiting"] or e["gen_tps"] or e["prompt_tps"])):
        if idle_since is not None and now - idle_since >= 900:
            raise RuntimeError("15 min with pending rollouts, no generation and no trajectories")
        return now if idle_since is None else idle_since
    return None


if __name__ == "__main__":
    run = Path(os.environ["RL_RUN_DIR"])
    proc = subprocess.Popen(sys.argv[1:], start_new_session=True)
    idle_since = None
    try:
        while True:
            try:
                sys.exit(proc.wait(timeout=30))
            except subprocess.TimeoutExpired:
                idle_since = check(run, idle_since, time.monotonic())
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
