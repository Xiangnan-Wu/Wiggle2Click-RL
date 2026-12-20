"""Measure conversion, semantic grounding and stable replay, with no geometric teacher fallback."""

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

base = Path(__file__).resolve().parent
c = base / "calibrated"
env = dict(os.environ, PYTHONPATH=f"{c}:{base}:" + os.getenv("PYTHONPATH", ""))
env.pop("TEACHER_TRACE", None)


def run(src, d):
    d.mkdir(parents=True, exist_ok=False)
    info = dict(start=time.time(), src=str(src), steps=[], ok=False)

    def save():
        (d / "convert.json").write_text(json.dumps(info, indent=2))

    def stage(k, name, *args, pre="0"):
        start = time.time()
        with (d / (k + ".log")).open("w") as log:
            r = subprocess.run(
                [sys.executable, "-u", str(c / (name + ".py")), *map(str, args)],
                env=dict(env, PREALIGN=pre),
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=320,
            )
        info["steps"].append(
            dict(name=k, code=r.returncode, end=time.time(), seconds=round(time.time() - start, 2))
        )
        save()
        if r.returncode:
            raise ValueError(k)

    try:
        save()
        stage("physics", "teacher_check", src, d / "native")
        if not json.loads((d / "native/teacher_physics.json").read_text())["eligible_pick_place"]:
            raise ValueError("ineligible teacher action")
        for mode in ["0", "1"]:
            data = d / ("raw" + mode)
            try:
                stage("compile" + mode, "replay", src, data, pre=mode)
                if not json.loads((data / "summary.json").read_text())["replay_success"]:
                    raise ValueError("replay_failed" + mode)
                observed = d / ("observed" + mode)
                stage("observe" + mode, "inspect_replay", data, observed)
                if not json.loads((observed / "trace.json").read_text())["stability"]["stable"]:
                    raise ValueError("unstable" + mode)
                break
            except ValueError as e:
                if mode == "1" or "observe" in str(e):
                    raise
        stage("promote", "promote", observed, d / "data")
        stage("repeat", "repeat_v3", d / "data")
        summary = json.loads((d / "data/summary.json").read_text())
        assert summary["tracker"] == "CalibratedHand" and summary["grounder_samples"] > 0
        info.update(ok=True, prealign=mode, planner=summary["turns"], dual=summary["grounder_samples"] // 2)
    except Exception as e:
        info["reason"] = str(e)
        traceback.print_exc()
    info["end"] = time.time()
    info["elapsed"] = round(info["end"] - info["start"], 3)
    save()
    print(d.name, info["elapsed"], info["ok"], info.get("reason", ""), flush=True)
    if not info["ok"]:
        raise RuntimeError(f"conversion failed at {info['reason']} ({d})")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
