"""Run independent LIBERO environments, sharing one local vLLM and one SAM3 service."""

import concurrent.futures as cf
import json
import os
import runpy
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

folder = Path(__file__).resolve().parent
api = "http://127.0.0.1:" + str(int(os.getenv("RUA_PORT", "29470")))
sam = "http://127.0.0.1:" + str(int(os.getenv("SAM3_PORT", "29171")))
model = "Fast-RUA-27B-RL"
if sys.argv[1:2] == ["worker"]:
    from rua_harness.runtime.llm import Gateway

    base = Gateway.body

    def body(self, *a, **kw):
        d = base(self, *a, **kw)
        d.update(
            temperature=float(os.getenv("RUA_TEMP", "0")),
            seed=int(os.getenv("RUA_RNG", "0")),
            max_tokens=768,
            chat_template_kwargs={"enable_thinking": False},
        )
        return d

    Gateway.body = body
    sys.argv = sys.argv[1:]
    runpy.run_module("rua_harness.benches.run", run_name="__main__")
    sys.exit()


def now():
    return round(time.time(), 4)


def get(url):
    with urllib.request.urlopen(url, timeout=4) as f:
        return json.load(f)


def work(spec):
    name, suite, task, seed = spec
    output = trial / name
    output.mkdir()
    from pipeline import eligible

    key = eligible(suite, task, seed)
    teacher = dict(
        model=model,
        runner="vllm",
        revision=os.getenv("RUA_REVISION")
        or json.loads(Path("tmp/list").read_text())["Data"]["Files"][0]["Revision"],
        start=now(),
        suite=suite,
        task=task,
        seed=seed,
        state_hash=key["state_hash"],
        val400=False,
        history=key["pooled_count"],
        temperature=float(os.getenv("RUA_TEMP", "0")),
        rng=int(os.getenv("RUA_RNG", "0")),
    )
    (output / "teacher.json").write_text(json.dumps(teacher))
    opts = [
        "api=openai",
        "api_base=" + api + "/v1",
        "model=" + model,
        "sam3_url=" + sam,
        "responses=false",
        "stream=false",
        "reasoning_effort=",
        "depth=true",
        "max_turns=24",
        "budget_s=900",
        "images_max=10",
        "images_low=6",
    ]
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "worker",
        "--bench",
        "libero",
        "--task",
        f"{suite}_t{task}",
        "--seed",
        str(seed),
        "--profile",
        "libero",
        "--python",
        sys.executable,
        "--out",
        str(output),
    ]
    for o in opts:
        cmd += ["--set", o]
    print("start", name, time.ctime(), flush=True)
    with (output / "run.log").open("w") as f:
        p = subprocess.run(
            cmd,
            env=dict(
                os.environ,
                TEACHER_TRACE=str(output / "motion.jsonl"),
                OPENAI_API_KEY="local",
                NO_PROXY="127.0.0.1,localhost",
            ),
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    result = next(output.glob("libero*/result.json"), None)
    r = json.loads(result.read_text()) if result else {}
    end = now()
    teacher.update(
        name=name,
        end=end,
        elapsed=round(end - teacher["start"], 2),
        success=bool(p.returncode == 0 and r.get("success") and (output / "motion.jsonl").is_file()),
        turns=r.get("turns"),
        steps=r.get("step"),
        code=p.returncode,
    )
    (output / "stats.json").write_text(json.dumps(teacher))
    print(name, teacher["elapsed"], teacher["success"], teacher["turns"], flush=True)
    return teacher


if __name__ == "__main__":
    trial = folder / sys.argv[1]
    trial.mkdir()
    specs = [(n, s, int(t), int(i)) for n, s, t, i in [z.split(":") for z in sys.argv[2:]]]
    for i in range(160):
        try:
            assert get(api + "/v1/models")["data"][0]["id"] == model
            assert get(sam + "/health")["ok"]
            break
        except Exception:
            time.sleep(3)
    else:
        raise RuntimeError("endpoints not ready")
    start = now()
    with cf.ThreadPoolExecutor(max_workers=min(4, len(specs))) as ex:
        res = list(ex.map(work, specs))
    print("done", now() - start)
    (trial / "total.json").write_text(json.dumps(dict(start=start, end=now(), results=res), indent=2))
