"""Wait on the producer's shared filesystem before starting the RL runtime."""
import json
import re
import sys
import time
from pathlib import Path

MODEL = "/job_data/wiggle2click/sft4500_generalv2_a3_4ep_fresh/epoch_4.0"


def ready(root, now):
    log = root / "launcher.log"
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 524288))
        tail = stream.read().decode(errors="replace")
    if "SFT_4500_EPOCH4_COMPLETE" in tail.splitlines():
        ckpt = root / "epoch_4.0"
        meta = json.loads((ckpt / "SFT_CKPT_META.json").read_text())
        if not (f"EPOCH4_LOAD_OK {MODEL} step=9116" in tail
                and (root / "SFT_DONE.txt").read_text().strip() == MODEL
                and (ckpt / "SFT_DONE.txt").read_text().strip() == "step=9116 epoch=4.0 tag=epoch_4.0"
                and meta["epoch_float"] == 4.0 and meta["step"] == meta["total_steps"] == 9116
                and meta["train_mode"] == "full" and meta["ablation"] == "A3"):
            raise SystemExit("SFT terminal markers disagree; refusing RL")
        return True
    # The optional causal-conv probe also prints an AssertionError on a normal run.
    if re.search(r"ChildFailedError|^\[rank\d+\]: .*?(?:Error|Exception):|^torchrun failed", tail, re.M):
        raise SystemExit("SFT training failed; refusing RL")
    if now - max(log.stat().st_mtime, (root / "train_steps.jsonl").stat().st_mtime) > 2700:
        raise SystemExit("No SFT progress for 45 minutes; releasing the node")
    return False


def wait(root):
    start = time.monotonic()
    print(f"SFT_WAIT source={root} target=epoch_4.0 step=9116", flush=True)
    for i in range(1440):
        try:
            if ready(root, time.time()):
                print("SFT_VERIFIED step=9116", flush=True)
                return
        except (OSError, json.JSONDecodeError) as exc:
            if time.monotonic() - start > 600 and not root.is_dir():
                raise SystemExit(f"SFT directory not mounted: {root}") from exc
            if i % 10 == 0:
                print(f"SFT_WAIT read pending: {exc}", flush=True)
        if i % 10 == 0:
            print(f"SFT_WAIT elapsed={time.monotonic() - start:.0f}s", flush=True)
        time.sleep(30)
    raise SystemExit("SFT wait exceeded 12 hours; releasing the node")


if __name__ == "__main__":
    wait(Path(sys.argv[1]))
