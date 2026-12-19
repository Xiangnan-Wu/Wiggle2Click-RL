"""Stage the Step 20 queue before the timed TransferQueue RPCs on this one-node job."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

def stage(src, scratch, sizes, hashes, reserve=32 << 30):
    queue = [k for k in sizes if k.startswith("transfer_queue/")]
    free = shutil.disk_usage(scratch).free
    if free < sum(sizes[k] for k in queue) + reserve:
        raise OSError(f"Insufficient scratch for Step20 queue: {scratch} free={free}")
    complete = free >= sum(sizes.values()) + reserve
    dst = Path(tempfile.mkdtemp(prefix="v1-resume-", dir=scratch)) / "global_step_20"
    dst.mkdir()
    if not complete:
        for key in ("actor", "data.pt"):
            (dst / key).symlink_to(src / key)
    files = list(sizes) if complete else queue
    print(f"STEP20_STAGE_BEGIN scratch={dst} files={len(files)} bytes={sum(sizes[k] for k in files)}", file=sys.stderr, flush=True)

    def copy(key):
        target = dst / key
        target.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                digest = hashlib.sha256()
                with (src / key).open("rb") as inp, target.open("wb") as out:
                    while chunk := inp.read(8 << 20):
                        out.write(chunk)
                        digest.update(chunk)
                if target.stat().st_size != sizes[key] or digest.hexdigest() != hashes[key]:
                    raise OSError(f"Step 20 checksum mismatch: {key}")
                print(f"STEP20_STAGED {key} bytes={sizes[key]}", file=sys.stderr, flush=True)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(attempt + 1)
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(copy, sorted(files, key=lambda k: -sizes[k])))
    return dst

if __name__ == "__main__":
    src, local = map(Path, sys.argv[1:])
    sizes = json.loads(Path(__file__).with_name("step20-sizes.json").read_text())
    hashes = json.loads(Path(__file__).with_name("step20-sha256.json").read_text())
    need = sum(n for k,n in sizes.items() if k.startswith("transfer_queue/")) + (32 << 30)
    if shutil.disk_usage(local).free < need:
        local = Path("/cluster_tmp")
        print("STEP20_STAGE_FALLBACK shared cluster scratch", file=sys.stderr, flush=True)
    print(stage(src, local, sizes, hashes))
