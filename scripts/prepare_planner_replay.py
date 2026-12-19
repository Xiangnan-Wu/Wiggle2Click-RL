"""Stage just the frozen Planner file and its referenced frames on one trainer node."""
import hashlib
import json
import shutil
import sys
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PLANNER_SHA = "19d4bf28211d021e515aad35a611f41eb89d88b5097e8aaa5948d1db39df6f90"


def stage(source, root):
    bucket = source.parent.parent
    seed = bucket / "sft-bnyangzzz-08c560d"
    root.mkdir(parents=True, exist_ok=True)
    planner = root / "planner_sft.jsonl"
    with tarfile.open(source / "metadata.tar.gz") as archive:
        raw = archive.extractfile("planner_sft.jsonl").read()
    if hashlib.sha256(raw).hexdigest() != PLANNER_SHA:
        raise ValueError("Expected the frozen SFT4500 Planner JSONL")
    planner.write_bytes(raw)
    wanted = {b["image"] for line in raw.splitlines() for m in json.loads(line)["messages"]
              if m["role"] == "user" for b in m["content"] if b["type"] == "image"}
    del raw

    def copy(name, stream):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as out:
            shutil.copyfileobj(stream, out)

    def images(item):
        path, digest = item
        found = set()
        with path.open("rb") as src:
            # Hash the same bytes used for decoding. Never unpack non-Planner members.
            sha = hashlib.sha256()
            class Reader:
                def read(self, size):
                    block = src.read(size)
                    sha.update(block)
                    return block
            reader = Reader()
            with tarfile.open(fileobj=reader, mode="r|*", bufsize=1 << 20) as archive:
                for member in archive:
                    name = member.name.removeprefix("wiggle_pure_air_sft_merged_1400/")
                    if name in wanted and member.isfile():
                        copy(name, archive.extractfile(member))
                        found.add(name)
            while reader.read(1 << 20):
                pass
            if sha.hexdigest() != digest:
                raise ValueError(f"Bad image bundle: {path}")
        return found

    def teacher():
        path = bucket / "datasets/teacher100-v1/Wiggle2Click_NeonHigh99_Codex1_100_20261217.zip"
        found = set()
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() != "e25efa924be5edb46652fae5b6ce9c586a85cae897243a4192f48191865db973":
                raise ValueError("Bad teacher image bundle")
            src.seek(0)
            with zipfile.ZipFile(src) as z:
                for name in wanted:
                    if name.startswith("images/teacher100_20261217/"):
                        with z.open(name.replace("teacher100_20261217/", "", 1)) as frame:
                            copy(name, frame)
                        found.add(name)
        return found

    base = [(seed / name, sha) for sha, name in
            (line.split() for line in (seed / "SHA256SUMS.txt").read_text().splitlines())
            if name.startswith("robot_1400_images_")]
    chunks = json.loads((source / "data.json").read_text())["archives"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        teachers = pool.submit(teacher)
        found = set().union(*pool.map(images, base + [(source / a["file"], a["sha256"]) for a in chunks]))
        found.update(teachers.result())
    if found != wanted:
        raise ValueError(f"Missing {len(wanted - found)} Planner images")
    print(f"Verified {len(found)} distinct Planner frames", flush=True)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
