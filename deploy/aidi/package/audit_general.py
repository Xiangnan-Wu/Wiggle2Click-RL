"""Check the complete General v2 pack with the actual SFT bucket loader."""

import importlib.util
import json
import sys
from pathlib import Path

from rft_gate import check, rows

TOTALS = dict(vqa_distill=19431, nat_grounding=15545, cua_grounding=7772, cua_traj=3886)


def audit(root, schedule):
    root = root.resolve()
    seen = set()
    for bucket, n in TOTALS.items():
        data = rows(root / f"bucket_{bucket}.jsonl")
        check(len(data) == n, f"{bucket}: expected {n}, found {len(data)}")
        for r in data:
            for m in r["messages"]:
                if not isinstance(m["content"], list):
                    continue
                for part in m["content"]:
                    if part["type"] != "image" or part["image"] in seen:
                        continue
                    name = Path(part["image"])
                    resolved = (root / name).resolve()
                    check(not name.is_absolute() and resolved.is_relative_to(root), f"unsafe image path: {name}")
                    with resolved.open("rb") as f:
                        check(f.read(1), f"empty image: {name}")
                    seen.add(part["image"])
    spec = importlib.util.spec_from_file_location("schedule", schedule)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    n_loaded = {k: len(v) for k, v in module.load_general_buckets(root).items()}
    check(n_loaded == TOTALS, f"loader dropped data: {n_loaded}")
    print(json.dumps({"rows": n_loaded, "total": sum(n_loaded.values()), "referenced_images": len(seen)}))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))
