"""Reject wrong or incomplete epoch_4.0 checkpoints before loading RL."""

import re
import sys
from pathlib import Path

from rft_gate import check, load


def main(path):
    import torch
    from safetensors import safe_open
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    check(path.name == "epoch_4.0", "wrong checkpoint directory")
    meta = load(path / "SFT_CKPT_META.json")
    match = re.fullmatch(r"step=(\d+) epoch=4\.0 tag=epoch_4\.0\s*", (path / "SFT_DONE.txt").read_text())
    check(match and int(match[1]) == meta["step"] == meta["total_steps"] and meta["epoch_float"] == 4.0,
          "SFT final marker and metadata disagree")
    marker = Path((path.parent / "SFT_DONE.txt").read_text().strip())
    check(marker == path or (path.parts[1] == "running_root" and marker.parts[1] == "job_data"
                            and marker.parts[-3:] == path.parts[-3:]), "wrong SFT completion path")
    check(load(path / "config.json")["model_type"] == "qwen3_5", "wrong model type")
    check((path / "tokenizer.json").stat().st_size > 0, "missing tokenizer")
    index = path / "model.safetensors.index.json"
    if index.exists():
        weight_map = load(index)["weight_map"]
        check(bool(weight_map), "empty shard map")
        for shard in set(weight_map.values()):
            check(Path(shard).name == shard and shard.endswith(".safetensors"), "invalid shard name")
            with safe_open(path / shard, framework="pt", device="cpu") as f:
                check(set(f.keys()) == {k for k, s in weight_map.items() if s == shard}, f"invalid shard: {shard}")
    else:
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
            check(bool(f.keys()), "empty checkpoint")
    AutoProcessor.from_pretrained(path, local_files_only=True)
    _, info = Qwen3_5ForConditionalGeneration.from_pretrained(path, device_map="cpu", dtype=torch.bfloat16,
                    local_files_only=True, output_loading_info=True)
    check(not any(info.get(k) for k in ("missing_keys", "mismatched_keys", "error_msgs")), f"partial load: {info}")
    print(f"EPOCH4_LOAD_OK {path} step={meta['step']}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
