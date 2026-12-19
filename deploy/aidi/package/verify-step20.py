from pathlib import Path
import json
import sys
root = Path(sys.argv[1])
sizes = json.loads(Path(__file__).with_name("step20-sizes.json").read_text())
if root.name != "global_step_20" or len(sizes) != 27:
    raise RuntimeError("Expected full Step 20 checkpoint")
for name, size in sizes.items():
    path = root / name
    with path.open("rb") as f:
        if path.stat().st_size != size or not f.read(1):
            raise RuntimeError(f"Unreadable or truncated file: {path}")
meta = json.loads((root / "transfer_queue/metadata.json").read_text())
if not meta["storage_saved"] or meta["user_metadata"]["global_steps"] != 20:
    raise RuntimeError("TransferQueue must belong to Step 20")
print(f"STEP20_RESUME_PREFLIGHT_OK files={len(sizes)} bytes={sum(sizes.values())}", flush=True)
