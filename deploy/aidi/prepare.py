"""Build the V2 AIDI package on Linux or verify the portable source files."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

here = Path(__file__).resolve().parent
repo = here.parents[1]
system_files = {
    "bin/ss.real": Path("/usr/sbin/ss"),
    "bin/libmnl.so.0": Path("/usr/lib64/libmnl.so.0"),
}
manifest = json.loads((here / "sha256.json").read_text())


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"V2 SHA-256 mismatch: {path}")


def prepare(dst):
    sources = {}
    for name, expected in manifest.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(name)
        if dst is None and name in system_files:
            continue
        src = system_files.get(name, here / "package" / path)
        if path.parts[0] == "Wiggle2Click-RL":
            src = repo / path.relative_to("Wiggle2Click-RL")
        verify(src, expected)
        sources[name] = src
    if dst is None:
        print(f"Verified {len(sources)} source files. Linux host binaries excluded.")
        return
    dst.mkdir(parents=True, exist_ok=False)
    for name, src in sources.items():
        target = dst / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
        if name in system_files:
            target.chmod(0o700 if name == "bin/ss.real" else 0o600)
        elif name.endswith(".sh") or name == "bin/ss":
            target.chmod(0o755)
        verify(target, manifest[name])
    print(f"Verified {len(sources)} files in {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check sources only, without building")
    parser.add_argument("output", nargs="?", type=Path, help="New AIDI upload directory")
    args = parser.parse_args()
    if args.check == (args.output is not None):
        parser.error("specify either --check or a new output directory")
    prepare(None if args.check else args.output.resolve())
