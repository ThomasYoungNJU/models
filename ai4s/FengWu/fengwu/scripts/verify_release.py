"""CPU-only package integrity check; does not imply device acceptance."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT / "release.json").read_text(encoding="utf8"))
    for rel, expected in manifest["files"].items():
        path = ROOT / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError("Release content differs: " + rel)
    return {
        "version": manifest["version"],
        "files": len(manifest["files"]),
        "state": "source_integrity_only",
    }


if __name__ == "__main__":
    print(json.dumps(verify()))
