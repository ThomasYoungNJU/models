"""Rebuild an exact vendor FG base from an untouched, SHA-pinned original."""

import argparse
import hashlib
import json
import pathlib
import shutil

from rebuild_flaggems import rebuild

HERE = pathlib.Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--platform", required=True, choices=["ascend", "metax", "mthreads", "thead", "hcu"]
    )
    p.add_argument("--original", required=True, type=pathlib.Path)
    p.add_argument(
        "--output", required=True, type=pathlib.Path, help="New, nonexistent personal staging root"
    )
    a = p.parse_args()
    m = json.loads((HERE / "fg" / a.platform / "manifest.json").read_text(encoding="utf8"))
    archive = a.original.resolve()
    target = a.output.resolve()
    if target.exists():
        p.error("Output already exists; inspect existing sources; never overwrite")
    if not archive.is_file():
        p.error("Original archive is missing")
    if hashlib.sha256(archive.read_bytes()).hexdigest() != m["original_archive_sha256"]:
        p.error("Untouched original SHA256 does not match the pinned input")
    target.mkdir(parents=True)
    (target / "sources").mkdir()
    (target / "deploy/fg").mkdir(parents=True)
    name = "original.whl" if m["original_archive_format"] == "wheel" else "original.tar.gz"
    shutil.copyfile(archive, target / "sources" / name)
    shutil.copytree(HERE / "fg" / a.platform, target / "deploy/fg" / a.platform)
    print(json.dumps(rebuild(target, a.platform), indent=2))


if __name__ == "__main__":
    main()
