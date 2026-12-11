"""CPU-only release manifest/archive builder; never refreshes math admission.

Changing a kernel or its source contract still requires separate qualification.
This tool does not fabricate, update or approve numerical/coverage evidence.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fengwu_version import VERSION, REVISION

EXCLUDED = {
    "__pycache__",
    ".git",
    "TempFile",
    "logs",
    "debug_results",
    "outputs",
    "releases",
    "vendor",
    "fengwu_era5",
}
TOP = {
    "README.md",
    "README_zh-CN.md",
    "NOTICE.md",
    "requirements.txt",
    ".gitignore",
    ".gitattributes",
    "fengwu_version.py",
    "provenance.json",
    "integration_contract_changes.json",
}
TOP.add("guard_migrations.json")
TOP.add("integration_20261020.json")
FOLDERS = {"docs", "fengwu_runtime", "fengwu_gems", "scripts", "tests", "FengWu_train", "FengWu"}
EXTENSIONS = {".py", ".json", ".yaml", ".yml", ".sh", ".cpp", ".so", ".md", ".txt"}


def source_files():
    for p in sorted(ROOT.rglob("*"), key=lambda value: value.relative_to(ROOT).as_posix()):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDED for part in rel.parts) or rel.as_posix().startswith(
            "FengWu/model/"
        ):
            continue
        top = rel.parts[0]
        if rel.as_posix() in TOP or (
            top in FOLDERS and (p.suffix in EXTENSIONS or p.name == "LICENSE.FlagGems")
        ):
            yield p


def build(archive=None):
    paths = list(source_files())
    files = {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }
    manifest = {
        "version": VERSION,
        "revision": REVISION,
        "hardware_acceptance": "see external deployment/validation ledger, not implied by packaging",
        "files": files,
    }
    (ROOT / "release.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode("utf8"))
    if archive is not None:
        archive = Path(archive)
        archive.parent.mkdir(parents=True, exist_ok=True)
        # Destination filename and build time must not change the archive bytes.
        with archive.open("wb") as output:
            with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode="w") as bundle:
                    for p in paths + [ROOT / "release.json"]:
                        data = p.read_bytes()
                        entry = tarfile.TarInfo(p.relative_to(ROOT).as_posix())
                        entry.size = len(data)
                        entry.mtime = 0
                        entry.mode = 0o755 if p.suffix == ".sh" else 0o644
                        bundle.addfile(entry, io.BytesIO(data))
    return {
        "version": VERSION,
        "files": len(files),
        "manifest_sha256": hashlib.sha256((ROOT / "release.json").read_bytes()).hexdigest(),
        "archive": None if archive is None else str(archive),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    print(json.dumps(build(parser.parse_args().archive)))
