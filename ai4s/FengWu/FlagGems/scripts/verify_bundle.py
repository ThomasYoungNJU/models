"""Verify source manifests and the bytes that will be imported, without a GPU."""

import argparse
import hashlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "reproduction"))
from rebuild_flaggems import vendor_bytes  # noqa: E402


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paths(root):
    return {
        p.relative_to(root).as_posix(): p
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }


def check_files(name, actual, expected):
    errors = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    if errors:
        raise ValueError(f"{name}: {len(errors)} differences, first paths: {errors[:8]}")


def check_hash(path, digest):
    if sha(path) != digest:
        raise ValueError(f"SHA256 mismatch: {path}")


def verify_base(root, family, export=None):
    """Check prepared and reconstructed sources against the same runtime hashes."""
    inputs = root / "reproduction/fg" / family
    lock = json.loads((inputs / "manifest.json").read_bytes())
    files = paths(root / "bases" / family / "src/flag_gems")
    qualified = lock["qualified_source_sha256"]
    check_files(f"{family} base paths", dict.fromkeys(files), dict.fromkeys(qualified))
    layouts = lock["export_whitespace"]
    for name, path in files.items():
        data = vendor_bytes(path.read_bytes(), layouts.get(name))
        if hashlib.sha256(data).hexdigest() != qualified[name]:
            raise ValueError(f"Vendor source mismatch: {family}/{name}")
        if name in lock["modified_or_added_files"]:
            if (inputs / "patches" / name).read_bytes() != path.read_bytes():
                raise ValueError(f"Reconstruction patch differs: {family}/{name}")
        if export is not None and name in layouts:
            (export / name).write_bytes(data)
    if export is not None:
        check_files(f"{family} export", {n: sha(p) for n, p in paths(export).items()}, qualified)
    return {
        n: h
        for n, h in qualified.items()
        if pathlib.Path(n).suffix in (".py", ".json", ".yaml", ".yml", ".cpp")
    }


def verify(root):
    root = pathlib.Path(root).resolve()
    release = json.loads((root / "release.json").read_bytes())
    if release["bundle_version"] != "1.0.10":
        raise ValueError("Unexpected bundle version")
    expected = {"release.json"}
    counts = {}
    for name, component in release["components"].items():
        manifest = root / component["manifest"]
        check_hash(manifest, component["manifest_sha256"])
        files = json.loads(manifest.read_bytes())
        base = root / component["root"]
        check_files(name, {n: sha(p) for n, p in paths(base).items()}, files)
        counts[name] = len(files)
        expected.add(component["manifest"])
        expected.update((pathlib.PurePosixPath(component["root"]) / x).as_posix() for x in files)
    for name, digest in release["control_files"].items():
        check_hash(root / name, digest)
        expected.add(name)
    actual = paths(root)
    check_files("bundle paths", dict.fromkeys(actual), dict.fromkeys(expected))
    supplement = root / "supplement/fengwu_gems"
    catalog = json.loads((supplement / "catalog.json").read_bytes())
    if set(catalog) != {"ascend", "hcu", "mthreads", "metax", "thead"}:
        raise ValueError("Unexpected platform list")
    for family, entry in catalog.items():
        check_files(f"{family} loader", verify_base(root, family), entry["required_base_sources"])
        check_files(
            f"{family} overlay",
            {n: sha(p) for n, p in paths(supplement / "backends" / family).items()},
            entry["files"],
        )
    model = root.parent / "fengwu"
    if (model / "release.json").is_file():
        check_hash(model / "release.json", release["model_release_manifest_sha256"])
        for name, path in paths(root / "supplement").items():
            check_hash(model / name, sha(path))
    return {
        "bundle_version": release["bundle_version"],
        "verified_components": counts,
        "platforms": list(catalog),
        "full_vendor_bases_exact": True,
        "supplement_catalog_exact": True,
        "h100_FlagGems": "off",
        "files": len(actual),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1]
    )
    print(json.dumps(verify(parser.parse_args().root), ensure_ascii=False, indent=2))
