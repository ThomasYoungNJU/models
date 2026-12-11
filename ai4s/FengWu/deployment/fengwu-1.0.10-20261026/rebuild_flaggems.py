"""Reconstruct an exact qualified FG source tree from an untouched original."""

import hashlib
import json
import pathlib
import tarfile
import zipfile


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def vendor_bytes(data, layout):
    """Restore vendor line endings and trailing whitespace before digest verification."""
    if not layout:
        return data
    lines = data.rstrip(b" \t\r\n").split(b"\n")
    if layout["crlf"]:
        lines[:-1] = [line + b"\r" for line in lines[:-1]]
    for index, suffix in layout.get("suffix", {}).items():
        if suffix.strip(" \t\r"):
            raise ValueError("Invalid whitespace metadata")
        lines[int(index)] = lines[int(index)].rstrip(b"\r") + suffix.encode("ascii")
    if layout["end"].strip(" \r\t\n"):
        raise ValueError("Invalid file ending")
    return b"\n".join(lines) + layout["end"].encode("ascii")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_file(root, name, data):
    rel = pathlib.PurePosixPath(name)
    require(not rel.is_absolute() and ".." not in rel.parts, f"Unsafe path: {name}")
    p = root / pathlib.Path(name)
    require(p.resolve().is_relative_to(root.resolve()), f"Path outside staging: {name}")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def rebuild(ai4s, family):
    ai4s = pathlib.Path(ai4s)
    kit = ai4s / "deploy"
    meta = json.loads((kit / "fg" / family / "manifest.json").read_text())
    archive = (
        ai4s
        / "sources"
        / ("original.whl" if meta["original_archive_format"] == "wheel" else "original.tar.gz")
    )
    require(sha(archive) == meta["original_archive_sha256"], "Original archive SHA256 mismatch")
    pristine = ai4s / "sources/FlagGems-pristine"
    active = ai4s / "FlagGems"
    require(
        not pristine.exists() and not active.exists(),
        "Existing source tree: inspect receipt, never overwrite",
    )
    pristine.mkdir()
    active.mkdir()
    if meta["original_archive_format"] == "wheel":
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.startswith("flag_gems/") and not name.endswith("/"):
                    safe_file(pristine, "src/" + name, z.read(name))
    else:
        with tarfile.open(archive, "r:gz") as t:
            for item in t.getmembers():
                if item.isfile():
                    safe_file(pristine, item.name, t.extractfile(item).read())
    package = pristine / "src/flag_gems"
    clean = {p.relative_to(package).as_posix(): sha(p) for p in package.rglob("*") if p.is_file()}
    require(clean == meta["pristine_package_sha256"], "Original source bytes differ")
    require(
        not any(n.startswith("fengwu_") or "/fengwu_" in n for n in clean),
        "Expected pristine source",
    )
    # Preserve a separate untouched extraction before applying any changes.
    for p in pristine.rglob("*"):
        if p.is_file():
            safe_file(active, p.relative_to(pristine).as_posix(), p.read_bytes())
    target = active / "src/flag_gems"
    for name in meta["removed_pristine_files"]:
        p = target / name
        require(
            p.resolve().is_relative_to(target.resolve()) and p.is_file(),
            f"Invalid removal path: {name}",
        )
        p.unlink()
    patchroot = kit / "fg" / family / "patches"
    for name, record in meta["modified_or_added_files"].items():
        p = patchroot / name
        data = vendor_bytes(p.read_bytes(), meta["export_whitespace"].get(name))
        require(
            hashlib.sha256(data).hexdigest() == record["qualified_sha256"],
            f"Patch mismatch: {name}",
        )
        safe_file(target, name, data)
    actual = {p.relative_to(target).as_posix(): sha(p) for p in target.rglob("*") if p.is_file()}
    require(actual == meta["qualified_source_sha256"], "Rebuilt FG differs from accepted base")
    proof = {
        "family": family,
        "original_source": meta["original_source"],
        "original_archive_sha256": meta["original_archive_sha256"],
        "pristine_files": len(clean),
        "pristine_unmodified_verified": True,
        "applied_files": len(meta["modified_or_added_files"]),
        "removed_files": meta["removed_pristine_files"],
        "qualified_files": len(actual),
        "qualified_full_source_exact": True,
        "original_and_active_separate": True,
        "source": str(target),
    }
    (active / "FG_SOURCE_RECEIPT.json").write_text(json.dumps(proof, indent=2) + "\n")
    (kit / "flaggems_rebuild_receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
    return proof


if __name__ == "__main__":
    import sys

    print(json.dumps(rebuild(sys.argv[1], sys.argv[2])))
