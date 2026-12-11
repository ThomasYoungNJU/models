"""Strict, process-local source overlay with a frozen vendor-base prerequisite."""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.util
import json
import sys
from pathlib import Path

from fengwu_version import VERSION

_ACTIVE = None


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SupplementFinder(importlib.abc.MetaPathFinder):
    """Only intercept qualified project modules, never the vendor package root."""

    def __init__(self, root, files):
        self.modules = {}
        self.loaded = {}
        for name, digest in files.items():
            path = Path(name)
            if path.suffix != ".py":
                continue
            parts = list(path.with_suffix("").parts)
            package = parts[-1] == "__init__"
            if package:
                parts.pop()
            self.modules["flag_gems." + ".".join(parts)] = (root / path, digest, package)

    def find_spec(self, fullname, path=None, target=None):
        selected = self.modules.get(fullname)
        if selected is None:
            return None
        source, digest, package = selected
        if _sha(source) != digest:
            raise ImportError("Project FlagGems supplement changed: " + fullname)
        self.loaded[fullname] = {"source": str(source), "sha256": digest}
        locations = [str(source.parent)] if package else None
        return importlib.util.spec_from_file_location(
            fullname, source, submodule_search_locations=locations
        )


def activate(platform):
    """Verify before any FlagGems import. Fail closed, rather than double-register.

    Existing vendor init/registration hooks are prerequisites, explicitly pinned
    in catalog.json. This is not an installer for arbitrary pristine FG builds.
    """
    global _ACTIVE
    if _ACTIVE is not None:
        if _ACTIVE["platform"] != platform:
            raise RuntimeError("Cannot switch FlagGems backend inside a process")
        return dict(_ACTIVE["status"])
    if "flag_gems" in sys.modules:
        raise RuntimeError("Activate the supplement before importing FlagGems")
    here = Path(__file__).resolve().parent
    catalog = json.loads((here / "catalog.json").read_text(encoding="utf8"))
    if platform not in catalog:
        raise ValueError("No qualified project supplement for " + platform)
    specification = importlib.util.find_spec("flag_gems")
    if specification is None or specification.origin is None:
        raise ImportError("The vendor FlagGems distribution must already be installed")
    base = Path(specification.origin).resolve().parent
    policy = catalog[platform]
    actual_files = {
        p.relative_to(base).as_posix(): _sha(p)
        for p in base.rglob("*")
        if p.is_file()
        and p.suffix in (".py", ".json", ".yaml", ".yml", ".cpp")
        and "__pycache__" not in p.parts
    }
    if actual_files != policy["required_base_sources"]:
        changed = sorted(
            n
            for n, digest in policy["required_base_sources"].items()
            if actual_files.get(n) != digest
        )
        added = sorted(set(actual_files) - set(policy["required_base_sources"]))
        raise RuntimeError(
            f"Unqualified vendor FG source: changed={changed[:8]}, added={added[:8]}"
        )
    root = here / "backends" / platform
    for name, digest in policy["files"].items():
        if _sha(root / name) != digest:
            raise RuntimeError("Supplement source changed: " + name)
    finder = SupplementFinder(root, policy["files"])
    sys.meta_path.insert(0, finder)
    status = {
        "version": VERSION,
        "platform": platform,
        "base": str(base),
        "source_files": len(policy["files"]),
        "installed_sources_modified": False,
        "note": "Loaded module provenance is not successful kernel/coverage evidence",
    }
    _ACTIVE = {"platform": platform, "finder": finder, "status": status}
    return dict(status)


def provenance():
    if _ACTIVE is None:
        return {"state": "inactive", "selected_module_specs": {}}
    return dict(
        state="active", **_ACTIVE["status"], selected_module_specs=dict(_ACTIVE["finder"].loaded)
    )
