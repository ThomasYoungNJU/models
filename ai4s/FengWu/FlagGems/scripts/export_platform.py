"""Export one exact vendor base plus the common supplement; no pip/GPU work."""

import argparse
import json
import pathlib
import shutil

from verify_bundle import verify, verify_base


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--platform", required=True, choices=["ascend", "metax", "mthreads", "thead", "hcu"]
    )
    p.add_argument(
        "--output", required=True, type=pathlib.Path, help="A new, nonexistent personal directory"
    )
    p.add_argument("--root", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parents[1])
    a = p.parse_args()
    root = a.root.resolve()
    out = a.output.resolve()
    verified = verify(root)
    if out.exists():
        p.error("Output already exists; never overwrite a deployment")
    if out.is_relative_to(root):
        p.error("Output must be outside the pinned source bundle")
    out.mkdir(parents=True)
    shutil.copytree(
        root / "bases" / a.platform, out / "FlagGems", ignore=shutil.ignore_patterns("__pycache__")
    )
    verify_base(root, a.platform, export=out / "FlagGems/src/flag_gems")
    shutil.copytree(
        root / "supplement", out / "project_sources", ignore=shutil.ignore_patterns("__pycache__")
    )
    lock = json.loads((root / "platforms.lock.json").read_text("utf8"))
    receipt = {
        "bundle_version": verified["bundle_version"],
        "platform": a.platform,
        "base": str(out / "FlagGems/src/flag_gems"),
        "project_sources": str(out / "project_sources"),
        "platform_lock": lock["platforms"][a.platform],
        "scope": "Source export only; preserve qualified vendor Torch/Triton/SDK and run original FengWu acceptance before switching a site",
    }
    (out / "export_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
