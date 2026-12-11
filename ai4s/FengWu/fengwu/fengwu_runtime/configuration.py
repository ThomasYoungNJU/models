"""Keep qualified data-loader differences explicit; share the science settings."""

from pathlib import Path


def training_reference(platform):
    root = Path(__file__).resolve().parent.parent / "FengWu_train/config"
    qualified = root / "platforms" / f"{platform}.yaml"
    return qualified if qualified.is_file() else root / "fengwu_single_sample.yaml"
