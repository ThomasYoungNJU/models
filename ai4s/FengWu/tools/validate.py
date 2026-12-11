"""CPU-side checks for FengWu's single-card example. Run with --help."""

import argparse
import hashlib
import importlib.metadata
import json
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "fengwu"
DOCS = ROOT / "docs"
FIELDS = {"t2m", "u10m", "v10m", "msl"} | {
    f"{key}{level}" for key in "ztquv" for level in (100, 200, 500, 700, 850, 925)
}
INIT = "2023010200"


def read(path):
    return json.loads(path.read_bytes())


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_digest(path, expected):
    actual = digest(path)
    require(actual == expected, f"{path}: SHA256 {actual}, expected {expected}")


def environment(platform):
    import torch

    result = {"python": sys.executable, "torch": str(torch.__version__), "platform": platform}
    if platform == "nvidia":
        return {**result, "flag_gems": "off (native path)"}
    sys.path.insert(0, str(MODEL))
    from fengwu_gems.loader import activate

    sources = activate(platform)
    catalog = read(MODEL / "fengwu_gems/catalog.json")[platform]
    result.update(
        base=sources["base"],
        supplement=str(MODEL / "fengwu_gems/backends" / platform),
        verified_files=len(catalog["required_base_sources"]) + sources["source_files"],
        verified_catalog_sha256=digest(MODEL / "fengwu_gems/catalog.json"),
        flag_gems=importlib.metadata.version("flag_gems"),
    )
    if platform == "hcu":
        import triton

        result.update(hip=torch.version.hip, triton=str(triton.__version__))
        contract = read(MODEL / "FengWu_train/utils/hcu_train_opt/contract.json")["runtime"]
        actual = {**result, "torch": result["torch"].split("+")[0]}
        for key in ("torch", "hip", "triton", "flag_gems"):
            require(actual[key] == contract[key], f"{key}: {actual[key]}, expected {contract[key]}")
    return result


def inputs(args, baseline):
    manifest = read(DOCS / "inputs-1.0.10.json")
    require(len(manifest) == 556, "Incomplete input manifest")
    roots = {"model": args.model, "era5": args.era5}
    failures = []
    for name, spec in manifest.items():
        group, tail = name.split("/", 1)
        path = roots[group] / tail
        try:
            require(path.stat().st_size == spec["size"], f"{path}: incorrect size")
            check_digest(path, spec["sha256"])
        except (OSError, ValueError) as exc:
            failures.append(str(exc))
    if failures:
        raise ValueError("\n".join(failures))
    files = read(MODEL / "release.json")["files"]
    for filename in ("mean_std.json", "mean_std_single.json"):
        name = "FengWu_train/datasets/" + filename
        check_digest(MODEL / name, files[name])
    check_digest(
        args.nc, baseline["platforms"]["h100"]["inference"]["science_240h"]["reference_sha256"]
    )
    check_digest(args.loss, baseline["training_reference_sha256"])
    return {"inputs": len(manifest), "statistics": 2, "fixed_references": 2}


def performance(run, task, platform, baseline):
    clock = read(run / "timing.json")
    require(
        clock["completed"] is True and clock["timing_contract"] == "user_compute_v3",
        "Missing final user_compute_v3 timing",
    )
    gpu = clock["gpu_pure_compute"]
    if task == "inference":
        require(gpu["steps"] == 40, "Expected 40 timed steps")
    else:
        phases = gpu["phases"]
        require(
            phases["train"]["steps"] == 2400 and phases["validation"]["steps"] == 800,
            "Expected 2400 train and 800 validation batches",
        )
    key = "h100" if platform == "nvidia" else platform
    spec = baseline["platforms"][key][task]
    h100 = baseline["platforms"]["h100"][task]
    wall = clock["program_total_s"]
    require(math.isfinite(wall) and wall > 0, "Invalid program_total_s")
    result = {"program_total_s": wall, "peak_TFLOPS": spec["peak_TFLOPS"]}
    for label, seconds in (
        ("compute", gpu["gpu_pure_compute_s"]),
        ("end_to_end", clock["end_to_end_s"]),
    ):
        require(math.isfinite(seconds) and seconds > 0, f"Invalid {label} seconds")
        mfu = 100 * spec["effective_TFLOP"] / (spec["peak_TFLOPS"] * seconds)
        result[label + "_s"] = seconds
        result[label + "_MFU_percent"] = mfu
        result["relative_H100_" + label + "_MFU_percent"] = 100 * mfu / h100[label + "_MFU_percent"]
    return result


def array(var):
    import numpy as np

    value = var[:]
    require(
        not np.ma.is_masked(value) and np.isfinite(value).all(), f"Missing or nonfinite {var.name}"
    )
    return np.asarray(value)


def check_grid(ds, hour):
    import netCDF4 as nc
    import numpy as np

    coords = {"time", "lat", "lon"}
    require(
        {k: len(v) for k, v in ds.dimensions.items()} == {"time": 1, "lat": 721, "lon": 1440},
        "Incorrect dimensions",
    )
    require(set(ds.variables) == FIELDS | coords, "Unexpected forecast variable set")
    for key in coords:
        require(ds[key].dimensions == (key,), f"Incorrect {key} axis")
    require(
        np.array_equal(array(ds["lat"]), np.arange(90, -90.25, -0.25)), "Incorrect latitude grid"
    )
    require(np.array_equal(array(ds["lon"]), np.arange(0, 360, 0.25)), "Incorrect longitude grid")
    t = ds["time"]
    decoded = nc.num2date(array(t)[0], t.units, getattr(t, "calendar", "standard"))
    expected = datetime.strptime(INIT, "%Y%m%d%H") + timedelta(hours=hour)
    require(
        decoded.strftime("%Y%m%d%H%M%S.%f") == expected.strftime("%Y%m%d%H%M%S.%f"),
        f"Unexpected UTC time {decoded}",
    )
    for name in FIELDS:
        require(ds[name].dimensions == ("time", "lat", "lon"), f"Incorrect axes for {name}")


def forecast(run, reference, threshold):
    import netCDF4 as nc
    import numpy as np

    folder = run / INIT[:6] / INIT
    paths = {
        hour: folder / f"Fengwu_V1_GLB_0P25_HOUR_{INIT}_{hour:03d}.nc" for hour in range(6, 241, 6)
    }
    different = set(folder.glob("*.nc")) ^ set(paths.values())
    require(not different, f"Missing or extra forecasts: {sorted(map(str, different))}")
    errors = {}
    with nc.Dataset(reference) as ref:
        check_grid(ref, 240)
        for hour, path in paths.items():
            with nc.Dataset(path) as ds:
                try:
                    check_grid(ds, hour)
                    for name in sorted(FIELDS):
                        value = array(ds[name])
                        require(
                            getattr(ds[name], "units", None) == getattr(ref[name], "units", None),
                            f"Units differ for {name}",
                        )
                        if hour == 240:
                            target = array(ref[name]).astype(np.float64)
                            denom = np.abs(target).sum()
                            require(denom > 0, f"Zero reference norm for {name}")
                            errors[name] = float(100 * np.abs(value - target).sum() / denom)
                except ValueError as exc:
                    raise ValueError(f"{path}: {exc}") from exc
    worst = max(errors, key=errors.get)
    require(
        all(x < threshold for x in errors.values()),
        f"{worst}: {errors[worst]}%, expected < {threshold}%",
    )
    return {
        "files": len(paths),
        "field_error_percent": errors,
        "worst_field": worst,
        "max_percent": errors[worst],
        "mean_percent": math.fsum(errors.values()) / len(errors),
    }


def losses(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    require([row["step"] for row in rows] == list(range(1, 401)), f"{path}: expected steps 1..400")
    for row in rows:
        for key in ("train_loss", "val_loss"):
            require(math.isfinite(row[key]), f"{path}: nonfinite {key} at step {row['step']}")
    return rows


def compare_losses(run, reference, threshold):
    rows = losses(run / "training_loss.jsonl")
    targets = losses(reference)
    result = {"last": rows[-1]}
    for key in ("train_loss", "val_loss"):
        delta = [abs(a[key] - b[key]) for a, b in zip(rows, targets, strict=True)]
        norms = [abs(b[key]) for b in targets]
        total = math.fsum(norms)
        require(total > 0, f"Zero reference norm for {key}")
        error = 100 * math.fsum(delta) / total
        require(error <= threshold, f"{key}: {error}%, expected <= {threshold}%")
        result[key] = {
            "error_percent": error,
            "rounds_above_threshold": sum(
                100 * diff > threshold * norm for diff, norm in zip(delta, norms, strict=True)
            ),
        }
    events = read(run / "resident_data.json")["refresh_events"]
    result["refresh_epochs"] = [event["epoch"] for event in events]
    require(result["refresh_epochs"] == [1, 201], "Expected refresh at epochs 1 and 201")
    result["written_epochs"] = read(run / "checkpoint_output_policy.json")["written_epochs"]
    require(result["written_epochs"] == [400], "Expected only the epoch 400 checkpoint")
    return result


def checkpoint(path):
    import torch

    def inspect_state(value):
        if isinstance(value, dict):
            return sum(inspect_state(x) for x in value.values())
        if isinstance(value, tuple | list):
            return sum(inspect_state(x) for x in value)
        if isinstance(value, torch.Tensor) and (value.is_floating_point() or value.is_complex()):
            require(torch.isfinite(value).all().item(), "Nonfinite checkpoint tensor")
            return 1
        if isinstance(value, float):
            require(math.isfinite(value), "Nonfinite checkpoint scalar")
        return 0

    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["epoch"] == 400, "Unexpected checkpoint epoch")
    counts = {}
    for key in ("model", "optimizer", "lr_scheduler"):
        require(isinstance(state[key], dict) and state[key], f"Empty {key} state")
        counts[key] = inspect_state(state[key])
    require(counts["model"] and counts["optimizer"], "Missing model or optimizer tensors")
    return counts


def validate(args, baseline):
    if args.command == "inputs":
        return inputs(args, baseline)
    if args.command == "env":
        return environment(args.platform)
    h100 = baseline["platforms"]["h100"]
    if args.command == "infer":
        spec = h100["inference"]["science_240h"]
        check_digest(args.nc, spec["reference_sha256"])
        result = forecast(args.run, args.nc, spec["threshold_percent"])
        task = "inference"
    else:
        check_digest(args.loss, baseline["training_reference_sha256"])
        result = compare_losses(args.run, args.loss, baseline["training_threshold_percent"])
        result["checkpoint_float_tensors"] = checkpoint(args.run / "checkpoint_latest.pth")
        task = "training"
    result["timing"] = performance(args.run, task, args.platform, baseline)
    return result


def main():
    baseline = read(DOCS / "fengwu-ai4s-completed-results-20261028.json")
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("env", "inputs", "infer", "train"):
        sub = commands.add_parser(action)
        if action != "inputs":
            sub.add_argument(
                "--platform",
                required=True,
                choices=["nvidia", *(k for k in baseline["platforms"] if k != "h100")],
            )
        if action in ("train", "infer"):
            sub.add_argument(
                "--run", required=True, type=Path, help="Directory containing final timing.json"
            )
        if action in ("inputs", "train"):
            sub.add_argument(
                "--loss", required=True, type=Path, help="Fixed 400-epoch H100 reference JSONL"
            )
        if action in ("inputs", "infer"):
            sub.add_argument(
                "--nc", required=True, type=Path, help="Fixed +240 h H100 reference NetCDF"
            )
        if action == "inputs":
            sub.add_argument("--model", required=True, type=Path)
            sub.add_argument("--era5", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = validate(args, baseline)
        print(
            json.dumps({"check": args.command, "passed": True, **report}, allow_nan=False, indent=2)
        )
    except Exception as exc:
        print(
            json.dumps(
                {"check": args.command, "passed": False, "error": str(exc)}, ensure_ascii=False
            )
        )
        print(f"FAIL {args.command}: {exc}", file=sys.stderr)
        return 1
    print(f"PASS {args.command}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
