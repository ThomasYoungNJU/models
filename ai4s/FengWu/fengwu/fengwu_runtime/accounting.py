"""Fixed comparison work and explicitly selected platform peak denominators.

These are project comparison conventions, not a hardware autodetection table.
The new Hygon denominator is the user's latest170T comparison convention;
it is neither a detected hardware peak nor inherited from old BW1000 records.
"""

from __future__ import annotations

import math
import os

PROJECT_PEAK_TFLOPS = {
    "h100": 494.5,
    "nvidia": 494.5,
    "ascend": 188.0,
    "metax": 160.0,
    "mthreads": 215.0,
    "thead": 65.0,
    "hcu": 170.0,
}


def mfu_record(compute, platform=None):
    platform = platform or os.environ.get("FENGWU_PLATFORM", "unknown")
    override = os.environ.get("FENGWU_PEAK_TFLOPS")
    peak = float(override) if override is not None else PROJECT_PEAK_TFLOPS.get(platform)
    if peak is not None and (not math.isfinite(peak) or peak <= 0):
        raise ValueError("Peak denominator must be finite and positive")
    seconds, work = compute.get("gpu_pure_compute_s"), compute.get("effective_TFLOP")
    ready = (
        compute.get("state") == "segmented_complete"
        and seconds is not None
        and seconds > 0
        and work is not None
    )
    return {
        "platform": platform,
        "effective_TFLOP": work,
        "peak_TFLOPS": peak,
        "peak_source": "explicit_FENGWU_PEAK_TFLOPS"
        if override is not None
        else "user_project_comparison_convention"
        if peak is not None
        else "not_established",
        "MFU_percent": work / seconds / peak * 100 if ready and peak is not None else None,
        "scope": "same selected compute window and fixed H100 comparison work; not a wall-clock speed ratio",
    }
