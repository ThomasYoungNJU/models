"""Strict sampled-device activity accounting. No Torch or vendor imports.

Union intervals, not sums of nested ATen durations, Events or host wall spans.
Unknown transfer directions and unattributed hardware remain in the denominator.
"""

from __future__ import annotations

import math
from decimal import Decimal


def union_ns(intervals):
    total, previous = 0, None
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("Negative device duration")
        total += (
            end - max(start, previous)
            if previous is not None and end > previous
            else (end - start if previous is None else 0)
        )
        previous = end if previous is None else max(previous, end)
    return total


def _ns(microseconds):
    value = Decimal(str(microseconds)) * 1000
    if not value.is_finite():
        raise ValueError("Non-finite device timestamp")
    return int(value.to_integral_value())


def direction(name):
    text = name.lower().replace(" ", "").replace("_", "").replace("-", "")
    if any(v in text for v in ("htod", "h2d", "hosttodevice")):
        return "H2D"
    if any(v in text for v in ("dtoh", "d2h", "devicetohost")):
        return "D2H"
    if any(v in text for v in ("dtod", "d2d", "devicetodevice")):
        return "D2D"
    return "UNKNOWN_RETAINED"


def trace_activities(payload, platform):
    events = payload if isinstance(payload, list) else payload["traceEvents"]
    hardware = {
        e["pid"]
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and "ascend hardware" in str(e.get("args", {}).get("name", "")).lower()
    }
    if platform == "ascend" and not hardware:
        raise ValueError("No Ascend hardware process metadata; refusing CPU/ATen timing")
    rows = []
    # Ascend MIX containers are not additional work intervals. Remove only a
    # demonstrable same-task container with concrete KERNEL child activities.
    mixed_parents = set()
    if platform == "ascend":
        groups = {}
        for index, e in enumerate(events):
            if e.get("ph") != "X" or e.get("pid") not in hardware:
                continue
            args = e.get("args", {})
            key = (
                e["pid"],
                args.get("Physic Stream Id", e.get("tid")),
                args.get("Model Id"),
                args.get("Task Id"),
                args.get("Batch Id"),
            )
            groups.setdefault(key, []).append((index, e))
        for group in groups.values():
            for index, parent in group:
                if not str(parent.get("args", {}).get("Task Type", "")).startswith("MIX_"):
                    continue
                a, b = _ns(parent["ts"]), _ns(parent["ts"]) + _ns(parent["dur"])
                if any(
                    str(child.get("args", {}).get("Task Type", "")).startswith("KERNEL_")
                    and a <= _ns(child["ts"]) < _ns(child["ts"]) + _ns(child["dur"]) <= b
                    and (a, b) != (_ns(child["ts"]), _ns(child["ts"]) + _ns(child["dur"]))
                    for _, child in group
                ):
                    mixed_parents.add(index)
    for index, e in enumerate(events):
        if index in mixed_parents:
            continue
        if e.get("ph") != "X":
            continue
        category = str(e.get("cat", "")).lower()
        args = e.get("args", {})
        task = str(args.get("Task Type", "")).upper()
        if platform == "ascend":
            if e.get("pid") not in hardware:
                continue
            # Keep actual hardware control activities too: the user excludes
            # ONLY H2D/D2H, not tiny on-card record/wait tasks.
            kind = (
                "control"
                if task
                in {"EVENT_RECORD", "EVENT_WAIT", "EVENT_RESET", "NOTIFY_RECORD", "NOTIFY_WAIT"}
                else "hardware"
            )
        elif category == "kernel" or "gpu_memcpy" in category or "gpu_memset" in category:
            kind = (
                "memcpy"
                if "memcpy" in category
                else ("memset" if "memset" in category else "kernel")
            )
        else:
            continue
        start, duration = _ns(e["ts"]), _ns(e["dur"])
        transfer = (
            "MEMCPY" in task or "memcpy" in category or "memcpy" in str(e.get("name", "")).lower()
        )
        copy_direction = (
            direction(str(e.get("name", "")) + " " + str(args.get("Memcpy Direction", "")))
            if transfer
            else None
        )
        rows.append(
            {
                "start_ns": start,
                "end_ns": start + duration,
                "name": e.get("name", "UNMATCHED"),
                "kind": kind,
                "copy_direction": copy_direction,
                "device": args.get("device"),
                "attribution": "UNMATCHED" if not args.get("External id") else "not_resolved_here",
            }
        )
    if not rows:
        raise ValueError("No actual leaf device activities; cannot report pure GPU compute")
    return rows


def summarize(rows, effective_tflop=None, theoretical_peak_tflops=None):
    kept = [r for r in rows if r["copy_direction"] not in ("H2D", "D2H")]
    seconds = union_ns([(r["start_ns"], r["end_ns"]) for r in kept]) / 1e9
    if seconds <= 0 or not math.isfinite(seconds):
        raise ValueError("No positive device work interval")
    result = {
        "state": "captured_sample",
        "gpu_pure_compute_s": seconds,
        "activity_sum_s": sum(r["end_ns"] - r["start_ns"] for r in kept) / 1e9,
        "leaf_count": len(rows),
        "retained_count": len(kept),
        "removed_host_transfer_count": sum(r["copy_direction"] in ("H2D", "D2H") for r in rows),
        "control_count": sum(r["kind"] == "control" for r in rows),
        "unknown_direction_retained": sum(r["copy_direction"] == "UNKNOWN_RETAINED" for r in kept),
        "definition": "union of all actual on-card leaf intervals except H2D/D2H; includes D2D/memset/unattributed/checkpoint recompute/optimizer and captured hardware controls",
        "scope": "captured step only; never extrapolated to the complete run",
        "effective_tflop": effective_tflop,
        "theoretical_mfu_percent": None,
    }
    if theoretical_peak_tflops is not None:
        if effective_tflop is None or theoretical_peak_tflops <= 0:
            raise ValueError(
                "MFU needs fixed effective FLOPs and a positive verified theoretical peak"
            )
        result["theoretical_mfu_percent"] = (
            100 * effective_tflop / (theoretical_peak_tflops * seconds)
        )
    return result
