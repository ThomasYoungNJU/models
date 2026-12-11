"""All observed leaf activities; no name-based omission of unknown kernels."""

import collections
import json


def union_ns(rows):
    intervals = sorted((r["start_ns"], r["end_ns"]) for r in rows)
    total = 0
    start = end = None
    for a, b in intervals:
        if start is None:
            start, end = a, b
        elif a > end:
            total += end - start
            start, end = a, b
        else:
            end = max(end, b)
    return total + (0 if start is None else end - start)


def analyze(path):
    data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    summary = [r for r in data if r.get("summary")]
    assert len(summary) == 1, "Missing/duplicate completion summary"
    assert summary[0]["dropped"] == 0 and summary[0]["errors"] == 0, summary
    rows = [r for r in data if "kind" in r]
    assert len(rows) == summary[0]["records"] and rows, "Missing records"
    assert all(r["kind"] in (1, 2, 10, 22) and 0 < r["start_ns"] < r["end_ns"] for r in rows), (
        "Unknown activity type/invalid timestamp: preserve and reject MFU"
    )
    excluded = [r for r in rows if r["kind"] in (1, 22) and r["copy_kind"] in (1, 2, 3, 4)]
    compute = [r for r in rows if not (r["kind"] in (1, 22) and r["copy_kind"] in (1, 2, 3, 4))]
    # UNKNOWN memcpy remains in compute, explicitly labelled; H2H is not card activity.
    assert all(not (r["kind"] in (1, 22) and r["copy_kind"] == 9) for r in rows), (
        "Host-only copy record: inspect rather than silently count it"
    )
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["copy_kind"], r["name"])].append(r)
    total = sum(r["end_ns"] - r["start_ns"] for r in compute)
    return {
        "record_count": len(rows),
        "all_leaf_sum_s": sum(r["end_ns"] - r["start_ns"] for r in rows) / 1e9,
        "all_device_union_s": union_ns(rows) / 1e9,
        "device_union_excluding_H2D_D2H_s": union_ns(compute) / 1e9,
        "compute_leaf_sum_s": total / 1e9,
        "excluded_H2D_D2H_sum_s": sum(r["end_ns"] - r["start_ns"] for r in excluded) / 1e9,
        "devices": sorted({r["device"] for r in rows}),
        "summary": summary[0],
        "hotspots": sorted(
            [
                {
                    "kind": k[0],
                    "copy_kind": k[1],
                    "name": k[2],
                    "count": len(v),
                    "sum_s": sum(r["end_ns"] - r["start_ns"] for r in v) / 1e9,
                }
                for k, v in groups.items()
            ],
            key=lambda r: -r["sum_s"],
        ),
        "markers": [r for r in data if "marker" in r],
        "unmatched_retained": True,
    }
