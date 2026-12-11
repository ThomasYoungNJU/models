"""Merged vendor/project API-kind coverage with a fixed baseline denominator."""

import hashlib
import json


def calculate(baseline_kinds, execution_evidence):
    """Do not turn registration/import events into successful hardware execution.

    Each evidence row needs origin, a source SHA, successful launch and hardware
    linkage. Caller retains detailed traces separately; no FLOPs/time claim here.
    """
    denominator = set(baseline_kinds)
    if not denominator or any(not isinstance(k, str) or not k for k in denominator):
        raise ValueError("A nonempty frozen native kernel-producing API universe is required")
    accepted = []
    for row in execution_evidence:
        if row.get("origin") not in ("vendor_flaggems", "project_flaggems"):
            continue
        if not all(
            row.get(k)
            for k in ("source_sha256", "successful_launch", "hardware_link", "semantic_kinds")
        ):
            continue
        accepted.append(row)
    covered = denominator.intersection(k for row in accepted for k in row["semantic_kinds"])
    digest = hashlib.sha256(
        json.dumps(sorted(denominator), ensure_ascii=False).encode()
    ).hexdigest()
    return {
        "denominator": len(denominator),
        "numerator": len(covered),
        "kind_percent": 100 * len(covered) / len(denominator),
        "frozen_denominator_sha256": digest,
        "covered": sorted(covered),
        "missing": sorted(denominator - covered),
        "project_included": True,
        "note": "API-kind union; not all-call/time/FLOPs coverage; fusion does not shrink D",
    }
