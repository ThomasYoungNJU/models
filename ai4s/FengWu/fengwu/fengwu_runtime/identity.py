"""JSON identity for a bounded validation runner; never allocates device tensors."""

import json
import os
import sys
from pathlib import Path


def record(runtime):
    target = os.environ.get("FENGWU_IDENTITY_FILE")
    if not target:
        return

    prop = runtime.module.get_device_properties(0)
    identity = {
        "pid": os.getpid(),
        "pgid": os.getpgid(0),
        "argv": sys.argv,
        "birth": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
        "device_count": runtime.module.device_count(),
        "platform": runtime.platform,
        "device_name": runtime.module.get_device_name(0),
        "uuid": str(getattr(prop, "uuid", "unavailable")),
        "pci_bus_id": getattr(prop, "pci_bus_id", None),
        "visible": {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "MUSA_VISIBLE_DEVICES",
                "ASCEND_RT_VISIBLE_DEVICES",
            )
        },
    }
    path = Path(target)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(identity, indent=2), encoding="utf8")
    partial.replace(path)
