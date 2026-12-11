"""Prepared pinned host destinations; actual D2H and its wait stay in the loop."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path


class PreparedD2H:
    def __init__(self, runtime, steps, *, host_denormalization=False):
        mode = os.environ.get(
            "FENGWU_PINNED_D2H",
            "on" if runtime.platform in ("ascend", "metax", "mthreads", "thead", "hcu") else "off",
        ).lower()
        if mode not in ("on", "off"):
            raise ValueError("FENGWU_PINNED_D2H must be on/off")
        if steps < 1:
            raise ValueError("A positive forecast length is required")
        self.runtime, self.steps = runtime, steps
        self.enabled = mode == "on"
        # Huawei's original FP64 host denormalizer returns independent storage.
        self.reusable = host_denormalization
        self.buffers, self.views = [], []
        self.shape = self.dtype = None
        self.formal_copies = 0
        self.preparation_s = 0.0
        self.warmup_bitwise_equal = None

    def prepare(self, prediction):
        if not self.enabled:
            return
        if self.buffers:
            self._check(prediction)
            return
        import numpy as np
        import torch

        started = time.perf_counter()
        self.shape, self.dtype = tuple(prediction.shape), prediction.dtype
        slots = 1 if self.reusable else self.steps
        self.bytes_per_step = prediction.numel() * prediction.element_size()
        # Account for retained FP64 fields and the unchanged concatenate after
        # the loop; do not allocate pinned output on an undersized host/cgroup.
        output_bytes = math.prod(self.shape) * max(prediction.element_size(), 8) * self.steps
        required = 2 * output_bytes + 8 * 1024**3
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            available = (
                int(
                    next(
                        line.split()[1]
                        for line in meminfo.read_text().splitlines()
                        if line.startswith("MemAvailable:")
                    )
                )
                * 1024
            )
            maximum, current = (
                Path("/sys/fs/cgroup/memory.max"),
                Path("/sys/fs/cgroup/memory.current"),
            )
            if maximum.is_file() and current.is_file() and maximum.read_text().strip().isdigit():
                available = min(available, int(maximum.read_text()) - int(current.read_text()))
            if available < required:
                raise RuntimeError(
                    f"Insufficient host memory for retained forecast: {available} < {required}"
                )
        for _ in range(slots):
            # Explicit backend is needed by the private-use MUSA/NPU builds.
            buffer = torch.empty(self.shape, dtype=self.dtype, device="cpu").pin_memory(
                device=self.runtime.device_type
            )
            if not buffer.is_pinned(device=self.runtime.device_type):
                raise RuntimeError("Backend did not provide pinned host memory")
            self.buffers.append(buffer)
            self.views.append(buffer.numpy())
        self.buffers[0].copy_(prediction, non_blocking=True)
        self.runtime.synchronize()
        reference = prediction.cpu().numpy()
        self.warmup_bitwise_equal = bool(np.array_equal(self.views[0], reference))
        if not self.warmup_bitwise_equal:
            raise RuntimeError("Pinned D2H differs from the original full-tensor CPU copy")
        self.preparation_s = time.perf_counter() - started

    def _check(self, prediction):
        if tuple(prediction.shape) != self.shape or prediction.dtype != self.dtype:
            raise RuntimeError("Prediction shape/dtype changed after output preparation")

    def copy(self, prediction, step):
        if not self.enabled:
            return prediction.cpu().numpy()
        if not self.buffers:
            raise RuntimeError("Pinned destinations must be allocated during untimed preparation")
        self._check(prediction)
        if step != self.formal_copies or not 0 <= step < self.steps:
            raise RuntimeError("Each formal output must have a unique ordered destination")
        slot = 0 if self.reusable else step
        self.buffers[slot].copy_(prediction, non_blocking=True)
        # No deferred copy is hidden beyond the measured loop or CPU reader.
        self.runtime.synchronize()
        self.formal_copies += 1
        return self.views[slot]

    def metadata(self):
        return {
            "state": "enabled" if self.enabled else "disabled",
            "mode": "preallocated_pinned_host_output",
            "pinned_slots": len(self.buffers),
            "pinned_bytes": len(self.buffers) * getattr(self, "bytes_per_step", 0),
            "preparation_s": self.preparation_s,
            "allocation_scope": "untimed warmup before formal inference loop",
            "formal_copies": self.formal_copies,
            "full_tensor_warmup_bitwise_equal": self.warmup_bitwise_equal,
            "actual_copy_and_completion_inside_loop": True,
            "reuse_only_before_original_independent_host_denormalization": self.reusable,
        }
