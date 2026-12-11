"""Ordinary segmented compute accounting; no profiler or Torch dependency.

Training brackets useful GPU work after preprocessing/uploads and before the
existing scalar download. Stream Events exclude separately timed CPU/IO phases;
they intentionally retain launch/stream gaps (this is not kernel-busy union).
Inference reuses its existing synchronized wall segments, unchanged.
"""

from __future__ import annotations

import math
import os
import time

_TRAINING_SCOPE = {
    "run_kind": "long",
    "executed_epochs": None,
    "cold_start_policy": "include_first_effective_batches",
}


def configure_training_accounting(config, begin_epoch=0):
    """Classify the actual invocation, without changing its updates or RNG.

    Short validation runs omit the first effective batch of each phase from
    both compute seconds and the corresponding fixed-FLOP numerator. The
    original counters remain available separately. A full 400-epoch run keeps
    all batches, including its first cold batch.
    """
    global _TRAINING_SCOPE
    maximum = int(config["trainer"]["max_epoch"])
    epochs = maximum - int(begin_epoch)
    if epochs <= 0:
        raise ValueError("Training invocation must contain effective epochs")
    mode = os.environ.get("FENGWU_TRAIN_RUN_KIND", "auto").lower()
    if mode not in ("auto", "short", "long"):
        raise ValueError("FENGWU_TRAIN_RUN_KIND must be auto, short or long")
    kind = ("long" if epochs >= 400 else "short") if mode == "auto" else mode
    _TRAINING_SCOPE = {
        "run_kind": kind,
        "executed_epochs": epochs,
        "cold_start_policy": (
            "exclude_first_effective_batch_per_phase"
            if kind == "short"
            else "include_first_effective_batches"
        ),
    }
    return dict(_TRAINING_SCOPE)


def _seconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid compute duration: " + str(value))
    return value


class ComputeWindow:
    """One train/validation compute window, excluding H2D and loss.item D2H.

    The fallback has explicit synchronization boundaries, never async enqueue
    time. Only the endpoint is waited for, not each operator. No device math,
    RNG changes, Tensor references or profiler buffers are introduced.
    """

    def __init__(self, runtime):
        self.runtime = runtime
        runtime.synchronize()  # exclude uploads, including non-default copy streams
        self.start_event = runtime.record_event()
        self.start_wall = time.perf_counter()

    def finish(self):
        end = self.runtime.record_event() if self.start_event is not None else None
        if end is not None and not self.runtime.event_ready(end):
            if hasattr(end, "synchronize"):
                end.synchronize()
            else:
                self.runtime.synchronize()
        elapsed = (
            self.runtime.event_elapsed_seconds(self.start_event, end) if end is not None else None
        )
        if elapsed is None:
            self.runtime.synchronize()
            elapsed = time.perf_counter() - self.start_wall
            method = "synchronized_compute_wall_fallback"
        else:
            method = "device_stream_event_segment"
        return {
            "seconds": _seconds(elapsed),
            "method": method,
            "host_segment_s": _seconds(time.perf_counter() - self.start_wall),
        }


class ComputeTotals:
    """Cumulative useful train+validation work, not first-N sampling."""

    def __init__(self, scope=None):
        self.phases = {}
        self.missing = {}
        self.scope = dict(_TRAINING_SCOPE if scope is None else scope)

    def add(self, record, phase):
        if record is None:
            self.missing[phase] = self.missing.get(phase, 0) + 1
            return
        seconds = _seconds(record["seconds"])
        value = self.phases.setdefault(
            phase, {"seconds": 0.0, "steps": 0, "first_step_s": seconds, "methods": {}}
        )
        value["seconds"] += seconds
        value["steps"] += 1
        method = record["method"]
        value["methods"][method] = value["methods"].get(method, 0) + 1

    def result(self):
        import copy

        raw_phases = copy.deepcopy(self.phases)
        phases = copy.deepcopy(raw_phases)
        exclusions = {}
        if self.scope["run_kind"] == "short":
            for phase, value in phases.items():
                exclusions[phase] = {"seconds": value["first_step_s"], "steps": 1}
                value["seconds"] = max(0.0, value["seconds"] - value["first_step_s"])
                value["steps"] -= 1
                value["first_step_included"] = False
        else:
            for value in phases.values():
                value["first_step_included"] = True
        total = sum(x["seconds"] for x in phases.values())
        steps = sum(x["steps"] for x in phases.values())
        complete = bool(phases) and steps > 0 and not self.missing
        return {
            "state": "segmented_complete"
            if complete
            else (
                "incomplete_segments"
                if self.missing
                else "no_steady_steps"
                if phases
                else "no_useful_steps"
            ),
            "gpu_pure_compute_s": total if complete else None,
            "pure_compute_total_s": total if complete else None,
            "CPU_math_s": 0.0,
            "phases": phases,
            "missing_segments": dict(self.missing),
            "raw_phases": raw_phases,
            "cold_excluded": exclusions,
            "raw_compute_s": sum(x["seconds"] for x in raw_phases.values()),
            "training_scope": dict(self.scope),
            "effective_TFLOP": (
                phases.get("train", {}).get("steps", 0) * 65.16
                + phases.get("validation", {}).get("steps", 0) * 16.29
            ),
            "scope": "all useful training AND validation batches in this invocation; model/loss/backward/checkpoint recomputation/optimizer; excludes loader, preprocessing, H2D, scalar D2H, logging and disk checkpoint",
            "timing_contract": "user_compute_v3",
            "note": "Short runs exclude the first effective batch of each phase from BOTH compute seconds and fixed FLOPs; full long runs retain it. Raw counters are preserved.",
        }


def inference_compute(gpu_seconds, cpu_math_seconds, steps, *, include_cpu_math=False):
    gpu, cpu = _seconds(gpu_seconds), _seconds(cpu_math_seconds)
    if steps < 1:
        raise ValueError("No useful inference steps")
    cpu = cpu if include_cpu_math else 0.0
    return {
        "state": "segmented_complete",
        "gpu_pure_compute_s": gpu + cpu,
        "accelerator_compute_s": gpu,
        "pure_compute_total_s": gpu + cpu,
        "CPU_math_s": cpu,
        "CPU_math_in_primary": include_cpu_math,
        "steps": steps,
        "method": "existing_synchronized_compute_wall_segments",
        "effective_TFLOP": steps * 16.29,
        "scope": "all autoregressive steps; model+cat+device denormalization; excludes D2H/output, initialization, concatenate and NC writing",
        "timing_contract": "user_compute_v3",
        "note": "Original accelerator compute accumulator, after mandatory untimed warmup; Ascend adds CPU mathematical denormalization to the primary value.",
    }
