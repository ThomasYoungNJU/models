"""Workload-specific admission and registration, shared by train and inference."""

from __future__ import annotations

import importlib
import json
import os

from .runtime_guard import (
    checked_enable,
    configure_training_launch,
    prepare_vendor,
    validate_vendor,
)

TRAIN_EXCLUSIONS = {
    "ascend": ["conv2d", "layer_norm_backward", "slice_backward", "mm", "add", "neg"],
    "metax": [
        "conv2d",
        "layer_norm_backward",
        "slice_backward",
        "convolution_backward",
        "cat",
        "copy_",
        "bmm",
    ],
    "mthreads": [
        "conv2d",
        "layer_norm_backward",
        "slice_backward",
        "mm",
        "addmm",
        "bmm",
        "convolution_backward",
        "mul",
    ],
    "thead": [
        "conv2d",
        "layer_norm_backward",
        "slice_backward",
        "mm",
        "convolution_backward",
        "addmm",
        "bmm",
        "copy_",
    ],
    "hcu": [
        "conv2d",
        "layer_norm_backward",
        "slice_backward",
        "cat",
        "stack",
        "convolution_backward",
        "mm",
        "copy_",
    ],
}
INFER_EXCLUSIONS = {
    "ascend": ["conv2d", "add"],
    "metax": ["cat", "addmm"],
    "mthreads": ["addmm", "mm", "bmm", "mul"],
    "thead": ["addmm", "bmm", "copy_"],
    "hcu": ["cat", "add", "copy_"],
}
_STATUS = {"state": "not_configured"}
_ENABLED = False


def _mode():
    value = os.environ.get("FENGWU_FLAGGEMS", "auto").strip().lower()
    if value in {"0", "false", "off", "no", "disabled"}:
        return "off"
    if value in {"1", "true", "on", "yes", "required"}:
        return "on"
    if value == "auto":
        return value
    raise ValueError("FENGWU_FLAGGEMS must be auto/on/off")


def configure_flag_gems(runtime, stage="early"):
    global _ENABLED, _STATUS
    mode = _mode()
    workload = os.environ["FENGWU_WORKLOAD"]
    if workload not in ("train", "infer"):
        raise ValueError("Unknown workload: " + workload)
    if _ENABLED:
        if (mode, runtime.platform, workload) != (
            _STATUS["mode"],
            _STATUS["platform"],
            _STATUS["workload"],
        ):
            raise RuntimeError("FlagGems mode/platform/workload changed after registration")
        if stage == "training":
            _STATUS["launch_tuning"] = configure_training_launch(
                runtime, importlib.import_module("flag_gems")
            )
        return dict(_STATUS)
    if mode == "off" or (mode == "auto" and runtime.platform in ("nvidia", "cpu")):
        _STATUS = {
            "state": "disabled",
            "mode": mode,
            "platform": runtime.platform,
            "workload": workload,
            "vendor": None,
            "unused": [],
        }
        return dict(_STATUS)
    prepare_vendor(runtime)
    if runtime.platform in ("ascend", "metax", "mthreads", "thead", "hcu"):
        from fengwu_gems import activate

        print("[ProjectFlagGems] " + json.dumps(activate(runtime.platform)), flush=True)
    flag_gems = importlib.import_module("flag_gems")
    validate_vendor(flag_gems, runtime)
    if runtime.platform == "metax" and stage == "early":
        return {
            "state": "pending_late_enable",
            "mode": mode,
            "platform": runtime.platform,
            "workload": workload,
            "vendor": flag_gems.vendor_name,
            "unused": [],
        }
    launch = configure_training_launch(runtime, flag_gems) if stage == "training" else None
    policy = TRAIN_EXCLUSIONS if workload == "train" else INFER_EXCLUSIONS
    extra = [
        v.strip() for v in os.environ.get("FENGWU_FLAGGEMS_UNUSED", "").split(",") if v.strip()
    ]
    unused = list(dict.fromkeys(policy.get(runtime.platform, []) + extra))
    evidence = checked_enable(flag_gems, runtime, unused)
    _STATUS = dict(
        state="enabled",
        mode=mode,
        platform=runtime.platform,
        workload=workload,
        vendor=flag_gems.vendor_name,
        unused=unused,
        launch_tuning=launch,
        **evidence,
    )
    _ENABLED = True
    return dict(_STATUS)


def format_flag_gems_status(status):
    return json.dumps(status, ensure_ascii=False, sort_keys=True)
