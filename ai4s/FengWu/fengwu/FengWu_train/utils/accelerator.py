"""Compatibility import; implementation is shared by train and forecast."""

from fengwu_runtime.accelerator import *  # noqa: F403 - legacy module re-exports the shared API
from fengwu_runtime.accelerator import _cuda_platform_hint as _cuda_platform_hint
from fengwu_runtime.accelerator import _detect_runtime as _detect_runtime
from fengwu_runtime.accelerator import _normalize_platform as _normalize_platform
