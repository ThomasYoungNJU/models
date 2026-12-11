"""Shared ordinary timing API for the unified release and native H100."""

try:
    from fengwu_runtime.compute_time import ComputeTotals, ComputeWindow
except ModuleNotFoundError as error:
    if error.name != "fengwu_runtime":
        raise
    from fengwu_timing.compute_time import ComputeTotals, ComputeWindow

__all__ = ["ComputeWindow", "ComputeTotals"]
