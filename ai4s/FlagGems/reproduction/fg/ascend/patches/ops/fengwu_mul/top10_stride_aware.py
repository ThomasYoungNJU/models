"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP10_OUTPUT_STORAGE_OFFSET as TOP10_OUTPUT_STORAGE_OFFSET,
    TOP10_OUTPUT_STRIDE as TOP10_OUTPUT_STRIDE,
    TOP10_X_SHAPE as TOP10_X_SHAPE,
    TOP10_X_STORAGE_OFFSET as TOP10_X_STORAGE_OFFSET,
    TOP10_X_STRIDE as TOP10_X_STRIDE,
    TOP10_Y_SHAPE as TOP10_Y_SHAPE,
    TOP10_Y_STORAGE_OFFSET as TOP10_Y_STORAGE_OFFSET,
    TOP10_Y_STRIDE as TOP10_Y_STRIDE,
    _mul_top10_check_top10_dx_inputs as _check_top10_dx_inputs,
    _mul_top10_is_npu_tensor as _is_npu_tensor,
    can_use_top10 as can_use_top10,
)
from flag_gems.fengwu_operators import (
    _mul_top10_TOP10_BLOCK as _TOP10_BLOCK,
    _mul_top10_TOP10_NUMEL as _TOP10_NUMEL,
    _mul_top10_TOP10_TILES as _TOP10_TILES,
    _mul_top10_Top10Mul as _Top10Mul,
    _mul_top10_native_mul as _native_mul,
    top10_backward_dx as top10_backward_dx,
    top10_backward_dy as top10_backward_dy,
    top10_forward as top10_forward,
    top10_forward_kernel as top10_forward_kernel,
    top10_mul as top10_mul,
)
