"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP6_OUTPUT_STORAGE_OFFSET as TOP6_OUTPUT_STORAGE_OFFSET,
    TOP6_OUTPUT_STRIDE as TOP6_OUTPUT_STRIDE,
    TOP6_X_SHAPE as TOP6_X_SHAPE,
    TOP6_X_STORAGE_OFFSET as TOP6_X_STORAGE_OFFSET,
    TOP6_X_STRIDE as TOP6_X_STRIDE,
    TOP6_Y_SHAPE as TOP6_Y_SHAPE,
    TOP6_Y_STORAGE_OFFSET as TOP6_Y_STORAGE_OFFSET,
    TOP6_Y_STRIDE as TOP6_Y_STRIDE,
    _mul_top6_check_top6_dx_inputs as _check_top6_dx_inputs,
    _mul_top6_is_npu_tensor as _is_npu_tensor,
    can_use_top6 as can_use_top6,
)
from flag_gems.fengwu_operators import (
    _mul_top6_TOP6_BLOCK as _TOP6_BLOCK,
    _mul_top6_TOP6_NUMEL as _TOP6_NUMEL,
    _mul_top6_TOP6_TILES as _TOP6_TILES,
    _mul_top6_Top6Mul as _Top6Mul,
    _mul_top6_native_mul as _native_mul,
    top6_backward_dx as top6_backward_dx,
    top6_backward_dy as top6_backward_dy,
    top6_forward as top6_forward,
    top6_forward_kernel as top6_forward_kernel,
    top6_mul as top6_mul,
)
