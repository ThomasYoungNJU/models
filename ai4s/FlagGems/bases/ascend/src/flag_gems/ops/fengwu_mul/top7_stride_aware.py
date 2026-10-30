"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP7_OUTPUT_STORAGE_OFFSET as TOP7_OUTPUT_STORAGE_OFFSET,
    TOP7_OUTPUT_STRIDE as TOP7_OUTPUT_STRIDE,
    TOP7_X_SHAPE as TOP7_X_SHAPE,
    TOP7_X_STORAGE_OFFSET as TOP7_X_STORAGE_OFFSET,
    TOP7_X_STRIDE as TOP7_X_STRIDE,
    TOP7_Y_SHAPE as TOP7_Y_SHAPE,
    TOP7_Y_STORAGE_OFFSET as TOP7_Y_STORAGE_OFFSET,
    TOP7_Y_STRIDE as TOP7_Y_STRIDE,
    _mul_top7_check_top7_dx_inputs as _check_top7_dx_inputs,
    _mul_top7_is_npu_tensor as _is_npu_tensor,
    can_use_top7 as can_use_top7,
)
from flag_gems.fengwu_operators import (
    _mul_top7_TOP7_BLOCK as _TOP7_BLOCK,
    _mul_top7_TOP7_NUMEL as _TOP7_NUMEL,
    _mul_top7_TOP7_TILES as _TOP7_TILES,
    _mul_top7_Top7Mul as _Top7Mul,
    _mul_top7_native_mul as _native_mul,
    top7_backward_dx as top7_backward_dx,
    top7_backward_dy as top7_backward_dy,
    top7_forward as top7_forward,
    top7_forward_kernel as top7_forward_kernel,
    top7_mul as top7_mul,
)
