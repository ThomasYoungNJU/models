"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP11_OUTPUT_STORAGE_OFFSET as TOP11_OUTPUT_STORAGE_OFFSET,
    TOP11_OUTPUT_STRIDE as TOP11_OUTPUT_STRIDE,
    TOP11_X_SHAPE as TOP11_X_SHAPE,
    TOP11_X_STORAGE_OFFSET as TOP11_X_STORAGE_OFFSET,
    TOP11_X_STRIDE as TOP11_X_STRIDE,
    TOP11_Y_SHAPE as TOP11_Y_SHAPE,
    TOP11_Y_STORAGE_OFFSET as TOP11_Y_STORAGE_OFFSET,
    TOP11_Y_STRIDE as TOP11_Y_STRIDE,
    _mul_top11_check_top11_dx_inputs as _check_top11_dx_inputs,
    _mul_top11_is_npu_tensor as _is_npu_tensor,
    can_use_top11 as can_use_top11,
)
from flag_gems.fengwu_operators import (
    _mul_top11_TOP11_BLOCK as _TOP11_BLOCK,
    _mul_top11_TOP11_NUMEL as _TOP11_NUMEL,
    _mul_top11_TOP11_TILES as _TOP11_TILES,
    _mul_top11_Top11Mul as _Top11Mul,
    _mul_top11_native_mul as _native_mul,
    top11_backward_dx as top11_backward_dx,
    top11_backward_dy as top11_backward_dy,
    top11_forward as top11_forward,
    top11_forward_kernel as top11_forward_kernel,
    top11_mul as top11_mul,
)
