"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP8_OUTPUT_STORAGE_OFFSET as TOP8_OUTPUT_STORAGE_OFFSET,
    TOP8_OUTPUT_STRIDE as TOP8_OUTPUT_STRIDE,
    TOP8_X_SHAPE as TOP8_X_SHAPE,
    TOP8_X_STORAGE_OFFSET as TOP8_X_STORAGE_OFFSET,
    TOP8_X_STRIDE as TOP8_X_STRIDE,
    TOP8_Y_SHAPE as TOP8_Y_SHAPE,
    TOP8_Y_STORAGE_OFFSET as TOP8_Y_STORAGE_OFFSET,
    TOP8_Y_STRIDE as TOP8_Y_STRIDE,
    _mul_top8_check_top8_backward_inputs as _check_top8_backward_inputs,
    _mul_top8_is_npu_tensor as _is_npu_tensor,
    can_use_top8 as can_use_top8,
)
from flag_gems.fengwu_operators import (
    _mul_top8_TOP8_BLOCK as _TOP8_BLOCK,
    _mul_top8_TOP8_NUMEL as _TOP8_NUMEL,
    _mul_top8_TOP8_TILES as _TOP8_TILES,
    _mul_top8_Top8Mul as _Top8Mul,
    _mul_top8_native_mul as _native_mul,
    top8_backward_dx as top8_backward_dx,
    top8_backward_dy as top8_backward_dy,
    top8_forward as top8_forward,
    top8_forward_kernel as top8_forward_kernel,
    top8_mul as top8_mul,
)
