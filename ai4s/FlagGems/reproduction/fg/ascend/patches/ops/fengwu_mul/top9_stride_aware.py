"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP9_OUTPUT_STORAGE_OFFSET as TOP9_OUTPUT_STORAGE_OFFSET,
    TOP9_OUTPUT_STRIDE as TOP9_OUTPUT_STRIDE,
    TOP9_X_SHAPE as TOP9_X_SHAPE,
    TOP9_X_STORAGE_OFFSET as TOP9_X_STORAGE_OFFSET,
    TOP9_X_STRIDE as TOP9_X_STRIDE,
    TOP9_Y_SHAPE as TOP9_Y_SHAPE,
    TOP9_Y_STORAGE_OFFSET as TOP9_Y_STORAGE_OFFSET,
    TOP9_Y_STRIDE as TOP9_Y_STRIDE,
    _mul_top9_check_top9_dx_inputs as _check_top9_dx_inputs,
    _mul_top9_is_npu_tensor as _is_npu_tensor,
    can_use_top9 as can_use_top9,
)
from flag_gems.fengwu_operators import (
    _mul_top9_TOP9_BLOCK as _TOP9_BLOCK,
    _mul_top9_TOP9_NUMEL as _TOP9_NUMEL,
    _mul_top9_TOP9_TILES as _TOP9_TILES,
    _mul_top9_Top9Mul as _Top9Mul,
    _mul_top9_native_mul as _native_mul,
    top9_backward_dx as top9_backward_dx,
    top9_backward_dy as top9_backward_dy,
    top9_forward as top9_forward,
    top9_forward_kernel as top9_forward_kernel,
    top9_mul as top9_mul,
)
