"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_dispatch import (
    TOP1_X_LAYOUT_STRIDES as TOP1_X_LAYOUT_STRIDES,
    TOP1_X_SHAPE as TOP1_X_SHAPE,
    TOP1_Y_SHAPE as TOP1_Y_SHAPE,
    TOP1_Y_STRIDE as TOP1_Y_STRIDE,
    can_use_top1 as can_use_top1,
    is_top1_shape as is_top1_shape,
    top1_x_layout_name as top1_x_layout_name,
)
from flag_gems.fengwu_operators import (
    _mul_top1_BLOCK as _BLOCK,
    _mul_top1_STAGE2_CONTIG_ROWS as _STAGE2_CONTIG_ROWS,
    _mul_top1_STAGE2_PERMUTED_ROWS as _STAGE2_PERMUTED_ROWS,
    _mul_top1_TOP1_TOTAL_ELEMENTS as _TOP1_TOTAL_ELEMENTS,
    _mul_top1_Top1MulFunction as _Top1MulFunction,
    _mul_top1_top1_stride_aware_kernel as _top1_stride_aware_kernel,
    top1_forward as top1_forward,
    top1_mul as top1_mul,
)
