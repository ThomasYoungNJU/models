"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_operators import (
    _mul_stage2_vector_variants_ROWS_PER_PROGRAM as _ROWS_PER_PROGRAM,
    _mul_stage2_vector_variants_TOP1_INNER as _TOP1_INNER,
    _mul_stage2_vector_variants_TOP1_ROWS as _TOP1_ROWS,
    run_top1_vector as run_top1_vector,
    top1_block4_vector_kernel as top1_block4_vector_kernel,
    top1_block4_vector_kernel_full as top1_block4_vector_kernel_full,
    top1_permuted_vector_kernel as top1_permuted_vector_kernel,
    top1_permuted_vector_kernel_full as top1_permuted_vector_kernel_full,
)
