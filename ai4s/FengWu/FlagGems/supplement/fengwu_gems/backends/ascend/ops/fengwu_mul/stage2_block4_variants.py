"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_operators import (
    _mul_stage2_block4_variants_BLOCK_I as _BLOCK_I,
    _mul_stage2_block4_variants_BLOCK_J as _BLOCK_J,
    _mul_stage2_block4_variants_BLOCK_K as _BLOCK_K,
    _mul_stage2_block4_variants_BLOCK_N as _BLOCK_N,
    _mul_stage2_block4_variants_TOP1_ROWS as _TOP1_ROWS,
    run_top1_block4_exact as run_top1_block4_exact,
    run_top1_block4_masked as run_top1_block4_masked,
    top1_block4_exact_kernel as top1_block4_exact_kernel,
    top1_block4_masked_kernel as top1_block4_masked_kernel,
)
