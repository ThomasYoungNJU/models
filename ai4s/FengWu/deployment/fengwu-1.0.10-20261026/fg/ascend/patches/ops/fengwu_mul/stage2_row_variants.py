"""Compatibility shim; active personal implementation is centralized."""
from flag_gems.fengwu_operators import (
    _mul_stage2_row_variants_INNER_BLOCK as _INNER_BLOCK,
    _mul_stage2_row_variants_ROWS_PER_PROGRAM as _ROWS_PER_PROGRAM,
    _mul_stage2_row_variants_TOP1_INNER as _TOP1_INNER,
    _mul_stage2_row_variants_TOP1_ROWS as _TOP1_ROWS,
    run_top1_rows as run_top1_rows,
    top1_block4_rows_kernel as top1_block4_rows_kernel,
    top1_contig_rows_kernel as top1_contig_rows_kernel,
    top1_contig_rows_split_kernel as top1_contig_rows_split_kernel,
    top1_permuted_rows_kernel as top1_permuted_rows_kernel,
)
