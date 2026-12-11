"""Portable forward optimizations derived from personal Huawei FengWu kernels."""

from __future__ import annotations
from typing import Any, Optional
import math
import os
import torch
import triton
import triton.language as tl
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.fengwu_dispatch import (
    TOP10_OUTPUT_STORAGE_OFFSET,
    TOP10_OUTPUT_STRIDE,
    TOP10_X_SHAPE,
    TOP11_OUTPUT_STORAGE_OFFSET,
    TOP11_OUTPUT_STRIDE,
    TOP11_X_SHAPE,
    TOP1_X_LAYOUT_STRIDES,
    TOP1_X_SHAPE,
    TOP1_Y_SHAPE,
    TOP1_Y_STRIDE,
    TOP2_BLOCK4_X_STRIDE,
    TOP2_OUTPUT_STRIDE,
    TOP2_PERMUTED_X_STRIDE,
    TOP2_X_SHAPE,
    TOP3_OUTPUT_STRIDE,
    TOP3_X_SHAPE,
    TOP4_OUTPUT_STRIDE,
    TOP4_X_SHAPE,
    TOP5_OUTPUT_STRIDE,
    TOP5_X_SHAPE,
    TOP6_OUTPUT_STORAGE_OFFSET,
    TOP6_OUTPUT_STRIDE,
    TOP6_X_SHAPE,
    TOP7_OUTPUT_STORAGE_OFFSET,
    TOP7_OUTPUT_STRIDE,
    TOP7_X_SHAPE,
    TOP8_OUTPUT_STORAGE_OFFSET,
    TOP8_OUTPUT_STRIDE,
    TOP8_X_SHAPE,
    TOP9_OUTPUT_STORAGE_OFFSET,
    TOP9_OUTPUT_STRIDE,
    TOP9_X_SHAPE,
    can_use_top1,
    can_use_top10,
    can_use_top11,
    can_use_top2,
    can_use_top3,
    can_use_top4,
    can_use_top5,
    can_use_top6,
    can_use_top7,
    can_use_top8,
    can_use_top9,
    prepare_addmm_inputs,
    top1_x_layout_name,
    top3_x_layout_name,
    top4_x_layout_name,
    top5_x_layout_name,
    get_addmm_tiles,
)


@libentry()
@triton.jit
def mean_dim_non_inner_contiguous_kernel(
    X,
    Mean,
    K,
    N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Reduce contiguous [M, N, K] over N without transposing the input."""
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k < K

    base = pid_m * N * K
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for n in range(0, N):
        value = tl.load(X + base + n * K + k, mask=k_mask, other=0.0)
        acc += value.to(tl.float32)

    tl.store(Mean + pid_m * K + k, acc / N, mask=k_mask)


@libentry()
@triton.jit
def softmax_kernel_inner_72_batched_rows(
    output_ptr,
    input_ptr,
    M,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Compute several contiguous 72-element softmax rows per program."""
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    offsets = rows[:, None] * N + cols[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    inp = tl.load(input_ptr + offsets, mask=mask, other=-float("inf")).to(tl.float32)
    max_value = tl.max(inp, axis=1)
    numerator = tl.exp(inp - max_value[:, None])
    denominator = tl.sum(numerator, axis=1)
    out = numerator / denominator[:, None]
    tl.store(output_ptr + offsets, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def layer_norm_fengwu_batched_rows_kernel(
    in_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    out_mean_ptr,
    out_rstd_ptr,
    M,
    N,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """LayerNorm several short contiguous rows in one program.

    The stock kernels process only 8 rows/program for N=96 and 1 row/program
    for N=192/384/768/1152.  FengWu has many rows of exactly these widths, so
    batching rows amortizes program scheduling while preserving one independent
    reduction per row.
    """
    pid = ext.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(in_ptr + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / N
    centered = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(centered * centered, axis=1) / N
    rstd = tl.math.rsqrt(var + eps)

    w = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    b = tl.load(bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    out = centered * rstd[:, None] * w[None, :] + b[None, :]

    tl.store(out_ptr + rows[:, None] * N + cols[None, :], out, mask=mask)
    tl.store(out_mean_ptr + rows, mean, mask=row_mask)
    tl.store(out_rstd_ptr + rows, rstd, mask=row_mask)


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def addmm_kernel(
    A,
    B,
    bias,
    C,
    alpha,
    beta,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_im: tl.constexpr,
    stride_in: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_IS_VECTOR: tl.constexpr,
    BIAS_IS_SCALAR: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_z = tl.program_id(1)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # Visit neighboring M tiles before advancing N to improve B-tile reuse.
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    ram = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rbn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
    A += ram[:, None] * stride_am + rk[None, :] * stride_ak
    B += rk[:, None] * stride_bk + rbn[None, :] * stride_bn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    for k in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
        if EVEN_K:
            a = tl.load(A, mask=(ram < M)[:, None], other=0.0)
            b = tl.load(B, mask=(rbn < N)[None, :], other=0.0)
        else:
            k_remaining = K - k * (BLOCK_K * SPLIT_K)
            a = tl.load(
                A,
                mask=(ram < M)[:, None] & (rk < k_remaining)[None, :],
                other=0.0,
            )
            b = tl.load(
                B,
                mask=(rk < k_remaining)[:, None] & (rbn < N)[None, :],
                other=0.0,
            )
        acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
        A += BLOCK_K * SPLIT_K * stride_ak
        B += BLOCK_K * SPLIT_K * stride_bk

    C += ram[:, None] * stride_cm + rbn[None, :] * stride_cn
    mask = (ram < M)[:, None] & (rbn < N)[None, :]
    if BIAS_IS_VECTOR:
        # Load a 1-D bias once per output-column tile.
        bias_tile = tl.load(
            bias + stride_in * rbn,
            mask=rbn < N,
            other=0.0,
        )[None, :]
    elif BIAS_IS_SCALAR:
        bias_tile = tl.load(bias)
    else:
        bias += stride_im * ram[:, None] + stride_in * rbn[None, :]
        bias_tile = tl.load(bias, mask=mask, other=0.0)
    acc = acc * alpha + bias_tile.to(acc.dtype) * beta
    tl.store(C, acc.to(C.dtype.element_ty), mask=mask)


def mean_dim_forward(x, plan, keepdim, dtype):
    M, N, K, dim0 = plan
    out_shape = list(x.shape)
    out_shape[dim0] = 1
    out = torch.empty(out_shape, dtype=dtype, device=x.device)
    block_k = 4096  # Existing validated personal tile; not retuned here.
    grid = (M, triton.cdiv(K, block_k))
    with torch_device_fn.device(x.device):
        mean_dim_non_inner_contiguous_kernel[grid](x, out, K, N=N, BLOCK_K=block_k)
    if not keepdim:
        out = out.squeeze(dim0)
    return out


def softmax_72_forward(out, x, M):
    block_m = 128  # Existing validated batched-row configuration.
    grid = (triton.cdiv(M, block_m), 1, 1)
    softmax_kernel_inner_72_batched_rows[grid](out, x, M, N=72, BLOCK_M=block_m, BLOCK_N=128)


def layer_norm_forward(x, y, weight, bias, mean, rstd, M, N, eps, plan):
    BLOCK_M, BLOCK_N = plan
    grid = (triton.cdiv(M, BLOCK_M), 1, 1)
    layer_norm_fengwu_batched_rows_kernel[grid](
        x, y, weight, bias, mean, rstd, M, N, eps, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
    )


def _launch_addmm(bias, mat1, mat2, out, alpha, beta):
    M, K = mat1.shape
    _, N = mat2.shape
    bias, mat1, mat2, bias_stride_m, bias_stride_n, bias_is_vector, bias_is_scalar = (
        prepare_addmm_inputs(bias, mat1, mat2, out.shape)
    )
    dot_out_dtype = tl.float32
    block_m, block_n, block_k = get_addmm_tiles(M, N, K)
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        META.get("SPLIT_K", 1),
    )
    with torch_device_fn.device(mat1.device):
        addmm_kernel[grid](
            mat1,
            mat2,
            bias,
            out,
            alpha,
            beta,
            M,
            N,
            K,
            mat1.stride(0),
            mat1.stride(1),
            mat2.stride(0),
            mat2.stride(1),
            bias_stride_m,
            bias_stride_n,
            out.stride(0),
            out.stride(1),
            dot_out_dtype=dot_out_dtype,
            GROUP_M=8,
            BIAS_IS_VECTOR=bias_is_vector,
            BIAS_IS_SCALAR=bias_is_scalar,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            SPLIT_K=1,
            EVEN_K=(K % block_k == 0),
            num_warps=4,
            num_stages=2,
        )
    return out


_mul_stage2_block4_variants_TOP1_ROWS = 10800

_mul_stage2_block4_variants_BLOCK_N = 8


@triton.jit
def top1_block4_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
):
    """Exact Top1 block4 tile for the profiled I=6, J=12, K=8 layout.

    The input address formula is the profiled physical layout, not a logical
    contiguous reshape: x[n,i,j,k] is at n*2304+i*384+j*32+k.  The fixed
    tile removes the I/J/K masks used by the generic candidate and loads one
    y tile for all BLOCK_N rows in a program.
    """
    pid_n = tl.program_id(0)

    i = tl.arange(0, 6)[:, None, None]
    j = tl.arange(0, 12)[None, :, None]
    k = tl.arange(0, 8)[None, None, :]
    y_offset = i * 96 + j * 8 + k
    y_value = tl.load(y_ptr + y_offset)

    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        x_offset = n * 2304 + i * 384 + j * 32 + k
        out_offset = n * 576 + y_offset
        x_value = tl.load(x_ptr + x_offset)
        tl.store(out_ptr + out_offset, x_value * y_value)


def run_top1_block4_exact(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Run the exact fixed-size Top1 block4 kernel.

    This entry point is intentionally separate from the masked implementation
    so the latter remains available as a safe A/B and fallback candidate.
    The caller's strict Top1 guard guarantees the fixed shape and strides.
    """
    out = torch.empty((10800, 6, 12, 8), device=x.device, dtype=x.dtype)
    grid = (
        triton.cdiv(_mul_stage2_block4_variants_TOP1_ROWS, _mul_stage2_block4_variants_BLOCK_N),
    )
    top1_block4_exact_kernel[grid](
        x,
        y,
        out,
        BLOCK_N=_mul_stage2_block4_variants_BLOCK_N,
        num_warps=4,
        num_stages=1,
    )
    return out


_mul_stage2_row_variants_TOP1_ROWS = 10800

_mul_stage2_row_variants_ROWS_PER_PROGRAM = 8

_mul_stage2_row_variants_INNER_BLOCK = 576


@triton.jit
def top1_contig_rows_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    inner = tl.arange(0, INNER)
    row_mask = rows[:, None] < n_rows
    inner_mask = inner[None, :] < 576
    mask = row_mask & inner_mask

    x_offsets = rows[:, None] * 576 + inner[None, :]
    y_offsets = inner
    x_value = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets, mask=inner < 576, other=0.0)
    tl.store(out_ptr + x_offsets, x_value * y_value, mask=mask)


@triton.jit
def top1_block4_rows_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    inner = tl.arange(0, INNER)
    row_mask = rows[:, None] < n_rows
    inner_mask = inner[None, :] < 576
    mask = row_mask & inner_mask

    group = inner // 8
    lane = inner % 8
    x_offsets = rows[:, None] * 2304 + group[None, :] * 32 + lane[None, :]
    out_offsets = rows[:, None] * 576 + inner[None, :]
    y_offsets = inner
    x_value = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets, mask=inner < 576, other=0.0)
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=mask)


@triton.jit
def top1_permuted_rows_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
    INNER: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    inner = tl.arange(0, INNER)
    row_mask = rows[:, None] < n_rows
    inner_mask = inner[None, :] < 576
    mask = row_mask & inner_mask

    group = inner // 8
    lane = inner % 8
    x_offsets = rows[:, None] * 2304 + lane[None, :] * 72 + group[None, :]
    out_offsets = rows[:, None] * 576 + inner[None, :]
    y_offsets = inner
    x_value = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets, mask=inner < 576, other=0.0)
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=mask)


def run_top1_rows(x, y, layout, rows_per_program=_mul_stage2_row_variants_ROWS_PER_PROGRAM):
    import torch

    out = torch.empty((10800, 6, 12, 8), device=x.device, dtype=x.dtype)
    kernel = {
        "contiguous": top1_contig_rows_kernel,
        "stride_block4": top1_block4_rows_kernel,
        "stride_permuted_last": top1_permuted_rows_kernel,
    }[layout]
    grid = ((_mul_stage2_row_variants_TOP1_ROWS + rows_per_program - 1) // rows_per_program,)
    kernel[grid](
        x,
        y,
        out,
        _mul_stage2_row_variants_TOP1_ROWS,
        ROWS=rows_per_program,
        INNER=_mul_stage2_row_variants_INNER_BLOCK,
    )
    return out


_mul_stage2_vector_variants_TOP1_ROWS = 10800

_mul_stage2_vector_variants_ROWS_PER_PROGRAM = 8


@triton.jit
def top1_block4_vector_kernel(
    x_ptr, y_ptr, out_ptr, ROWS: tl.constexpr, N_ROWS: tl.constexpr, ROW_OFFSET: tl.constexpr
):
    pid = tl.program_id(0)
    row_start = ROW_OFFSET + pid * ROWS
    row_group = tl.arange(0, ROWS * 72)[:, None]
    lane = tl.arange(0, 8)[None, :]
    row = row_group // 72
    group = row_group % 72
    x_offsets = (row_start * 72 + row_group) * 32 + lane
    row_mask = row < N_ROWS
    x_value = tl.load(x_ptr + x_offsets, mask=row_mask, other=0.0)
    y_offsets = group * 8 + lane
    y_value = tl.load(y_ptr + y_offsets)
    out_offsets = (row_start + row) * 576 + group * 8 + lane
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=row_mask)


@triton.jit
def top1_permuted_vector_kernel(
    x_ptr, y_ptr, out_ptr, ROWS: tl.constexpr, N_ROWS: tl.constexpr, ROW_OFFSET: tl.constexpr
):
    pid = tl.program_id(0)
    row_start = ROW_OFFSET + pid * ROWS
    row_lane = tl.arange(0, ROWS * 8)[:, None]
    group = tl.arange(0, 72)[None, :]
    row = row_lane // 8
    lane = row_lane % 8
    x_offsets = (row_start + row) * 2304 + lane * 72 + group
    row_mask = row < N_ROWS
    x_value = tl.load(x_ptr + x_offsets, mask=row_mask, other=0.0)
    y_offsets = group * 8 + lane
    y_value = tl.load(y_ptr + y_offsets)
    out_offsets = (row_start + row) * 576 + group * 8 + lane
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=row_mask)


def run_top1_vector(x, y, layout, rows_per_program=_mul_stage2_vector_variants_ROWS_PER_PROGRAM):
    import torch

    out = torch.empty((10800, 6, 12, 8), device=x.device, dtype=x.dtype)
    full_programs = _mul_stage2_vector_variants_TOP1_ROWS // rows_per_program
    tail_rows = _mul_stage2_vector_variants_TOP1_ROWS % rows_per_program
    full_kernel = {
        "stride_block4": top1_block4_vector_kernel,
        "stride_permuted_last": top1_permuted_vector_kernel,
    }[layout]
    tail_kernel = {
        "stride_block4": top1_block4_vector_kernel,
        "stride_permuted_last": top1_permuted_vector_kernel,
    }[layout]
    if full_programs:
        full_kernel[(full_programs,)](
            x,
            y,
            out,
            ROWS=rows_per_program,
            N_ROWS=_mul_stage2_vector_variants_TOP1_ROWS,
            ROW_OFFSET=0,
        )
    if tail_rows:
        tail_kernel[(1,)](
            x,
            y,
            out,
            ROWS=tail_rows,
            N_ROWS=_mul_stage2_vector_variants_TOP1_ROWS,
            ROW_OFFSET=full_programs * rows_per_program,
        )
    return out


_mul_top10_TOP10_NUMEL = 1 * 6 * 16200 * 192

_mul_top10_TOP10_BLOCK = 8192

_mul_top10_TOP10_TILES = (
    _mul_top10_TOP10_NUMEL + _mul_top10_TOP10_BLOCK - 1
) // _mul_top10_TOP10_BLOCK


@triton.jit
def top10_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[0]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    scale = tl.load(y_ptr)
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * scale, mask=mask)


def top10_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top10(x, y):
        raise ValueError(
            "unsupported pure-Triton Top10 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP10_X_SHAPE, device=x.device, dtype=x.dtype)
    top10_forward_kernel[(_mul_top10_TOP10_TILES,)](
        x,
        y,
        out,
        _mul_top10_TOP10_NUMEL,
        BLOCK=_mul_top10_TOP10_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP10_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP10_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top10 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_mul_top11_TOP11_NUMEL = 225 * 6 * 72 * 64

_mul_top11_TOP11_BLOCK = 8192

_mul_top11_TOP11_TILES = (
    _mul_top11_TOP11_NUMEL + _mul_top11_TOP11_BLOCK - 1
) // _mul_top11_TOP11_BLOCK


@triton.jit
def top11_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[0]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    scale = tl.load(y_ptr)
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * scale, mask=mask)


def top11_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top11(x, y):
        raise ValueError(
            "unsupported pure-Triton Top11 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP11_X_SHAPE, device=x.device, dtype=x.dtype)
    top11_forward_kernel[(_mul_top11_TOP11_TILES,)](
        x,
        y,
        out,
        _mul_top11_TOP11_NUMEL,
        BLOCK=_mul_top11_TOP11_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP11_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP11_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top11 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_mul_top1_STAGE2_CONTIG_ROWS = 16

_mul_top1_STAGE2_PERMUTED_ROWS = 8


def top1_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top1(x, y):
        raise ValueError(
            "Triton FengWu Top1 only supports fp32 NPU tensors with "
            f"x shape={TOP1_X_SHAPE}, y shape={TOP1_Y_SHAPE}, "
            f"x strides={tuple(TOP1_X_LAYOUT_STRIDES.values())}, "
            f"y stride={TOP1_Y_STRIDE}; got "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"dtype={x.dtype} device={x.device}, "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"dtype={y.dtype} device={y.device}"
        )

    layout = top1_x_layout_name(x)
    if layout == "contiguous":
        return run_top1_rows(
            x,
            y,
            layout,
            rows_per_program=_mul_top1_STAGE2_CONTIG_ROWS,
        )
    if layout == "stride_block4":
        return run_top1_block4_exact(x, y)
    return run_top1_vector(
        x,
        y,
        layout,
        rows_per_program=_mul_top1_STAGE2_PERMUTED_ROWS,
    )


_mul_top2_TOP2_N = 5400

_mul_top2_TOP2_I = 6

_mul_top2_TOP2_J = 12

_mul_top2_TOP2_K = 8

_mul_top2_BLOCK_N = 5

_mul_top2_PERMUTED_VECTOR_ROWS = 16

_mul_top2_CONTIGUOUS_BLOCK_N = 15


@triton.jit
def top2_block4_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Forward: x[n,i,j,k] = n*2304+i*384+j*32+k."""
    pid_n = tl.program_id(0)
    i = tl.arange(0, BLOCK_I)[:, None, None]
    j = tl.arange(0, BLOCK_J)[None, :, None]
    k = tl.arange(0, BLOCK_K)[None, None, :]
    y_offset = i * 96 + j * 8 + k
    y_value = tl.load(y_ptr + y_offset)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        x_offset = n * 2304 + i * 384 + j * 32 + k
        out_offset = n * 576 + y_offset
        x_value = tl.load(x_ptr + x_offset)
        tl.store(out_ptr + out_offset, x_value * y_value)


@triton.jit
def top2_permuted_vector_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
):
    """Vectorized permuted layout: rows x 72 groups x 8 lanes."""
    pid = tl.program_id(0)
    row_lane = tl.arange(0, ROWS * 8)[:, None]
    group = tl.arange(0, 72)[None, :]
    row = row_lane // 8
    lane = row_lane % 8
    row_start = pid * ROWS
    row_mask = row_start + row < n_rows
    x_offsets = (row_start + row) * 2304 + lane * 72 + group
    y_offsets = group * 8 + lane
    out_offsets = (row_start + row) * 576 + group * 8 + lane
    x_value = tl.load(x_ptr + x_offsets, mask=row_mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets)
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=row_mask)


@triton.jit
def top2_contiguous_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Forward: x[n,i,j,k] = out[n,i,j,k] = n*576+i*96+j*8+k."""
    pid_n = tl.program_id(0)
    i = tl.arange(0, BLOCK_I)[:, None, None]
    j = tl.arange(0, BLOCK_J)[None, :, None]
    k = tl.arange(0, BLOCK_K)[None, None, :]
    y_offset = i * 96 + j * 8 + k
    y_value = tl.load(y_ptr + y_offset)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        offset = n * 576 + y_offset
        x_value = tl.load(x_ptr + offset)
        tl.store(out_ptr + offset, x_value * y_value)


def top2_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top2(x, y):
        raise ValueError(
            "unsupported pure-Triton training Top2 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype} device={x.device}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype} device={y.device}"
        )
    out = torch.empty(TOP2_X_SHAPE, device=x.device, dtype=x.dtype)
    x_stride = tuple(x.stride())
    if x_stride == TOP2_BLOCK4_X_STRIDE:
        grid = (_mul_top2_TOP2_N // _mul_top2_BLOCK_N,)
        top2_block4_exact_kernel[grid](
            x,
            y,
            out,
            BLOCK_N=_mul_top2_BLOCK_N,
            BLOCK_I=_mul_top2_TOP2_I,
            BLOCK_J=_mul_top2_TOP2_J,
            BLOCK_K=_mul_top2_TOP2_K,
            num_warps=4,
            num_stages=1,
        )
    elif x_stride == TOP2_PERMUTED_X_STRIDE:
        grid = (
            (_mul_top2_TOP2_N + _mul_top2_PERMUTED_VECTOR_ROWS - 1)
            // _mul_top2_PERMUTED_VECTOR_ROWS,
        )
        top2_permuted_vector_kernel[grid](
            x,
            y,
            out,
            _mul_top2_TOP2_N,
            ROWS=_mul_top2_PERMUTED_VECTOR_ROWS,
            num_warps=8,
            num_stages=1,
        )
    else:
        grid = (_mul_top2_TOP2_N // _mul_top2_CONTIGUOUS_BLOCK_N,)
        top2_contiguous_exact_kernel[grid](
            x,
            y,
            out,
            BLOCK_N=_mul_top2_CONTIGUOUS_BLOCK_N,
            BLOCK_I=_mul_top2_TOP2_I,
            BLOCK_J=_mul_top2_TOP2_J,
            BLOCK_K=_mul_top2_TOP2_K,
            num_warps=4,
            num_stages=1,
        )
    if tuple(out.stride()) != TOP2_OUTPUT_STRIDE:
        raise RuntimeError(f"unexpected Top2 output stride: {tuple(out.stride())}")
    return out


_mul_top3_TOP3_N = 1350

_mul_top3_BLOCK4_N = 30

_mul_top3_CONTIGUOUS_N = 15

_mul_top3_FORWARD_ROWS = 8


@triton.jit
def top3_block4_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
):
    """Forward for x[n,i,j,k] = n*4608+i*768+j*64+k."""
    pid_n = tl.program_id(0)
    i = tl.arange(0, 6)[:, None, None]
    j = tl.arange(0, 12)[None, :, None]
    k = tl.arange(0, 16)[None, None, :]
    y_offset = i * 192 + j * 16 + k
    y_value = tl.load(y_ptr + y_offset)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        x_offset = n * 4608 + i * 768 + j * 64 + k
        out_offset = n * 1152 + y_offset
        x_value = tl.load(x_ptr + x_offset)
        tl.store(out_ptr + out_offset, x_value * y_value)


@triton.jit
def top3_contiguous_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
):
    """Forward for contiguous x/output with the Top3 inner row flattened."""
    pid_n = tl.program_id(0)
    inner = tl.arange(0, 1152)
    y_value = tl.load(y_ptr + inner)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        offset = n * 1152 + inner
        x_value = tl.load(x_ptr + offset)
        tl.store(out_ptr + offset, x_value * y_value)


@triton.jit
def top3_permuted_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
):
    """Forward for x[n,i,j,k] at n*4608+i*12+j+k*72."""
    pid = tl.program_id(0)
    row_lane = tl.arange(0, ROWS * 16)[:, None]
    group = tl.arange(0, 72)[None, :]
    row = row_lane // 16
    lane = row_lane % 16
    n = pid * ROWS + row
    mask = n < n_rows

    x_offsets = n * 4608 + lane * 72 + group
    y_offsets = group * 16 + lane
    out_offsets = n * 1152 + group * 16 + lane
    x_value = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets)
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=mask)


def top3_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top3(x, y):
        raise ValueError(
            "unsupported pure-Triton Top3 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype} device={x.device}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype} device={y.device}"
        )
    out = torch.empty(TOP3_X_SHAPE, device=x.device, dtype=x.dtype)
    layout = top3_x_layout_name(x)
    if layout == "block4":
        grid = (triton.cdiv(_mul_top3_TOP3_N, _mul_top3_BLOCK4_N),)
        top3_block4_exact_kernel[grid](
            x, y, out, BLOCK_N=_mul_top3_BLOCK4_N, num_warps=4, num_stages=2
        )
    elif layout == "contiguous":
        grid = (triton.cdiv(_mul_top3_TOP3_N, _mul_top3_CONTIGUOUS_N),)
        top3_contiguous_exact_kernel[grid](
            x, y, out, BLOCK_N=_mul_top3_CONTIGUOUS_N, num_warps=8, num_stages=2
        )
    else:
        grid = (triton.cdiv(_mul_top3_TOP3_N, _mul_top3_FORWARD_ROWS),)
        top3_permuted_forward_kernel[grid](
            x, y, out, _mul_top3_TOP3_N, ROWS=_mul_top3_FORWARD_ROWS, num_warps=8, num_stages=1
        )
    if tuple(out.stride()) != TOP3_OUTPUT_STRIDE:
        raise RuntimeError(f"unexpected Top3 output stride: {tuple(out.stride())}")
    return out


_mul_top4_TOP4_N = 1350

_mul_top4_BLOCK4_N = 10

_mul_top4_CONTIGUOUS_N = 30

_mul_top4_PERMUTED_ROWS = 2


@triton.jit
def top4_block4_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
):
    """Forward for x[n,i,j,k] = n*13824+i*2304+j*192+k."""
    pid_n = tl.program_id(0)
    i = tl.arange(0, 6)[:, None, None]
    j = tl.arange(0, 12)[None, :, None]
    k = tl.arange(0, 48)[None, None, :]
    y_offset = i * 576 + j * 48 + k
    y_value = tl.load(y_ptr + y_offset)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        x_offset = n * 13824 + i * 2304 + j * 192 + k
        out_offset = n * 3456 + y_offset
        x_value = tl.load(x_ptr + x_offset)
        tl.store(out_ptr + out_offset, x_value * y_value)


@triton.jit
def top4_contiguous_exact_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_N: tl.constexpr,
):
    """Forward for contiguous x/output with the inner row flattened."""
    pid_n = tl.program_id(0)
    inner = tl.arange(0, 3456)
    y_value = tl.load(y_ptr + inner)
    for n_offset in range(BLOCK_N):
        n = pid_n * BLOCK_N + n_offset
        offset = n * 3456 + inner
        x_value = tl.load(x_ptr + offset)
        tl.store(out_ptr + offset, x_value * y_value)


@triton.jit
def top4_permuted_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_rows,
    ROWS: tl.constexpr,
):
    """Forward for x[n,i,j,k] = n*13824+i*12+j+k*72."""
    pid = tl.program_id(0)
    row_lane = tl.arange(0, ROWS * 48)[:, None]
    group = tl.arange(0, 72)[None, :]
    row = row_lane // 48
    lane = row_lane % 48
    n = pid * ROWS + row
    mask = n < n_rows
    x_offsets = n * 13824 + lane * 72 + group
    y_offsets = group * 48 + lane
    out_offsets = n * 3456 + group * 48 + lane
    x_value = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + y_offsets)
    tl.store(out_ptr + out_offsets, x_value * y_value, mask=mask)


def top4_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top4(x, y):
        raise ValueError(
            "unsupported pure-Triton Top4 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype} device={x.device}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype} device={y.device}"
        )
    out = torch.empty(TOP4_X_SHAPE, device=x.device, dtype=x.dtype)
    layout = top4_x_layout_name(x)
    if layout == "block4":
        grid = (_mul_top4_TOP4_N // _mul_top4_BLOCK4_N,)
        top4_block4_exact_kernel[grid](
            x, y, out, BLOCK_N=_mul_top4_BLOCK4_N, num_warps=4, num_stages=2
        )
    elif layout == "contiguous":
        grid = (_mul_top4_TOP4_N // _mul_top4_CONTIGUOUS_N,)
        top4_contiguous_exact_kernel[grid](
            x, y, out, BLOCK_N=_mul_top4_CONTIGUOUS_N, num_warps=8, num_stages=2
        )
    else:
        grid = (triton.cdiv(_mul_top4_TOP4_N, _mul_top4_PERMUTED_ROWS),)
        top4_permuted_forward_kernel[grid](
            x, y, out, _mul_top4_TOP4_N, ROWS=_mul_top4_PERMUTED_ROWS, num_warps=8, num_stages=1
        )
    if tuple(out.stride()) != TOP4_OUTPUT_STRIDE:
        raise RuntimeError(f"unexpected Top4 output stride: {tuple(out.stride())}")
    return out


_mul_top5_TOP5_GROUPS = 90 * 180

_mul_top5_TOP5_K = 48

_mul_top5_TOP5_INNER = _mul_top5_TOP5_GROUPS * _mul_top5_TOP5_K

_mul_top5_TOP5_FORWARD_GROUPS = 16

_mul_top5_TOP5_GROUP_TILES = (
    _mul_top5_TOP5_GROUPS + _mul_top5_TOP5_FORWARD_GROUPS - 1
) // _mul_top5_TOP5_FORWARD_GROUPS

_mul_top5_TOP5_CONTIGUOUS_BLOCK = 8192

_mul_top5_TOP5_CONTIGUOUS_TILES = (
    _mul_top5_TOP5_INNER + _mul_top5_TOP5_CONTIGUOUS_BLOCK - 1
) // _mul_top5_TOP5_CONTIGUOUS_BLOCK


@triton.jit
def top5_block4_a_exact_kernel(x_ptr, y_ptr, out_ptr):
    """Forward for x stride (192,622080,3456,1)."""
    pid = tl.program_id(0)
    n = tl.arange(0, 6)[:, None, None]
    group = (pid * 16 + tl.arange(0, 16))[None, :, None]
    k = tl.arange(0, 48)[None, None, :]
    i = group // 180
    j = group % 180
    valid = group < 16200
    y_offset = group * 48 + k
    x_offset = n * 192 + i * 622080 + j * 3456 + k
    out_offset = n * 777600 + y_offset
    y_value = tl.load(y_ptr + y_offset, mask=valid, other=0.0)
    x_value = tl.load(x_ptr + x_offset, mask=valid, other=0.0)
    tl.store(out_ptr + out_offset, x_value * y_value, mask=valid)


@triton.jit
def top5_block4_b_exact_kernel(x_ptr, y_ptr, out_ptr):
    """Forward for x stride (3110400,34560,192,1)."""
    pid = tl.program_id(0)
    n = tl.arange(0, 6)[:, None, None]
    group = (pid * 16 + tl.arange(0, 16))[None, :, None]
    k = tl.arange(0, 48)[None, None, :]
    i = group // 180
    j = group % 180
    valid = group < 16200
    y_offset = group * 48 + k
    x_offset = n * 3110400 + i * 34560 + j * 192 + k
    out_offset = n * 777600 + y_offset
    y_value = tl.load(y_ptr + y_offset, mask=valid, other=0.0)
    x_value = tl.load(x_ptr + x_offset, mask=valid, other=0.0)
    tl.store(out_ptr + out_offset, x_value * y_value, mask=valid)


@triton.jit
def top5_permuted_forward_kernel(x_ptr, y_ptr, out_ptr):
    """Forward for x stride (3110400,180,1,16200)."""
    pid = tl.program_id(0)
    n = tl.arange(0, 6)[:, None, None]
    group = (pid * 16 + tl.arange(0, 16))[None, :, None]
    k = tl.arange(0, 48)[None, None, :]
    valid = group < 16200
    y_offset = group * 48 + k
    x_offset = n * 3110400 + group + k * 16200
    out_offset = n * 777600 + y_offset
    y_value = tl.load(y_ptr + y_offset, mask=valid, other=0.0)
    x_value = tl.load(x_ptr + x_offset, mask=valid, other=0.0)
    tl.store(out_ptr + out_offset, x_value * y_value, mask=valid)


@triton.jit
def top5_contiguous_rows_kernel(x_ptr, y_ptr, out_ptr):
    """Contiguous forward with a long inner tile and a small n loop."""
    pid = tl.program_id(0)
    inner = pid * 8192 + tl.arange(0, 8192)
    valid = inner < 777600
    y_value = tl.load(y_ptr + inner, mask=valid, other=0.0)
    for n in range(6):
        offset = n * 777600 + inner
        x_value = tl.load(x_ptr + offset, mask=valid, other=0.0)
        tl.store(out_ptr + offset, x_value * y_value, mask=valid)


def top5_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top5(x, y):
        raise ValueError(
            "unsupported pure-Triton Top5 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )
    out = torch.empty(TOP5_X_SHAPE, device=x.device, dtype=x.dtype)
    layout = top5_x_layout_name(x)
    grid = (_mul_top5_TOP5_GROUP_TILES,)
    if layout == "block4_a":
        top5_block4_a_exact_kernel[grid](x, y, out, num_warps=8, num_stages=1)
    elif layout == "block4_b":
        top5_block4_b_exact_kernel[grid](x, y, out, num_warps=8, num_stages=1)
    elif layout == "permuted":
        top5_permuted_forward_kernel[grid](x, y, out, num_warps=8, num_stages=1)
    else:
        top5_contiguous_rows_kernel[(_mul_top5_TOP5_CONTIGUOUS_TILES,)](
            x, y, out, num_warps=8, num_stages=1
        )
    if tuple(out.stride()) != TOP5_OUTPUT_STRIDE or int(out.storage_offset()) != 0:
        raise RuntimeError(f"unexpected Top5 output layout: stride={tuple(out.stride())}")
    return out


_mul_top6_TOP6_NUMEL = 3600 * 3 * 72 * 32

_mul_top6_TOP6_BLOCK = 4096

_mul_top6_TOP6_TILES = (_mul_top6_TOP6_NUMEL + _mul_top6_TOP6_BLOCK - 1) // _mul_top6_TOP6_BLOCK


@triton.jit
def top6_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[0]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    scale = tl.load(y_ptr)
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * scale, mask=mask)


def top6_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top6(x, y):
        raise ValueError(
            "unsupported pure-Triton Top6 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP6_X_SHAPE, device=x.device, dtype=x.dtype)
    top6_forward_kernel[(_mul_top6_TOP6_TILES,)](
        x,
        y,
        out,
        _mul_top6_TOP6_NUMEL,
        BLOCK=_mul_top6_TOP6_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP6_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP6_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top6 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_mul_top7_TOP7_NUMEL = 900 * 6 * 72 * 32

_mul_top7_TOP7_BLOCK = 8192

_mul_top7_TOP7_TILES = (_mul_top7_TOP7_NUMEL + _mul_top7_TOP7_BLOCK - 1) // _mul_top7_TOP7_BLOCK


@triton.jit
def top7_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[0]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    scale = tl.load(y_ptr)
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * scale, mask=mask)


def top7_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top7(x, y):
        raise ValueError(
            "unsupported pure-Triton Top7 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP7_X_SHAPE, device=x.device, dtype=x.dtype)
    top7_forward_kernel[(_mul_top7_TOP7_TILES,)](
        x,
        y,
        out,
        _mul_top7_TOP7_NUMEL,
        BLOCK=_mul_top7_TOP7_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP7_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP7_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top7 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_mul_top8_TOP8_NUMEL = 1 * 69 * 721 * 1440

_mul_top8_TOP8_BLOCK = 8192

_mul_top8_TOP8_TILES = (_mul_top8_TOP8_NUMEL + _mul_top8_TOP8_BLOCK - 1) // _mul_top8_TOP8_BLOCK


@triton.jit
def top8_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[i]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y_value = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * y_value, mask=mask)


def top8_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top8(x, y):
        raise ValueError(
            "unsupported pure-Triton Top8 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP8_X_SHAPE, device=x.device, dtype=x.dtype)
    top8_forward_kernel[(_mul_top8_TOP8_TILES,)](
        x,
        y,
        out,
        _mul_top8_TOP8_NUMEL,
        BLOCK=_mul_top8_TOP8_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP8_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP8_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top8 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_mul_top9_TOP9_NUMEL = 225 * 6 * 72 * 192

_mul_top9_TOP9_BLOCK = 8192

_mul_top9_TOP9_TILES = (_mul_top9_TOP9_NUMEL + _mul_top9_TOP9_BLOCK - 1) // _mul_top9_TOP9_BLOCK


@triton.jit
def top9_forward_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    """Flat contiguous forward: out[i] = x[i] * y[0]."""

    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < numel
    scale = tl.load(y_ptr)
    x_value = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    tl.store(out_ptr + offsets, x_value * scale, mask=mask)


def top9_forward(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if not can_use_top9(x, y):
        raise ValueError(
            "unsupported pure-Triton Top9 layout: "
            f"x shape={tuple(x.shape)} stride={tuple(x.stride())} "
            f"offset={x.storage_offset()} dtype={x.dtype}; "
            f"y shape={tuple(y.shape)} stride={tuple(y.stride())} "
            f"offset={y.storage_offset()} dtype={y.dtype}"
        )

    out = torch.empty(TOP9_X_SHAPE, device=x.device, dtype=x.dtype)
    top9_forward_kernel[(_mul_top9_TOP9_TILES,)](
        x,
        y,
        out,
        _mul_top9_TOP9_NUMEL,
        BLOCK=_mul_top9_TOP9_BLOCK,
        num_warps=8,
        num_stages=1,
    )
    if (
        tuple(out.stride()) != TOP9_OUTPUT_STRIDE
        or int(out.storage_offset()) != TOP9_OUTPUT_STORAGE_OFFSET
        or not out.is_contiguous()
    ):
        raise RuntimeError(
            "unexpected Top9 output layout: "
            f"stride={tuple(out.stride())} offset={out.storage_offset()} "
            f"contiguous={out.is_contiguous()}"
        )
    return out


_MUL_FORWARDS = {
    1: top1_forward,
    2: top2_forward,
    3: top3_forward,
    4: top4_forward,
    5: top5_forward,
    6: top6_forward,
    7: top7_forward,
    8: top8_forward,
    9: top9_forward,
    10: top10_forward,
    11: top11_forward,
}


def fengwu_mul_forward(selection):
    case, x, y = selection
    return _MUL_FORWARDS[case](x, y)


# Ascend accepts non-power-of-two arange extents used by Top1-5. Other
# Triton backends do not. Preserve exact strided address formulas through
# a power-of-two linear tile; public shape/stride/offset guards are unchanged.
@libentry()
@triton.jit
def mul_portable_layout_kernel(
    X,
    Y,
    O,
    NUMEL,
    D0: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    X0: tl.constexpr,
    X1: tl.constexpr,
    X2: tl.constexpr,
    X3: tl.constexpr,
    Y0: tl.constexpr,
    Y1: tl.constexpr,
    Y2: tl.constexpr,
    Y3: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c0 = i // (D1 * D2 * D3)
    c1 = i // (D2 * D3) % D1
    c2 = i // D3 % D2
    c3 = i % D3
    x = tl.load(X + c0 * X0 + c1 * X1 + c2 * X2 + c3 * X3, mask=i < NUMEL, other=0.0)
    y = tl.load(Y + c0 * Y0 + c1 * Y1 + c2 * Y2 + c3 * Y3, mask=i < NUMEL, other=0.0)
    tl.store(O + i, x * y, mask=i < NUMEL)


def mul_portable_layout_forward(x, y):
    out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    yd = (1,) * (4 - y.ndim) + tuple(y.shape)
    ys = (0,) * (4 - y.ndim) + tuple(y.stride())
    ys = tuple(s if d > 1 else 0 for d, s in zip(yd, ys, strict=False))
    with torch_device_fn.device(x.device):
        mul_portable_layout_kernel[(triton.cdiv(x.numel(), 1024),)](
            x, y, out, x.numel(), *x.shape, *x.stride(), *ys, BLOCK=1024, num_warps=4
        )
    return out


def fengwu_mul_forward(selection):
    case, x, y = selection
    if case <= 5:
        return mul_portable_layout_forward(x, y)
    return _MUL_FORWARDS[case](x, y)


# Locally verified KernelGen block kernels; original personal optimizations above are preserved.
import torch
import triton
import triton.language as tl
from flag_gems.utils import libentry, tl_extra_shim
from flag_gems.runtime import torch_device_fn

kg_erf = tl_extra_shim.erf
kg_exp = tl_extra_shim.exp
kg_pow = tl_extra_shim.pow


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=2, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
    ],
    key=["n_elements"],
)
@triton.jit
def kg_gelu_gelu_kernel_exact(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last")
    x_fp32 = x.to(tl.float32)
    inv_sqrt2 = 0.7071067811865476  # noqa: F841 - retain the qualified Triton body
    result = 0.5 * x_fp32 * (1.0 + kg_erf(x_fp32 * 0.7071067811))
    tl.store(out_ptr + offsets, result, mask=mask)


def kg_gelubw_get_autotune_configs():
    return [
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
    ]


@triton.autotune(configs=kg_gelubw_get_autotune_configs(), key=["n_elements"])
@triton.jit
def kg_gelubw_gelu_backward_none_kernel(
    grad_output_ptr, input_ptr, grad_input_ptr, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offsets = offsets.to(tl.int64)
    mask = offsets < n_elements
    grad_out = tl.load(
        grad_output_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last"
    )
    x = tl.load(input_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last")
    x_fp32 = x.to(tl.float32)
    grad_out_fp32 = grad_out.to(tl.float32)
    scale1: tl.constexpr = 0.7071067811
    scale2: tl.constexpr = 0.3989422803
    dydx = (
        scale2 * x_fp32 * kg_exp(-kg_pow(scale1 * x_fp32, 2)) + 0.5 * kg_erf(scale1 * x_fp32) + 0.5
    )
    grad_input = dydx * grad_out_fp32
    tl.store(grad_input_ptr + offsets, grad_input, mask=mask, eviction_policy="evict_first")


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=2),
    ],
    key=["M", "N"],
)
@triton.jit
def kg_softbw_softmax_backward_kernel_small_n(
    out_ptr, out_grad_ptr, in_grad_ptr, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    m_offsets = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offsets = tl.arange(0, BLOCK_N)
    offsets = m_offsets[:, None] * N + n_offsets
    mask = (m_offsets[:, None] < M) & (n_offsets < N)
    out_tile = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    out_grad_tile = tl.load(out_grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.sum(out_tile * out_grad_tile, axis=1)
    in_grad_tile = out_tile * (out_grad_tile - scale[:, None])
    tl.store(in_grad_ptr + offsets, in_grad_tile, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=3),
    ],
    key=["n_elements"],
)
@triton.jit
def kg_sub_sub_kernel_contiguous(
    x_ptr, y_ptr, out_ptr, alpha, n_elements, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    offsets = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, eviction_policy="evict_last")
    y = tl.load(y_ptr + offsets, mask=mask, eviction_policy="evict_last")
    result = x - y * alpha
    tl.store(out_ptr + offsets, result, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 16384}, num_warps=8, num_stages=4),
    ],
    key=["n_elements"],
)
@triton.jit
def kg_add_add_kernel_contiguous(
    a_ptr, b_ptr, out_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    offsets_i64 = offsets.to(tl.int64)
    a = tl.load(a_ptr + offsets_i64, mask=mask, eviction_policy="evict_last")
    b = tl.load(b_ptr + offsets_i64, mask=mask, eviction_policy="evict_last")
    result = a + b * alpha
    tl.store(out_ptr + offsets_i64, result, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 16384}, num_warps=8, num_stages=3),
    ],
    key=["n_elements"],
)
@triton.jit
def kg_neg_neg_contiguous_kernel(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offs = (pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)).to(tl.int64)
    mask = offs < n_elements
    x = tl.load(in_ptr + offs, mask=mask, other=0.0, eviction_policy="evict_last")
    tl.store(out_ptr + offs, -x, mask=mask)


@triton.jit
def kg_addinplace_add_inplace_compute_kernel(
    a_ptr, b_ptr, tmp_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    offsets = offsets.to(tl.int64)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last")
    b = tl.load(b_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last")
    result = a + b * alpha
    tl.store(tmp_ptr + offsets, result, mask=mask)


@triton.jit
def kg_addinplace_add_inplace_copy_kernel(tmp_ptr, a_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    offsets = offsets.to(tl.int64)
    mask = offsets < n_elements
    val = tl.load(tmp_ptr + offsets, mask=mask, other=0.0, eviction_policy="evict_last")
    tl.store(a_ptr + offsets, val, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 8192}, num_warps=8, num_stages=4),
    ],
    key=["n_elements"],
)
@triton.jit
def kg_stack_copy_kernel_optimized(in_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    offsets = offsets.to(tl.int64)
    mask = offsets < n_elements
    x = tl.load(in_ptr + offsets, mask=mask, eviction_policy="evict_last")
    tl.store(out_ptr + offsets, x, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 256, "BLOCK_K": 32}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 256, "BLOCK_N": 128, "BLOCK_K": 32}, num_warps=8, num_stages=3),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def kg_mm_mm_kernel(
    A,
    B,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + pid % group_size
    pid_n = pid % width // group_size
    ram = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rbn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    A_base = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B_base = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    mask_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M) < M
    mask_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N) < N
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_start = k * BLOCK_K
        rk_cur = k_start + tl.arange(0, BLOCK_K)
        mask_k = rk_cur < K
        a = tl.load(
            A_base, mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_last"
        )
        b = tl.load(
            B_base, mask=mask_k[:, None] & mask_n[None, :], other=0.0, eviction_policy="evict_last"
        )
        acc = tl.dot(a, b, acc=acc, out_dtype=dot_out_dtype, allow_tf32=False)
        A_base += BLOCK_K * stride_ak
        B_base += BLOCK_K * stride_bk
    acc = acc.to(C.dtype.element_ty)
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    C_ptr = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(C_ptr, acc, mask=mask)


def kg_mean_mean_autotune_configs():
    return [
        triton.Config({"BLOCK_K": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_K": 4096}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_K": 8192}, num_warps=16, num_stages=2),
    ]


@triton.autotune(configs=kg_mean_mean_autotune_configs(), key=["K", "N"])
@triton.jit
def kg_mean_mean_dim_non_inner_contiguous_kernel(
    X, Mean, K, N: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_start = pid_k * BLOCK_K
    k = k_start + tl.arange(0, BLOCK_K)
    k_mask = k < K
    base = (pid_m * N * K).to(tl.int64)
    acc = tl.zeros([BLOCK_K], dtype=tl.float32)
    for n in range(0, N):
        offset = base + n * K + k.to(tl.int64)
        value = tl.load(X + offset, mask=k_mask, other=0.0, eviction_policy="evict_last")
        acc += value.to(tl.float32)
    out_offset = (pid_m * K).to(tl.int64) + k.to(tl.int64)
    tl.store(Mean + out_offset, acc / N, mask=k_mask)


def kg_gelu_forward(x):
    out = torch.empty_like(x)
    kg_gelu_gelu_kernel_exact[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)](
        x, out, x.numel()
    )
    return out


def kg_gelu_backward_forward(grad, x):
    out = torch.empty_like(x)
    kg_gelubw_gelu_backward_none_kernel[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)](
        grad, x, out, x.numel()
    )
    return out


def kg_softmax_backward_forward(grad, out, dim, input_dtype):
    n = out.shape[-1]
    m = out.numel() // n
    result = torch.empty_like(out, dtype=input_dtype)
    kg_softbw_softmax_backward_kernel_small_n[lambda meta: (triton.cdiv(m, meta["BLOCK_M"]), 1, 1)](
        out, grad, result, m, n
    )
    return result


def kg_sub_forward(a, b, alpha=1):
    out = torch.empty_like(a)
    kg_sub_sub_kernel_contiguous[lambda meta: (triton.cdiv(a.numel(), meta["BLOCK_SIZE"]),)](
        a, b, out, float(alpha), a.numel()
    )
    return out


def kg_add_forward(a, b, alpha=1):
    out = torch.empty_like(a)
    kg_add_add_kernel_contiguous[lambda meta: (triton.cdiv(a.numel(), meta["BLOCK_SIZE"]),)](
        a, b, out, a.numel(), alpha
    )
    return out


def kg_neg_forward(a):
    out = torch.empty_like(a)
    kg_neg_neg_contiguous_kernel[lambda meta: (triton.cdiv(a.numel(), meta["BLOCK_SIZE"]),)](
        a, out, a.numel()
    )
    return out


def kg_add_inplace_forward(a, b, alpha=1):
    temporary = torch.empty_like(a)
    block = max(2048, triton.next_power_of_2(triton.cdiv(a.numel(), 65535)))
    grid = (triton.cdiv(a.numel(), block),)
    kg_addinplace_add_inplace_compute_kernel[grid](
        a, b, temporary, a.numel(), alpha, BLOCK_SIZE=block
    )
    kg_addinplace_add_inplace_copy_kernel[grid](temporary, a, a.numel(), BLOCK_SIZE=block)
    return a


def kg_stack_forward(tensors):
    out = torch.empty(
        (len(tensors), *tensors[0].shape), device=tensors[0].device, dtype=tensors[0].dtype
    )
    for index, tensor in enumerate(tensors):
        kg_stack_copy_kernel_optimized[
            lambda meta, tensor=tensor: (triton.cdiv(tensor.numel(), meta["BLOCK_SIZE"]),)
        ](tensor, out[index], tensor.numel())
    return out


def kg_mm_forward(a, b):
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    kg_mm_mm_kernel[
        lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
    ](
        a,
        b,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        dot_out_dtype=tl.float32,
        GROUP_M=8,
    )
    return out


def kg_mean_forward(x):
    m, n, h, w = x.shape
    k = h * w
    out = torch.empty((m, h, w), device=x.device, dtype=x.dtype)
    kg_mean_mean_dim_non_inner_contiguous_kernel[lambda meta: (m, triton.cdiv(k, meta["BLOCK_K"]))](
        x, out, k, N=n
    )
    return out


@triton.jit
def kg_addinplace_direct_kernel(a, b, n, alpha: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    off = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(a + off, off < n, other=0)
    y = tl.load(b + off, off < n, other=0)
    tl.store(a + off, x + y * alpha, off < n)


def kg_add_direct_forward(a, b, alpha=1):
    kg_addinplace_direct_kernel[(triton.cdiv(a.numel(), 4096),)](
        a, b, a.numel(), alpha, BLOCK_SIZE=4096, num_warps=4
    )
    return a


def kg_gelu_backward_nofma_forward(grad, x):
    out = torch.empty_like(x)
    kg_gelubw_gelu_backward_none_kernel[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK_SIZE"]),)](
        grad, x, out, x.numel(), enable_fp_fusion=False
    )
    return out


# Launch under the input device without synchronizing or moving tensors.
from functools import wraps as _kg_wraps


def _kg_device_guard(function):
    @_kg_wraps(function)
    def guarded(first, *args, **kwargs):
        tensor = first[0] if isinstance(first, list | tuple) else first
        with torch_device_fn.device(tensor.device):
            return function(first, *args, **kwargs)

    return guarded


for _kg_name in tuple(globals()):
    if _kg_name.startswith("kg_") and _kg_name.endswith("_forward"):
        globals()[_kg_name] = _kg_device_guard(globals()[_kg_name])

# Supplementary locally verified KernelGen entry wrappers.


def kg_extra_addmm_forward(*args, **kwargs):
    from flag_gems.fengwu_kernelgen_extra import _kgx_addmmrun

    return _kgx_addmmrun(*args, **kwargs)


def kg_extra_bmm_forward(*args, **kwargs):
    from flag_gems.fengwu_kernelgen_extra import _kgx_bmmrun

    return _kgx_bmmrun(*args, **kwargs)


# Locally validated deep KernelGen entry wrappers.


def kg_deep_mul_forward(*args, **kwargs):
    from flag_gems.fengwu_kernelgen_deep import _kgx_mulrun

    return _kgx_mulrun(*args, **kwargs)


def kg_deep_copy_forward(*args, **kwargs):
    from flag_gems.fengwu_kernelgen_deep import _kgx_copy_run

    return _kgx_copy_run(*args, **kwargs)
