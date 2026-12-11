# Exact locally admitted deep KernelGen kernels; fixed config, no mutable autotuner.
import torch
import triton
import triton.language as tl


@triton.jit
def _kgx_mul_mul_broadcast_strided_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    batch_size,
    inner_size,
    A_s0,
    A_s1,
    A_s2,
    A_s3,
    B_s0,
    B_s1,
    B_s2,
    D0,
    D1,
    D2,
    BLOCK_N: tl.constexpr,
):
    pid_inner = tl.program_id(0)
    pid_batch = tl.program_id(1)
    base = pid_inner * BLOCK_N
    flat = base + tl.arange(0, BLOCK_N)
    mask = flat < inner_size
    d12 = D1 * D2
    i0 = (flat // d12).to(tl.int64)
    rem = flat - i0 * d12
    i1 = (rem // D2).to(tl.int64)
    i2 = (rem - i1 * D2).to(tl.int64)
    pb = pid_batch.to(tl.int64)
    a_ptrs = A_ptr + pb * A_s0 + i0 * A_s1 + i1 * A_s2 + i2 * A_s3
    a = tl.load(a_ptrs, mask=mask, other=0.0, eviction_policy="evict_last")
    b_ptrs = B_ptr + i0 * B_s0 + i1 * B_s1 + i2 * B_s2
    b = tl.load(b_ptrs, mask=mask, other=0.0, eviction_policy="evict_first")
    flat64 = flat.to(tl.int64)
    c_ptrs = C_ptr + pb * inner_size + flat64
    tl.store(c_ptrs, a * b, mask=mask)


def _kgx_mulrun(A, B):
    assert A.ndim == 4 and B.ndim == 3 and (A.shape[1:] == B.shape)
    N = A.shape[0]
    D0, D1, D2 = B.shape
    inner_size = D0 * D1 * D2
    C = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    _kgx_mul_mul_broadcast_strided_kernel[triton.cdiv(inner_size, 1024), N](
        A,
        B,
        C,
        N,
        inner_size,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        A.stride(3),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        D0,
        D1,
        D2,
        BLOCK_N=1024,
        num_warps=4,
        num_stages=2,
    )
    return C


import torch
import triton
import triton.language as tl


@triton.jit
def _kgx_copy__flat_copy_4d_kernel(
    dst_ptr,
    src_ptr,
    dst_s0: tl.constexpr,
    dst_s1: tl.constexpr,
    dst_s2: tl.constexpr,
    dst_s3: tl.constexpr,
    src_s0,
    src_s1,
    src_s2,
    src_s3,
    d0: tl.constexpr,
    d1: tl.constexpr,
    d2: tl.constexpr,
    d3: tl.constexpr,
    n_rows,
    n_cols,
    BLOCK: tl.constexpr,
    VEC: tl.constexpr,
):
    pid = tl.program_id(0)
    flat_base = pid * BLOCK + tl.arange(0, BLOCK)
    mask = flat_base < n_rows * n_cols
    i3 = flat_base % d3
    tmp0 = flat_base // d3
    i2 = tmp0 % d2
    tmp1 = tmp0 // d2
    i1 = tmp1 % d1
    i0 = tmp1 // d1
    i0_64 = i0.to(tl.int64)
    i1_64 = i1.to(tl.int64)
    i2_64 = i2.to(tl.int64)
    i3_64 = i3.to(tl.int64)
    src_off = i0_64 * src_s0 + i1_64 * src_s1 + i2_64 * src_s2 + i3_64 * src_s3
    dst_off = i0_64 * dst_s0 + i1_64 * dst_s1 + i2_64 * dst_s2 + i3_64 * dst_s3
    val = tl.load(src_ptr + src_off, mask=mask, eviction_policy="evict_last")
    tl.store(dst_ptr + dst_off, val, mask=mask)


@triton.jit
def _kgx_copy__transpose_copy_3d_kernel(
    dst_ptr,
    src_ptr,
    dst_s0,
    dst_s1,
    dst_s2,
    src_s0,
    src_s1,
    src_s2,
    d0,
    d1,
    d2,
    n_rows,
    n_cols,
    TILE: tl.constexpr,
):
    row_pid = tl.program_id(0)
    col_pid = tl.program_id(1)
    bat_pid = tl.program_id(2)
    row_base = row_pid * TILE
    col_base = col_pid * TILE
    row_offs = row_base + tl.arange(0, TILE)
    col_offs = col_base + tl.arange(0, TILE)
    row_mask = row_offs < d1
    col_mask = col_offs < d2
    row_offs_64 = row_offs.to(tl.int64)
    col_offs_64 = col_offs.to(tl.int64)
    bat_64 = bat_pid.to(tl.int64)
    src_off = bat_64 * src_s0 + row_offs_64[:, None] * src_s1 + col_offs_64[None, :] * src_s2
    mask2d = row_mask[:, None] & col_mask[None, :]
    val = tl.load(src_ptr + src_off, mask=mask2d, other=0.0, eviction_policy="evict_last")
    dst_off = bat_64 * dst_s0 + row_offs_64[:, None] * dst_s1 + col_offs_64[None, :] * dst_s2
    tl.store(dst_ptr + dst_off, val, mask=mask2d)


def _kgx_copy_run(dst, src, non_blocking=False):
    if dst.ndim == src.ndim == 3:
        assert dst.shape == src.shape
        d0, d1, d2 = dst.shape
        _kgx_copy__transpose_copy_3d_kernel[triton.cdiv(d1, 16), triton.cdiv(d2, 16), d0](
            dst,
            src,
            *dst.stride(),
            *src.stride(),
            d0,
            d1,
            d2,
            d1,
            d2,
            TILE=16,
            num_warps=4,
            num_stages=2,
        )
        return dst
    assert dst.ndim == src.ndim == 4 and dst.shape == src.shape
    d0, d1, d2, d3 = dst.shape
    _kgx_copy__flat_copy_4d_kernel[triton.cdiv(dst.numel(), 512),](
        dst,
        src,
        *dst.stride(),
        *src.stride(),
        d0,
        d1,
        d2,
        d3,
        d0 * d1 * d2,
        d3,
        BLOCK=512,
        VEC=4,
        num_warps=4,
        num_stages=2,
    )
    return dst
