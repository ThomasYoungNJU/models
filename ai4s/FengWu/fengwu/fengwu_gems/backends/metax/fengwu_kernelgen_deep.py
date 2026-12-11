# Exact locally admitted deep KernelGen kernels; fixed config, no mutable autotuner.
import torch
import triton
import triton.language as tl


@triton.jit
def _kgx_add__add_bcast_CW_kernel(
    A_ptr,
    B_ptr,
    C,
    H,
    W,
    stride_A_c,
    stride_A_h,
    stride_A_w,
    stride_B_c,
    alpha,
    BLOCK_C: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid_w = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_c = tl.program_id(2)
    w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    w_mask = w_offs < W
    c_mask = c_offs < C
    off_A = (
        (pid_h * stride_A_h).to(tl.int64)
        + (c_offs[:, None] * stride_A_c).to(tl.int64)
        + (w_offs[None, :] * stride_A_w).to(tl.int64)
    )
    mask2d = c_mask[:, None] & w_mask[None, :]
    a = tl.load(A_ptr + off_A, mask=mask2d, other=0.0, eviction_policy="evict_last")
    off_B = (c_offs * stride_B_c).to(tl.int64)
    b = tl.load(B_ptr + off_B, mask=c_mask, other=0.0, eviction_policy="evict_first")
    result = a + alpha * b[:, None]
    tl.store(A_ptr + off_A, result, mask=mask2d)


def _kgx_add_run(A, B, *, alpha=1):
    assert tuple(A.shape) in ((1, 26, 721, 1440), (1, 8, 721, 1440))
    C, H, W = A.shape[1:]
    BC, BW = (32, 64) if C == 26 else (16, 128)
    _kgx_add__add_bcast_CW_kernel[triton.cdiv(W, BW), H, triton.cdiv(C, BC)](
        A,
        B,
        C,
        H,
        W,
        A.stride(1),
        A.stride(2),
        A.stride(3),
        B.stride(1),
        float(alpha),
        BLOCK_C=BC,
        BLOCK_W=BW,
        num_warps=4,
        num_stages=2,
    )
    return A


import torch
import triton
import triton.language as tl


@triton.jit
def _kgx_cat_cat_kernel_lastdim(
    out_ptr,
    in0_ptr,
    in1_ptr,
    in2_ptr,
    in3_ptr,
    in4_ptr,
    in5_ptr,
    in6_ptr,
    in7_ptr,
    csz0,
    csz1,
    csz2,
    csz3,
    csz4,
    csz5,
    csz6,
    csz7,
    cpfx0,
    cpfx1,
    cpfx2,
    cpfx3,
    cpfx4,
    cpfx5,
    cpfx6,
    cpfx7,
    in0_row_stride,
    in1_row_stride,
    in2_row_stride,
    in3_row_stride,
    in4_row_stride,
    in5_row_stride,
    in6_row_stride,
    in7_row_stride,
    in0_last_stride,
    in1_last_stride,
    in2_last_stride,
    in3_last_stride,
    in4_last_stride,
    in5_last_stride,
    in6_last_stride,
    in7_last_stride,
    out_last_dim,
    out_row_stride,
    n_rows,
    n_tensors,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col_out = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_row = row < n_rows
    mask_col = col_out < out_last_dim
    mask = mask_row & mask_col
    in_idx = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
    in_idx = tl.where((n_tensors > 1) & (col_out >= cpfx1), 1, in_idx)
    in_idx = tl.where((n_tensors > 2) & (col_out >= cpfx2), 2, in_idx)
    in_idx = tl.where((n_tensors > 3) & (col_out >= cpfx3), 3, in_idx)
    in_idx = tl.where((n_tensors > 4) & (col_out >= cpfx4), 4, in_idx)
    in_idx = tl.where((n_tensors > 5) & (col_out >= cpfx5), 5, in_idx)
    in_idx = tl.where((n_tensors > 6) & (col_out >= cpfx6), 6, in_idx)
    in_idx = tl.where((n_tensors > 7) & (col_out >= cpfx7), 7, in_idx)
    pfx = tl.where(
        in_idx == 0,
        cpfx0,
        tl.where(
            in_idx == 1,
            cpfx1,
            tl.where(
                in_idx == 2,
                cpfx2,
                tl.where(
                    in_idx == 3,
                    cpfx3,
                    tl.where(
                        in_idx == 4,
                        cpfx4,
                        tl.where(in_idx == 5, cpfx5, tl.where(in_idx == 6, cpfx6, cpfx7)),
                    ),
                ),
            ),
        ),
    )
    local_col = col_out - pfx
    rs = tl.where(
        in_idx == 0,
        in0_row_stride,
        tl.where(
            in_idx == 1,
            in1_row_stride,
            tl.where(
                in_idx == 2,
                in2_row_stride,
                tl.where(
                    in_idx == 3,
                    in3_row_stride,
                    tl.where(
                        in_idx == 4,
                        in4_row_stride,
                        tl.where(
                            in_idx == 5,
                            in5_row_stride,
                            tl.where(in_idx == 6, in6_row_stride, in7_row_stride),
                        ),
                    ),
                ),
            ),
        ),
    )
    ls = tl.where(
        in_idx == 0,
        in0_last_stride,
        tl.where(
            in_idx == 1,
            in1_last_stride,
            tl.where(
                in_idx == 2,
                in2_last_stride,
                tl.where(
                    in_idx == 3,
                    in3_last_stride,
                    tl.where(
                        in_idx == 4,
                        in4_last_stride,
                        tl.where(
                            in_idx == 5,
                            in5_last_stride,
                            tl.where(in_idx == 6, in6_last_stride, in7_last_stride),
                        ),
                    ),
                ),
            ),
        ),
    )
    src_off = row.to(tl.int64) * rs + local_col.to(tl.int64) * ls
    offs_out = row.to(tl.int64) * out_row_stride + col_out.to(tl.int64)
    m0 = mask & (in_idx == 0)
    m1 = mask & (in_idx == 1)
    m2 = mask & (in_idx == 2)
    m3 = mask & (in_idx == 3)
    m4 = mask & (in_idx == 4)
    m5 = mask & (in_idx == 5)
    m6 = mask & (in_idx == 6)
    m7 = mask & (in_idx == 7)
    val = tl.load(in0_ptr + src_off, mask=m0, other=0.0, eviction_policy="evict_last")
    val = tl.where(
        m1, tl.load(in1_ptr + src_off, mask=m1, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m2, tl.load(in2_ptr + src_off, mask=m2, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m3, tl.load(in3_ptr + src_off, mask=m3, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m4, tl.load(in4_ptr + src_off, mask=m4, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m5, tl.load(in5_ptr + src_off, mask=m5, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m6, tl.load(in6_ptr + src_off, mask=m6, other=0.0, eviction_policy="evict_last"), val
    )
    val = tl.where(
        m7, tl.load(in7_ptr + src_off, mask=m7, other=0.0, eviction_policy="evict_last"), val
    )
    tl.store(out_ptr + offs_out, val, mask=mask, eviction_policy="evict_last")


def _kgx_catrun(tensors, dim=0):
    assert len(tensors) == 4 and dim in (-1, 3)
    assert all(
        tuple(t.shape) == (5400, 6, 12, 8) and tuple(t.stride()) == (576, 96, 8, 1) for t in tensors
    )
    out = torch.empty((5400, 6, 12, 32), dtype=tensors[0].dtype, device=tensors[0].device)
    t0, t1, t2, t3 = tensors
    rows = 5400 * 6 * 12
    _kgx_cat_cat_kernel_lastdim[rows, 1](
        out,
        t0,
        t1,
        t2,
        t3,
        t0,
        t0,
        t0,
        t0,
        8,
        8,
        8,
        8,
        0,
        0,
        0,
        0,
        0,
        8,
        16,
        24,
        32,
        32,
        32,
        32,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        8,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        32,
        32,
        rows,
        4,
        BLOCK_SIZE=256,
        num_warps=4,
        num_stages=2,
    )
    return out
