# KernelGen supplementary candidates; backend-local validated contracts only.
"""Standalone Triton addmm:  out = beta * bias + alpha * (mat1 @ mat2)

Requirements honoured:
  * exact public entry point  run(bias, mat1, mat2, *, beta=1, alpha=1)
  * input strides / storage semantics / broadcasting / alpha / beta preserved
  * stride-aware tile loads (no forced .contiguous() on inputs)
  * fp32 accumulation, tl.dot(..., allow_tf32=False) -> no TF32 approximation
  * fp32 inputs are never down-cast to fp16/bf16
  * no torch/native matmul fallback, no CPU compute, no monkey patching
  * only three tuning configs
"""

import torch
import triton
import triton.language as tl

_kgx_addmm_MAX_BLOCK_K = 64
_kgx_addmm_INT32_MAX = 2**31 - 1


@triton.autotune(
    configs=[
        triton.Config(
            {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BLOCK_M": 128, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=2
        ),
        triton.Config(
            {"BLOCK_M": 32, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4, num_stages=2
        ),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _kgx_addmm_addmm_kernel(
    a_ptr,
    b_ptr,
    bias_ptr,
    c_ptr,
    alpha,
    beta,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_im,
    stride_in,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_K: tl.constexpr,
    BIAS_MODE: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + pid % num_pid_in_group % group_size_m
    pid_n = pid % num_pid_in_group // group_size_m
    ram = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rbn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    if USE_INT64:
        ram = ram.to(tl.int64)
        rbn = rbn.to(tl.int64)
        rk = rk.to(tl.int64)
    a_ptrs = a_ptr + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    b_ptrs = b_ptr + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    a_mask = (ram < M)[:, None]
    b_mask = (rbn < N)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs, mask=a_mask, other=0.0, eviction_policy="evict_first")
            b = tl.load(b_ptrs, mask=b_mask, other=0.0, eviction_policy="evict_last")
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(
                a_ptrs,
                mask=a_mask & (rk < k_rem)[None, :],
                other=0.0,
                eviction_policy="evict_first",
            )
            b = tl.load(
                b_ptrs, mask=(rk < k_rem)[:, None] & b_mask, other=0.0, eviction_policy="evict_last"
            )
        acc = tl.dot(a, b, acc=acc, allow_tf32=False, out_dtype=tl.float32)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + (ram[:, None] * stride_cm + rbn[None, :] * stride_cn)
    c_mask = (ram < M)[:, None] & (rbn < N)[None, :]
    if BIAS_MODE == 0:
        bias_val = tl.load(bias_ptr).to(tl.float32)
        acc = acc * alpha + bias_val * beta
    elif BIAS_MODE == 1:
        bank = tl.load(bias_ptr + rbn * stride_in, mask=rbn < N, other=0.0).to(tl.float32)
        acc = acc * alpha + bank[None, :] * beta
    elif BIAS_MODE == 2:
        bam = tl.load(bias_ptr + ram * stride_im, mask=ram < M, other=0.0).to(tl.float32)
        acc = acc * alpha + bam[:, None] * beta
    else:
        bias_ptrs = bias_ptr + (ram[:, None] * stride_im + rbn[None, :] * stride_in)
        bias_val = tl.load(bias_ptrs, mask=c_mask, other=0.0).to(tl.float32)
        acc = acc * alpha + bias_val * beta
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)


def _kgx_addmm_bias_mode(bias_expanded):
    """Classify the (already broadcast) bias by its effective strides."""
    s_m = bias_expanded.stride(0)
    s_n = bias_expanded.stride(1)
    if s_m == 0 and s_n == 0:
        return (0, s_m, s_n)
    if s_m == 0:
        return (1, s_m, s_n)
    if s_n == 0:
        return (2, s_m, s_n)
    return (3, s_m, s_n)


def _kgx_addmm_needs_int64(mat1, mat2, bias_expanded, out):
    def bound(t):
        s0, s1 = (t.stride(0), t.stride(1))
        return (t.shape[0] - 1) * abs(s0) + (t.shape[1] - 1) * abs(s1)

    return max(bound(mat1), bound(mat2), bound(bias_expanded), bound(out)) >= _kgx_addmm_INT32_MAX


def _kgx_addmmrun(bias, mat1, mat2, *, beta=1, alpha=1):
    """Standalone entry: out = beta * bias + alpha * (mat1 @ mat2)."""
    if mat1.dim() != 2 or mat2.dim() != 2:
        raise RuntimeError("addmm expects 2-D mat1 and mat2")
    M, K = mat1.shape
    K2, N = mat2.shape
    if K != K2:
        raise RuntimeError(
            f"Incompatible dimensions: mat1 is {tuple(mat1.shape)}, mat2 is {tuple(mat2.shape)}"
        )
    if mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"mat1 and mat2 must have the same dtype, but got {mat1.dtype} and {mat2.dtype}"
        )
    if mat1.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise NotImplementedError(f"addmm Triton kernel supports fp32/fp16/bf16, got {mat1.dtype}")
    out = torch.empty((M, N), device=mat1.device, dtype=mat1.dtype)
    if M == 0 or N == 0:
        return out
    bias_e = torch.broadcast_to(bias, (M, N))
    mode, stride_im, stride_in = _kgx_addmm_bias_mode(bias_e)
    use_int64 = _kgx_addmm_needs_int64(mat1, mat2, bias_e, out)
    alpha_f = float(alpha)
    beta_f = float(beta)
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),)
    kwargs = {
        "stride_am": mat1.stride(0),
        "stride_ak": mat1.stride(1),
        "stride_bk": mat2.stride(0),
        "stride_bn": mat2.stride(1),
        "stride_im": stride_im,
        "stride_in": stride_in,
        "stride_cm": out.stride(0),
        "stride_cn": out.stride(1),
        "EVEN_K": K % _kgx_addmm_MAX_BLOCK_K == 0,
        "BIAS_MODE": mode,
        "USE_INT64": use_int64,
    }
    if mat1.is_cuda:
        with torch.cuda.device(mat1.device):
            _kgx_addmm_addmm_kernel[grid](
                mat1, mat2, bias_e, out, alpha_f, beta_f, M, N, K, **kwargs
            )
    else:
        _kgx_addmm_addmm_kernel[grid](mat1, mat2, bias_e, out, alpha_f, beta_f, M, N, K, **kwargs)
    return out


_kgx_addmmaddmm = _kgx_addmmrun

"""Local batch extension of the validated KernelGen addmm tile, not a fresh service result."""
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BM": 64, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2),
        triton.Config({"BM": 128, "BN": 32, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2),
        triton.Config({"BM": 32, "BN": 64, "BK": 32, "GROUP": 8}, num_warps=4, num_stages=2),
    ],
    key=["M", "N", "K", "sab", "sam", "sak", "sbb", "sbk", "sbn"],
)
@triton.jit
def _kgx_bmmbatch_tile(
    A,
    B,
    C,
    M,
    N,
    K,
    sab,
    sam,
    sak,
    sbb,
    sbk,
    sbn,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group = pid // (GROUP * nn)
    first = group * GROUP
    gs = tl.minimum(nm - first, GROUP)
    pm = first + pid % (GROUP * nn) % gs
    pn = pid % (GROUP * nn) // gs
    rows = pm * BM + tl.arange(0, BM)
    cols = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    ap = A + batch.to(tl.int64) * sab + rows[:, None].to(tl.int64) * sam + kk[None, :] * sak
    bp = B + batch.to(tl.int64) * sbb + kk[:, None] * sbk + cols[None, :].to(tl.int64) * sbn
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(tl.cdiv(K, BK)):
        av = tl.load(ap, mask=(rows[:, None] < M) & (kk[None, :] + i * BK < K), other=0.0)
        bv = tl.load(bp, mask=(kk[:, None] + i * BK < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(av, bv, acc=acc, allow_tf32=False)
        ap += BK * sak
        bp += BK * sbk
    out = C + batch.to(tl.int64) * M * N + rows[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


def _kgx_bmmrun(A, B):
    assert A.ndim == B.ndim == 3 and A.shape[0] == B.shape[0] and (A.shape[2] == B.shape[1])
    assert A.dtype == B.dtype == torch.float32 and A.device == B.device
    batch, M, K = A.shape
    N = B.shape[2]
    out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    if not batch or not M or (not N):
        return out
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]), batch)
    with getattr(torch, A.device.type).device(A.device):
        _kgx_bmmbatch_tile[grid](A, B, out, M, N, K, *A.stride(), *B.stride())
    return out
