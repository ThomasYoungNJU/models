# Exact locally admitted deep KernelGen kernels; fixed config, no mutable autotuner.
import torch
import triton
import triton.language as tl


@triton.jit
def _kgx_addmm_addmm_kernel(
    bias_ptr,
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    beta,
    alpha,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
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
    offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K).to(tl.int64)
    mask_m = offs_m < M
    mask_n = offs_n < N
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_start in range(0, tl.cdiv(K, BLOCK_K)):
        k_rem = K - k_start * BLOCK_K
        mask_k = offs_k < k_rem
        a_tile = tl.load(
            a_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0, eviction_policy="evict_first"
        )
        b_tile = tl.load(
            b_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0, eviction_policy="evict_first"
        )
        acc = tl.dot(a_tile, b_tile, acc=acc, allow_tf32=False)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    bias = tl.load(
        bias_ptr + offs_n * stride_bias, mask=mask_n, other=0.0, eviction_policy="evict_last"
    )
    acc = alpha * acc + beta * bias[None, :]
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])


def _kgx_addmmrun(bias, A, B, *, alpha=1, beta=1):
    M, K = A.shape
    N = B.shape[1]
    BN, stages = (64, 4) if N == 384 else (128, 3)
    out = torch.empty((M, N), device=A.device, dtype=A.dtype)
    _kgx_addmm_addmm_kernel[triton.cdiv(M, 128) * triton.cdiv(N, BN),](
        bias,
        A,
        B,
        out,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        B.stride(0),
        B.stride(1),
        out.stride(0),
        out.stride(1),
        bias.stride(0),
        float(beta),
        float(alpha),
        BLOCK_M=128,
        BLOCK_N=BN,
        BLOCK_K=32,
        GROUP_M=8,
        num_warps=4,
        num_stages=stages,
    )
    return out
