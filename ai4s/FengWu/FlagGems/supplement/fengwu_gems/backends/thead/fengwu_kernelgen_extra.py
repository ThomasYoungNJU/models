# KernelGen supplementary candidates; backend-local validated contracts only.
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
