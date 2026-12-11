"""TF32-RNE emulation with per-tile power-of-two packing and IEEE guard.

Not native TF32 instructions. Original tensors, accumulation, output stay FP32.
Prepacking and exact-representability checks run once, not for every reuse.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _rne_tf32(x):
    u = x.to(tl.uint32, bitcast=True)
    return tl.where(
        (u & 0x7F800000) == 0x7F800000,
        x,
        ((u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000).to(tl.float32, bitcast=True),
    )


@triton.jit
def _pack(
    X,
    H,
    S,
    R: tl.constexpr,
    C: tl.constexpr,
    sb: tl.constexpr,
    sr: tl.constexpr,
    sc: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pr = tl.program_id(0)
    pc = tl.program_id(1)
    pb = tl.program_id(2)
    r = pr * BR + tl.arange(0, BR)
    c = pc * BC + tl.arange(0, BC)
    x = tl.load(
        X + pb * sb + r[:, None] * sr + c[None, :] * sc,
        (r[:, None] < R) & (c[None, :] < C),
        other=0.0,
    )
    q = _rne_tf32(x)
    mx = tl.max(tl.max(tl.abs(q), 0), 0)
    shift = tl.minimum(60.0, tl.maximum(-60.0, 14.0 - tl.floor(tl.log2(tl.maximum(mx, 1.0e-36)))))
    scale = tl.exp2(shift)
    sq = q * scale
    h = sq.to(tl.float16)
    bad = (h.to(tl.float32) != sq) | (tl.abs(sq) > 65504.0)
    invalid = tl.sum(tl.sum(bad.to(tl.int32), 0), 0)
    tl.store(H + pb * R * C + r[:, None] * C + c[None, :], h, (r[:, None] < R) & (c[None, :] < C))
    tl.store(
        S + pb * tl.cdiv(R, BR) * tl.cdiv(C, BC) + pr * tl.cdiv(C, BC) + pc,
        tl.where(invalid > 0, -1.0, tl.exp2(-shift)),
    )


@triton.jit
def _packed_kernel(
    A,
    B,
    AH,
    BH,
    SA,
    SB,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    sab: tl.constexpr,
    sam: tl.constexpr,
    sak: tl.constexpr,
    sbb: tl.constexpr,
    sbk: tl.constexpr,
    sbn: tl.constexpr,
    sim: tl.constexpr,
    sin: tl.constexpr,
    scb: tl.constexpr,
    scm: tl.constexpr,
    scn: tl.constexpr,
    BIAS: tl.constexpr,
    ALPHA: tl.constexpr,
    BETA: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pb = tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    mt = tl.cdiv(M, BM)
    nt = tl.cdiv(N, BN)
    kt = tl.cdiv(K, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(kt):
        sa = tl.load(SA + pb * mt * kt + pm * kt + i)
        sb = tl.load(SB + pb * kt * nt + i * nt + pn)
        if (sa > 0.0) & (sb > 0.0):
            ha = tl.load(
                AH + pb * M * K + m[:, None] * K + (i * BK + kk[None, :]),
                (m[:, None] < M) & (i * BK + kk[None, :] < K),
                other=0.0,
            )
            hb = tl.load(
                BH + pb * K * N + (i * BK + kk[:, None]) * N + n[None, :],
                (i * BK + kk[:, None] < K) & (n[None, :] < N),
                other=0.0,
            )
            part = tl.dot(ha, hb, allow_tf32=False)
            acc += (part * sa) * sb
        else:
            fa = tl.load(
                A + pb * sab + m[:, None] * sam + (i * BK + kk[None, :]) * sak,
                (m[:, None] < M) & (i * BK + kk[None, :] < K),
                other=0.0,
            )
            fb = tl.load(
                B + pb * sbb + (i * BK + kk[:, None]) * sbk + n[None, :] * sbn,
                (i * BK + kk[:, None] < K) & (n[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(fa, fb, acc=acc, allow_tf32=False)
    if BIAS:
        acc = ALPHA * acc + BETA * tl.load(
            Bias + m[:, None] * sim + n[None, :] * sin,
            (m[:, None] < M) & (n[None, :] < N),
            other=0.0,
        )
    tl.store(
        C + pb * scb + m[:, None] * scm + n[None, :] * scn, acc, (m[:, None] < M) & (n[None, :] < N)
    )


def _run(a, b, bias=None, alpha=1, beta=1, tile=(64, 128, 32, 4)):
    assert a.dtype == b.dtype == torch.float32 and a.device == b.device and a.device.type == "cuda"
    batch = a.shape[0] if a.ndim == 3 else 1
    M, K = a.shape[-2:]
    assert b.shape[-2] == K
    N = b.shape[-1]
    bm, bn, bk, w = tile
    ah = torch.empty((batch, M, K), dtype=torch.float16, device=a.device)
    bh = torch.empty((batch, K, N), dtype=torch.float16, device=a.device)
    sa = torch.empty(
        (batch, triton.cdiv(M, bm), triton.cdiv(K, bk)), dtype=torch.float32, device=a.device
    )
    sb = torch.empty(
        (batch, triton.cdiv(K, bk), triton.cdiv(N, bn)), dtype=torch.float32, device=a.device
    )
    ast = (0, *a.stride()) if a.ndim == 2 else a.stride()
    bst = (0, *b.stride()) if b.ndim == 2 else b.stride()
    _pack[(triton.cdiv(M, bm), triton.cdiv(K, bk), batch)](
        a, ah, sa, M, K, *ast, BR=bm, BC=bk, num_warps=4
    )
    _pack[(triton.cdiv(K, bk), triton.cdiv(N, bn), batch)](
        b, bh, sb, K, N, *bst, BR=bk, BC=bn, num_warps=4
    )
    shape = (batch, M, N) if a.ndim == 3 else (M, N)
    out = torch.empty(shape, dtype=torch.float32, device=a.device)
    ost = (0, *out.stride()) if a.ndim == 2 else out.stride()
    bi = out if bias is None else bias.broadcast_to((M, N))
    bis = (0, 0) if bias is None else bi.stride()
    _packed_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn), batch)](
        a,
        b,
        ah,
        bh,
        sa,
        sb,
        bi,
        out,
        M,
        N,
        K,
        *ast,
        *bst,
        *bis,
        *ost,
        bias is not None,
        alpha,
        beta,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=w,
        num_stages=2,
    )
    return out


def addmm(bias, a, b, *, alpha=1, beta=1, mode=1, tile=(64, 128, 32, 4)):
    return _run(a, b, bias, alpha, beta, tile)


def bmm(a, b, *, mode=1, tile=(64, 64, 32, 4)):
    return _run(a, b, None, 1, 0, tile)
