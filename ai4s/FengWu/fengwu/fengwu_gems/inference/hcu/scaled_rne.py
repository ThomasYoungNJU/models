"""Research-only guarded TF32-RNE packing with one scale per batch operand.

Compared with the existing per-tile emulation, hoist scale application and
range predicates out of the reduction loop. Invalid transport falls back to
IEEE for the entire batch; original FP32 operands remain available. No native
TF32 claim, no FP16 public model, no precision-gate weakening.
"""

import collections

import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CACHE = {}
STATIC_POINTERS = set()


@triton.jit
def checked_product(
    AH,
    BH,
    SA,
    SB,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    RESCALE_MUL: tl.constexpr,
):
    # Only entered after the per-invocation exact-transport checks complete.
    # Group M tiles so both activation and weight tiles can reuse the small L2.
    pid = tl.program_id(0)
    pb = tl.program_id(1)
    nm = tl.cdiv(M, BM)
    nn = tl.cdiv(N, BN)
    group = pid // (GM * nn)
    first = group * GM
    size = tl.minimum(nm - first, GM)
    local = pid % (GM * nn)
    pm = first + (local % size)
    pn = local // size
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for j in range(tl.cdiv(K, BK)):
        kk = j * BK + k
        a = tl.load(
            AH + pb * M * K + m[:, None] * K + kk[None, :],
            (m[:, None] < M) & (kk[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            BH + pb * K * N + kk[:, None] * N + n[None, :],
            (kk[:, None] < K) & (n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc=acc, allow_tf32=False)
    if RESCALE_MUL:
        # SA/SB are positive normal exact powers of two, with exponents [-60,60].
        # Flipping their exponent produces the exact FP32 reciprocal. Preserve two
        # separately rounded rescalings, not a reassociated combined product.
        ia = (0x7F000000 - tl.load(SA + pb).to(tl.uint32, bitcast=True)).to(
            tl.float32, bitcast=True
        )
        ib = (0x7F000000 - tl.load(SB + pb).to(tl.uint32, bitcast=True)).to(
            tl.float32, bitcast=True
        )
        acc = (acc * ia) * ib
    else:
        acc = (acc / tl.load(SA + pb)) / tl.load(SB + pb)
    if BIAS:
        acc = acc + tl.load(Bias + n, n < N, other=0.0)[None, :]
    tl.store(C + pb * M * N + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def rne(x):
    u = x.to(tl.uint32, bitcast=True)
    return tl.where(
        (u & 0x7F800000) == 0x7F800000,
        x,
        ((u + 0xFFF + ((u >> 13) & 1)) & 0xFFFFE000).to(tl.float32, bitcast=True),
    )


@triton.jit
def maxima(
    X,
    T,
    R: tl.constexpr,
    C: tl.constexpr,
    SB: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    TILE: tl.constexpr,
):
    p = tl.program_id(0)
    b = tl.program_id(1)
    i = p * TILE + tl.arange(0, TILE)
    x = tl.load(X + b * SB + (i // C) * SR + (i % C) * SC, i < R * C, other=0.0)
    tl.store(T + b * tl.cdiv(R * C, TILE) + p, tl.max(tl.abs(x), 0))


@triton.jit
def scales(T, S, F, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    mx = tl.max(tl.load(T + b * COUNT + i, i < COUNT, other=0.0), 0)
    shift = tl.minimum(60.0, tl.maximum(-60.0, 14.0 - tl.floor(tl.log2(tl.maximum(mx, 1.0e-36)))))
    tl.store(S + b, tl.exp2(shift))
    tl.store(F + b, 0)


@triton.jit
def packing(
    X,
    H,
    S,
    F,
    R: tl.constexpr,
    C: tl.constexpr,
    SB: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    TILE: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < R * C
    x = tl.load(X + b * SB + (i // C) * SR + (i % C) * SC, valid, other=0.0)
    q = rne(x)
    scale = tl.load(S + b)
    sq = q * scale
    h = sq.to(tl.float16)
    bad = valid & ((h.to(tl.float32) != sq) | (tl.abs(sq) > 65504.0))
    if tl.max(bad.to(tl.int32), 0) > 0:
        tl.atomic_or(F + b, 1)
    tl.store(H + b * R * C + i, h, valid)


@triton.jit
def product(
    A,
    B,
    AH,
    BH,
    SA,
    SB,
    FA,
    FB,
    Bias,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AB: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BB: tl.constexpr,
    BKS: tl.constexpr,
    BNS: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    pb = tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    if (tl.load(FA + pb) == 0) & (tl.load(FB + pb) == 0):
        for j in range(tl.cdiv(K, BK)):
            kk = j * BK + k
            a = tl.load(
                AH + pb * M * K + m[:, None] * K + kk[None, :],
                (m[:, None] < M) & (kk[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                BH + pb * K * N + kk[:, None] * N + n[None, :],
                (kk[:, None] < K) & (n[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, allow_tf32=False)
        acc = (acc / tl.load(SA + pb)) / tl.load(SB + pb)
    else:
        for j in range(tl.cdiv(K, BK)):
            kk = j * BK + k
            a = tl.load(
                A + pb * AB + m[:, None] * AM + kk[None, :] * AK,
                (m[:, None] < M) & (kk[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                B + pb * BB + kk[:, None] * BKS + n[None, :] * BNS,
                (kk[:, None] < K) & (n[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a, b, acc=acc, allow_tf32=False)
    if BIAS:
        acc = acc + tl.load(Bias + n, n < N, other=0.0)[None, :]
    tl.store(C + pb * M * N + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def pack(x, cache=False):
    batch = x.shape[0] if x.ndim == 3 else 1
    r, c = x.shape[-2:]
    strides = (0, *x.stride()) if x.ndim == 2 else x.stride()
    try:
        key = (x.data_ptr(), x._version, tuple(x.shape), tuple(x.stride())) if cache else None
    except RuntimeError:
        # Inference tensors may have no version counter. Do not invent a version or
        # cache such storage; preserving correctness takes priority over reuse.
        key = None
        cache = False
    if key in CACHE:
        HITS["static_pack_reuse"] += 1
        return CACHE[key][1]
    count = triton.cdiv(r * c, 8192)
    tmp = torch.empty((batch, count), dtype=torch.float32, device=x.device)
    scale = torch.empty((batch,), dtype=torch.float32, device=x.device)
    flag = torch.empty((batch,), dtype=torch.int32, device=x.device)
    half = torch.empty((batch, r, c), dtype=torch.float16, device=x.device)
    maxima[(count, batch)](x, tmp, r, c, *strides, 8192, num_warps=4)
    scales[(batch,)](tmp, scale, flag, count, triton.next_power_of_2(count), num_warps=4)
    packing[(triton.cdiv(r * c, 2048), batch)](
        x, half, scale, flag, r, c, *strides, 2048, num_warps=4, enable_fp_fusion=False
    )
    value = (half, scale, flag)
    if cache:
        CACHE[key] = (x, value)
    return value


def run(a, b, bias=None, tile=(64, 128, 64, 4), metadata=False):
    assert a.dtype == b.dtype == torch.float32 and a.device == b.device and a.device.type == "cuda"
    assert not torch.is_grad_enabled() and a.ndim == b.ndim and a.ndim in (2, 3)
    if bias is not None:
        assert (
            bias.device == a.device
            and bias.dtype == a.dtype
            and tuple(bias.shape) == (b.shape[-1],)
            and bias.stride() == (1,)
        )
    batch = a.shape[0] if a.ndim == 3 else 1
    m, k = a.shape[-2:]
    assert b.shape[-2] == k
    n = b.shape[-1]
    assert a.ndim == 2 or b.shape[0] == batch
    ah, sa, fa = pack(a)
    bh, sb, fb = pack(b, cache=b.data_ptr() in STATIC_POINTERS)
    out = torch.empty((*a.shape[:-1], n), device=a.device, dtype=a.dtype)
    ast = (0, *a.stride()) if a.ndim == 2 else a.stride()
    bst = (0, *b.stride()) if b.ndim == 2 else b.stride()
    bm, bn, bk, w = tile
    kernel = product[(triton.cdiv(m, bm), triton.cdiv(n, bn), batch)](
        a,
        b,
        ah,
        bh,
        sa,
        sb,
        fa,
        fb,
        out if bias is None else bias,
        out,
        m,
        n,
        k,
        *ast,
        *bst,
        bias is not None,
        bm,
        bn,
        bk,
        num_warps=w,
        num_stages=2,
        enable_fp_fusion=False,
    )
    HITS["product_success"] += 1
    return (out, kernel, fa, fb) if metadata else out


def run_checked(
    a, b, bias=None, tile=(64, 64, 64, 4), metadata=False, fallback=None, rescale_mul=False
):
    """Isolate fast/IEEE resources, counting the host flag checks in every call.

    Do not omit the synchronization/scalar D2H from measured invocation time.
    Current component harness compares the entire call, packing and checks.
    """
    assert (
        not torch.is_grad_enabled()
        and a.dtype == b.dtype == torch.float32
        and a.device == b.device
        and a.device.type == "cuda"
    )
    assert a.ndim == b.ndim and a.ndim in (2, 3) and a.shape[-1] == b.shape[-2]
    batch = a.shape[0] if a.ndim == 3 else 1
    m, k = a.shape[-2:]
    n = b.shape[-1]
    if bias is not None:
        assert (
            bias.device == a.device
            and bias.dtype == a.dtype
            and tuple(bias.shape) == (n,)
            and bias.stride() == (1,)
        )
    ah, sa, fa = pack(a)
    bh, sb, fb = pack(b, cache=b.data_ptr() in STATIC_POINTERS)
    safe = not bool(fa.cpu().numpy().any()) and not bool(fb.cpu().numpy().any())
    if not safe:
        HITS["checked_IEEE_fallback"] += 1
        if fallback is None:
            out = (
                torch.bmm(a, b)
                if bias is None and a.ndim == 3
                else torch.mm(a, b)
                if bias is None
                else torch.addmm(bias, a, b)
            )
        else:
            out = fallback(a, b, bias)
        return (out, None, fa, fb) if metadata else out
    out = torch.empty((*a.shape[:-1], n), dtype=a.dtype, device=a.device)
    bm, bn, bk, w = tile
    kernel = checked_product[(triton.cdiv(m, bm) * triton.cdiv(n, bn), batch)](
        ah,
        bh,
        sa,
        sb,
        out if bias is None else bias,
        out,
        m,
        n,
        k,
        bias is not None,
        bm,
        bn,
        bk,
        8,
        rescale_mul,
        num_warps=w,
        num_stages=2,
        enable_fp_fusion=False,
    )
    HITS["checked_product_success"] += 1
    return (out, kernel, fa, fb) if metadata else out


def run_mul(a, b, bias=None, tile=(64, 64, 64, 4), metadata=False):
    return run_checked(a, b, bias, tile, metadata, rescale_mul=True)
