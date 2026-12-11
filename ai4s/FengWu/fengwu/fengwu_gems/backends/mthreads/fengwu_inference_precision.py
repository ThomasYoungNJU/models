"""MTT inference TF32-RNE operands and fused FP32 producer kernels.

FP32 residual/state and FP64 denormalization are not quantized. Native GEMM
is not credited as a project FlagGems kernel merely because its operand is
rounded here. Generated mechanically from the separately validated bodies.
"""

import torch
import triton
import triton.language as tl
from flag_gems.utils import tl_extra_shim


@triton.jit
def rne(x):
    bits = x.to(tl.float32).to(tl.uint32, bitcast=True)
    rounded = bits + 4095 + (bits >> 13 & 1) & 4294959104
    return tl.where(bits & 2139095040 == 2139095040, bits, rounded).to(tl.float32, bitcast=True)


@triton.jit
def round_kernel(X, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, other=0).to(tl.float32)
    bits = x.to(tl.uint32, bitcast=True)
    rounded = bits + 4095 + (bits >> 13 & 1) & 4294959104
    y = tl.where(bits & 2139095040 == 2139095040, bits, rounded).to(tl.float32, bitcast=True)
    tl.store(Y + i, y, i < N)


def round_tensor(x):
    assert x.device.type == "musa" and x.dtype == torch.float32
    if x.ndim >= 2 and x.stride(-2) == 1 and x.transpose(-2, -1).is_contiguous():
        return round_tensor(x.transpose(-2, -1)).transpose(-2, -1)
    x = x.contiguous()
    out = torch.empty_like(x)
    round_kernel[triton.cdiv(x.numel(), 4096),](x, out, x.numel(), 4096, num_warps=4)
    return out


@triton.jit
def window_fused_pack_kernel_rne(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    c = i % C
    t = i // C % (WH * WW)
    b = i // (C * WH * WW)
    dy = b % (DH * DW) // DW
    dx = b % DW
    tile = b // (DH * DW)
    h = (tile // (W // (WW * DW)) * WH * DH + t // WW * DH + dy + SH) % H
    w = (tile % (W // (WW * DW)) * WW * DW + t % WW * DW + dx + SW) % W
    v = tl.load(X + h * S0 + w * S1 + c * S2, ok, other=0)
    tl.store(Y + i, rne(v), ok)


@triton.jit
def window_fused_unpack_kernel_rne(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    NH: tl.constexpr,
    SRC_N: tl.constexpr,
    SRC_D: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    c = i % C
    h = (i // (C * W) + H - SH) % H
    w = (i // C % W + W - SW) % W
    th = h // (WH * DH)
    tw = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    b = (th * (W // (WW * DW)) + tw) * DH * DW + rh % DH * DW + rw % DW
    t = rh // DH * WW + rw // DW
    d: tl.constexpr = C // NH
    src = ((b * NH + c // d) * SRC_N + t) * SRC_D + c % d
    v = tl.load(X + src, ok, other=0)
    tl.store(Y + i, rne(v), ok)


@triton.jit
def rope_pair_value_kernel_rne(
    X, Y, B: tl.constexpr, NH: tl.constexpr, N: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < B * NH * N * D
    c = i % D
    t = i // D % N
    h = i // (D * N) % NH
    b = i // (D * N * NH)
    v = tl.load(X + b * N * 3 * NH * D + t * 3 * NH * D + 2 * NH * D + h * D + c, ok, other=0)
    tl.store(Y + i, rne(v), ok)


@triton.jit
def round2_rope_scale_paired_rne(
    QKV,
    Q,
    K,
    S1,
    C1,
    S2,
    C2,
    SCALE,
    B: tl.constexpr,
    NH: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    z = tl.program_id(0) * TILE + tl.arange(0, TILE)
    quarter: tl.constexpr = D // 4
    valid = z < B * NH * N * quarter
    c = z % quarter
    t = z // quarter % N
    bh = z // (quarter * N)
    b = bh // NH
    head = bh % NH
    src = b * N * 3 * NH * D + t * 3 * NH * D + head * D + c
    dst = bh * N * D + t * D + c
    coeff = t * quarter + c
    s1 = tl.load(S1 + coeff, valid, other=0)
    c1 = tl.load(C1 + coeff, valid, other=0)
    s2 = tl.load(S2 + coeff, valid, other=0)
    c2 = tl.load(C2 + coeff, valid, other=0)
    a = tl.load(QKV + src, valid, other=0)
    b1 = tl.load(QKV + src + quarter, valid, other=0)
    a2 = tl.load(QKV + src + 2 * quarter, valid, other=0)
    b2 = tl.load(QKV + src + 3 * quarter, valid, other=0)
    ka = tl.load(QKV + src + NH * D, valid, other=0)
    kb = tl.load(QKV + src + NH * D + quarter, valid, other=0)
    ka2 = tl.load(QKV + src + NH * D + 2 * quarter, valid, other=0)
    kb2 = tl.load(QKV + src + NH * D + 3 * quarter, valid, other=0)
    scale = tl.load(SCALE)
    tl.store(Q + dst, rne((a * c1 - a2 * s1) * scale), valid)
    tl.store(Q + dst + quarter, rne((b1 * c2 - b2 * s2) * scale), valid)
    tl.store(Q + dst + 2 * quarter, rne((a2 * c1 + a * s1) * scale), valid)
    tl.store(Q + dst + 3 * quarter, rne((b2 * c2 + b1 * s2) * scale), valid)
    tl.store(K + dst, rne(ka * c1 - ka2 * s1), valid)
    tl.store(K + dst + quarter, rne(kb * c2 - kb2 * s2), valid)
    tl.store(K + dst + 2 * quarter, rne(ka2 * c1 + ka * s1), valid)
    tl.store(K + dst + 3 * quarter, rne(kb2 * c2 + kb * s2), valid)


@triton.jit
def round2_selected_norm_kernel_rne(
    A,
    B,
    W,
    BIAS,
    R,
    Y,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    valid = (row[:, None] < ROWS) & (col[None, :] < C)
    a = tl.load(A + row[:, None] * C + col[None, :], valid, other=0).to(tl.float32)
    b = tl.load(B + row[:, None] * C + col[None, :], valid, other=0).to(tl.float32)
    residual = (a + b).to(tl.float32)
    tl.store(R + row[:, None] * C + col[None, :], residual, valid)
    mean = tl.sum(tl.where(col[None, :] < C, residual, 0), 1) / C
    centered = tl.where(col[None, :] < C, residual - mean[:, None], 0)
    variance = tl.sum(centered * centered, 1) / C
    normalized = centered * tl.rsqrt(variance + EPS)[:, None]
    weight = tl.load(W + col, col < C, other=0).to(tl.float32)
    bias = tl.load(BIAS + col, col < C, other=0).to(tl.float32)
    out = normalized * weight[None, :] + bias[None, :]
    tl.store(Y + row[:, None] * C + col[None, :], rne(out), valid)


@triton.jit
def masked_softmax_kernel_rne(X, M, Y, ROWS: tl.constexpr, NH: tl.constexpr, BR: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    c = tl.arange(0, 128)
    ok = (r[:, None] < ROWS) & (c[None, :] < 72)
    a = tl.load(X + r[:, None] * 72 + c[None, :], ok, other=-float("inf"))
    b = r // (NH * 72)
    q = r % 72
    m = tl.load(M + b[:, None] * 72 * 72 + q[:, None] * 72 + c[None, :], ok, other=0)
    v = a + m
    p = tl.exp(v - tl.max(v, 1)[:, None])
    out = p / tl.sum(p, 1)[:, None]
    tl.store(Y + r[:, None] * 72 + c[None, :], rne(out), ok)


@triton.jit
def softmax_rne(X, Y, ROWS: tl.constexpr, N: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    valid = (row[:, None] < ROWS) & (col[None, :] < N)
    value = tl.load(X + row[:, None] * N + col[None, :], valid, other=-float("inf")).to(tl.float32)
    exp = tl.exp(value - tl.max(value, 1)[:, None])
    out = exp / tl.sum(exp, 1)[:, None]
    tl.store(Y + row[:, None] * N + col[None, :], rne(out), valid)


@triton.jit
def gelu_rne(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < N, other=0).to(tl.float32)
    out = 0.5 * value * (1 + tl_extra_shim.erf(value * 0.7071067811))
    tl.store(Y + i, rne(out), i < N)
