"""One-pass exact double denormalization; private experiment, not FG credit."""

import torch
import triton
import triton.language as tl


@triton.jit
def kernel(
    X,
    S,
    M,
    Y,
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    SC: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    CL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    if CL:
        c = i % C
        w = (i // C) % W
        h = i // (C * W)
    else:
        w = i % W
        h = (i // W) % H
        c = i // (H * W)
    v = tl.load(X + c * SC + h * SH + w * SW, valid, other=0.0).to(tl.float64)
    s = tl.load(S + c, valid, other=0.0)
    m = tl.load(M + c, valid, other=0.0)
    product = v * s
    result = product + m
    tl.store(Y + i, result, valid)


def run(x, sd, md):
    assert (
        x.shape == (1, 69, 721, 1440)
        and x.dtype == torch.float32
        and sd.dtype == md.dtype == torch.float64
        and x.device == sd.device == md.device
    )
    cl = x.stride(1) == 1
    y = torch.empty_like(
        x, dtype=torch.float64, memory_format=torch.channels_last if cl else torch.contiguous_format
    )
    kernel[(triton.cdiv(x.numel(), 1024),)](
        x,
        sd,
        md,
        y,
        x.numel(),
        69,
        721,
        1440,
        *x.stride()[1:],
        cl,
        1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return y
