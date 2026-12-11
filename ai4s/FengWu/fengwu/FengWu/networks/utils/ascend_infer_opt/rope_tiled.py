"""Window-aware fusion; no flatten div/mod in the vectorized channel tile."""

import collections

import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CHECKS = []


@triton.jit
def rope_window_kernel(
    X,
    Y,
    S1,
    C1,
    S2,
    C2,
    B: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    S0: tl.constexpr,
    S_1: tl.constexpr,
    S_2: tl.constexpr,
    S3: tl.constexpr,
    BN: tl.constexpr,
    TI: tl.constexpr,
):
    b0 = tl.program_id(0) * BN
    i = tl.program_id(1) * TI + tl.arange(0, TI)[:, None, None]
    j = tl.program_id(2) * 12 + tl.arange(0, 12)[None, :, None]
    q: tl.constexpr = D // 4
    k = tl.arange(0, q)[None, None, :]
    valid = (i < H) & (j < W)
    off = i * W * q + j * q + k
    s1 = tl.load(S1 + off, valid, other=0)
    c1 = tl.load(C1 + off, valid, other=0)
    s2 = tl.load(S2 + off, valid, other=0)
    c2 = tl.load(C2 + off, valid, other=0)
    for step in range(BN):
        b = b0 + step
        mask = valid & (b < B)
        base = b * S0 + i * S_1 + j * S_2 + k * S3
        x11 = tl.load(X + base, mask, other=0)
        x21 = tl.load(X + base + q * S3, mask, other=0)
        x12 = tl.load(X + base + 2 * q * S3, mask, other=0)
        x22 = tl.load(X + base + 3 * q * S3, mask, other=0)
        y11 = x11 * c1 - x12 * s1
        y21 = x21 * c2 - x22 * s2
        y12 = x12 * c1 + x11 * s1
        y22 = x22 * c2 + x21 * s2
        out = b * H * W * D + i * W * D + j * D + k
        tl.store(Y + out, y11, mask)
        tl.store(Y + out + q, y21, mask)
        tl.store(Y + out + 2 * q, y12, mask)
        tl.store(Y + out + 3 * q, y22, mask)


def run(self, x, bn=None):
    if bn is None:
        bn = 8 if x.shape[1:3] == (6, 12) and x.shape[-1] <= 64 else 1
    ti = 3 if x.shape[-1] > 64 else 6
    y = torch.empty(tuple(x.shape), device=x.device, dtype=x.dtype)
    rope_window_kernel[
        (triton.cdiv(x.shape[0], bn), triton.cdiv(x.shape[1], ti), triton.cdiv(x.shape[2], 12))
    ](
        x,
        y,
        self.sin1,
        self.cos1,
        self.sin2,
        self.cos2,
        *x.shape,
        *x.stride(),
        BN=bn,
        TI=ti,
        enable_fp_fusion=False,
    )
    return y


def install(model, verify=True):
    from utils.positional_encodings import rope2

    original = rope2.forward

    def forward(self, x):
        if (
            x.device.type != "npu"
            or x.dtype != torch.float32
            or x.requires_grad
            or len(x.shape) != 4
            or self.dim1_size != self.dim2_size
        ):
            return original(self, x)
        for k in ["sin1", "cos1", "sin2", "cos2"]:
            v = getattr(self, k)
            if v.device != x.device:
                setattr(self, k, v.to(x))
        key = (tuple(x.shape), tuple(x.stride()))
        y = run(self, x)
        if verify and key not in HITS:
            ref = original(self, x)
            delta = (y - ref).abs().max().item()
            same = torch.equal(y, ref)
            CHECKS.append(
                {"shape": x.shape, "stride": x.stride(), "max_abs": delta, "bit_equal": same}
            )
            assert delta <= 2e-6, str(CHECKS[-1])
        HITS[key] += 1
        return y

    rope2.forward = forward
    return {"kind": "window-tiled strict-FP32 fused RoPE", "original": original}
