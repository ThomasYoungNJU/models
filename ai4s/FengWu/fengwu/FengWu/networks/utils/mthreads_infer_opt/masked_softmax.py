"""Private FP32 mask-add + 72-column softmax, no claimed FG attribution."""

import collections

import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CHECKS = []


@triton.jit
def kernel(X, M, Y, ROWS: tl.constexpr, NH: tl.constexpr, BR: tl.constexpr):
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
    tl.store(Y + r[:, None] * 72 + c[None, :], out, ok)


def run(attn, mask):
    assert (
        attn.dtype == mask.dtype == torch.float32
        and attn.is_contiguous()
        and mask.is_contiguous()
        and attn.shape[-2:] == (72, 72)
    )
    b, nh, n, _ = attn.shape
    assert mask.shape == (b, 72, 72)
    y = torch.empty_like(attn)
    kernel[(triton.cdiv(b * nh * n, 16),)](
        attn, mask, y, b * nh * n, nh, 16, num_warps=4, enable_fp_fusion=False
    )
    key = (b, nh)
    if not torch.compiler.is_compiling() and key not in HITS:
        ref = torch.softmax(
            (attn.view(1, b, nh, 72, 72) + mask.unsqueeze(1).unsqueeze(0)).view_as(attn), -1
        )
        a = ref.cpu().numpy().astype("float64")
        v = y.cpu().numpy().astype("float64")
        import numpy as np

        rr = float(np.sqrt(np.square(a - v).sum() / max(np.square(a).sum(), 1e-300)))
        CHECKS.append(
            {"shape": list(attn.shape), "bit_equal": bool(np.array_equal(a, v)), "rrmse": rr}
        )
        assert rr < 1e-6, CHECKS[-1]
    if not torch.compiler.is_compiling():
        HITS[key] += 1
    return y
