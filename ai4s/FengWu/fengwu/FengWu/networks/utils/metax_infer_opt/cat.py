"""Exact channels-last full-resolution concat; PRIVATE, not FG coverage."""

import collections

import numpy as np
import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CHECKS = []
VERIFY = True
SEEN = set()


@triton.jit
def piece(X, Y, i, c, h, w, valid, SC, SH, SW, OFFSET: tl.constexpr, WIDTH: tl.constexpr):
    mask = valid & (c >= OFFSET) & (c < OFFSET + WIDTH)
    v = tl.load(X + (c - OFFSET) * SC + h * SH + w * SW, mask, other=0.0)
    tl.store(Y + i, v, mask)


@triton.jit
def kernel2(
    X0,
    X1,
    Y,
    S0C,
    S0H,
    S0W,
    S1C,
    S1H,
    S1W,
    C0: tl.constexpr,
    C: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    c = i % C
    p = i // C
    h = p // 1440
    w = p % 1440
    piece(X0, Y, i, c, h, w, valid, S0C, S0H, S0W, 0, C0)
    piece(X1, Y, i, c, h, w, valid, S1C, S1H, S1W, C0, C - C0)


@triton.jit
def kernel6(
    X0,
    X1,
    X2,
    X3,
    X4,
    X5,
    Y,
    S0C,
    S0H,
    S0W,
    S1C,
    S1H,
    S1W,
    S2C,
    S2H,
    S2W,
    S3C,
    S3H,
    S3W,
    S4C,
    S4H,
    S4W,
    S5C,
    S5H,
    S5W,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    c = i % 69
    p = i // 69
    h = p // 1440
    w = p % 1440
    piece(X0, Y, i, c, h, w, valid, S0C, S0H, S0W, 0, 4)
    piece(X1, Y, i, c, h, w, valid, S1C, S1H, S1W, 4, 13)
    piece(X2, Y, i, c, h, w, valid, S2C, S2H, S2W, 17, 13)
    piece(X3, Y, i, c, h, w, valid, S3C, S3H, S3W, 30, 13)
    piece(X4, Y, i, c, h, w, valid, S4C, S4H, S4W, 43, 13)
    piece(X5, Y, i, c, h, w, valid, S5C, S5H, S5W, 56, 13)


def install():
    original = torch.cat

    def cat(xs, dim=0, *, out=None):
        key = (
            tuple(t.shape[1] for t in xs)
            if isinstance(xs, list | tuple)
            and all(isinstance(t, torch.Tensor) and t.ndim == 4 for t in xs)
            else ()
        )
        ok = (
            dim == 1
            and out is None
            and key in [(4, 4), (13, 13), (69, 69), (4, 13, 13, 13, 13, 13)]
            and not torch.is_grad_enabled()
            and all(
                t.shape[0] == 1
                and tuple(t.shape[2:]) == (721, 1440)
                and t.dtype == torch.float32
                and t.device.type == "cuda"
                and t.device == xs[0].device
                and all(s > 0 for s in t.stride())
                for t in xs
            )
        )
        if not ok:
            return original(xs, dim=dim, out=out) if out is not None else original(xs, dim=dim)
        c = sum(key)
        y = torch.empty((1, 721, 1440, c), device=xs[0].device, dtype=torch.float32).permute(
            0, 3, 1, 2
        )
        strides = [s for t in xs for s in t.stride()[1:]]
        grid = (triton.cdiv(y.numel(), 1024),)
        if len(xs) == 2:
            kernel2[grid](*xs, y, *strides, key[0], c, y.numel(), 1024, num_warps=4)
        else:
            kernel6[grid](*xs, y, *strides, y.numel(), 1024, num_warps=4)
        sig = (key, tuple(tuple(t.stride()) for t in xs))
        if VERIFY and sig not in SEEN:
            ref = original(xs, dim=dim)
            same = np.array_equal(ref.cpu().numpy(), y.cpu().numpy())
            record = {
                "channels": key,
                "input_strides": [list(t.stride()) for t in xs],
                "reference_stride": list(ref.stride()),
                "candidate_stride": list(y.stride()),
                "bit_equal": same,
            }
            CHECKS.append(record)
            assert same and ref.stride() == y.stride(), record
            SEEN.add(sig)
        HITS[str(key)] += 1
        return y

    torch.cat = cat
