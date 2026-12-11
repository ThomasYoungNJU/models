"""Exact index-only layout candidates; FP32 values/math unchanged."""

import collections
import types

import torch
import triton
import triton.language as tl

HITS = collections.Counter()


@triton.jit
def transpose_tokens(
    X,
    Y,
    L: tl.constexpr,
    C: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = (col[:, None] < C) & (row[None, :] < L)
    v = tl.load(X + row[None, :] * S1 + col[:, None] * S2, valid, other=0)
    tl.store(Y + row[None, :] * C + col[:, None], v, valid)


@triton.jit
def merge_kernel(X, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < (H // 2) * (W // 2) * C * 4
    outc = i % (4 * C)
    c = outc % C
    group = outc // C
    xrow = (i // (4 * C)) // (W // 2)
    xcol = (i // (4 * C)) % (W // 2)
    src = ((xrow * 2 + group % 2) * W + xcol * 2 + group // 2) * C + c
    tl.store(Y + i, tl.load(X + src, valid, other=0), valid)


@triton.jit
def expand_kernel(X, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    valid = i < H * W * 4 * C
    c = i % C
    ox = (i // C) % (2 * W)
    oy = (i // C) // (2 * W)
    src = ((oy // 2) * W + ox // 2) * 4 * C + ((oy % 2) * 2 + ox % 2) * C + c
    tl.store(Y + i, tl.load(X + src, valid, other=0), valid)


def copy_tokens(x):
    assert x.ndim == 3 and x.shape[0] == 1 and x.dtype == torch.float32 and x.device.type == "musa"
    _, length, c = x.shape
    y = torch.empty((1, length, c), device=x.device, dtype=x.dtype)
    transpose_tokens[(triton.cdiv(length, 64), triton.cdiv(c, 32))](
        x, y, length, c, *x.stride()[1:], 64, 32, num_warps=4
    )
    HITS["copy"] += 1
    return y


def merge_tiles(x):
    _, h, w, c = x.shape
    assert x.is_contiguous() and h % 2 == w % 2 == 0
    y = torch.empty((1, h // 2, w // 2, c * 4), device=x.device, dtype=x.dtype)
    merge_kernel[(triton.cdiv(y.numel(), 2048),)](x, y, h, w, c, 2048, num_warps=4)
    HITS["merge"] += 1
    return y


def expand_tiles(x):
    _, h, w, total = x.shape
    c = total // 4
    assert total % 4 == 0 and x.is_contiguous()
    y = torch.empty((1, h * 2, w * 2, c), device=x.device, dtype=x.dtype)
    expand_kernel[(triton.cdiv(y.numel(), 2048),)](x, y, h, w, c, 2048, num_warps=4)
    HITS["expand"] += 1
    return y


def install(model):
    changed = []
    for name, m in model.named_modules():
        if type(m).__name__ == "PatchEmbed":
            # Replace only the exact hook installed by the qualified old optimization.
            hooks = list(m._forward_hooks.items())
            assert len(hooks) == 1 and str(
                getattr(hooks[0][1], "__code__", None).co_filename
            ).endswith("utils/mthreads_infer_opt/__init__.py")
            m._forward_hooks.pop(hooks[0][0])

            def contiguous(mod, args, out):
                if (
                    out.dtype == torch.float32
                    and out.device.type == "musa"
                    and out.ndim == 3
                    and out.shape[0] == 1
                    and not out.is_contiguous()
                ):
                    return copy_tokens(out)
                return out.contiguous()

            m.register_forward_hook(contiguous)
            changed.append(name + ".contiguous_hook")
        if type(m).__name__ == "PatchMerging":
            prior = m.forward

            def merge(self, x, prior=prior):
                if (
                    self.training
                    or torch.is_grad_enabled()
                    or x.device.type != "musa"
                    or x.dtype != torch.float32
                    or x.shape[0] != 1
                    or not x.is_contiguous()
                ):
                    return prior(x)
                _, h, w, c = x.shape
                if h % 2 or w % 2:
                    return prior(x)
                packed = merge_tiles(x).view(1, -1, 4 * c)
                return self.reduction(self.norm(packed).view(1, h // 2, w // 2, 4 * c))

            m.forward = types.MethodType(merge, m)
            changed.append(name)
        if type(m).__name__ == "PatchExpand":
            prior = m.forward

            def expand(self, x, prior=prior):
                if (
                    self.training
                    or torch.is_grad_enabled()
                    or x.device.type != "musa"
                    or x.dtype != torch.float32
                    or x.shape[0] != 1
                ):
                    return prior(x)
                expanded = self.expand(x)
                assert expanded.is_contiguous() and expanded.shape[-1] % 4 == 0
                return self.norm(expand_tiles(expanded))

            m.forward = types.MethodType(expand, m)
            changed.append(name)
    return {
        "strategy": "exact index-only PatchEmbed transpose / 4-way PatchMerging gather / PatchExpand pixel shuffle",
        "modules": changed,
        "precision": "No floating arithmetic in private kernels; original norm/linear unchanged",
        "FlagGems_credit": False,
    }
