"""NEW PPU CUDA port, NOT qualified by prior MUSA results."""

"""Unqualified training layout candidate: merge/expand + bijective inverse VJPs.

No FP arithmetic, atomics, parameters, buffers, RNG or checkpoint policy changes.
Original LayerNorm and Linear calls, order, output shapes/strides remain.
Inspired by qualified inference indexing, NOT inheriting backward qualification.
"""
import hashlib
import inspect
import textwrap
import types
from pathlib import Path

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

SOURCE_SHA = "dfeb9809134f92a3d839c470429adf6aaf84987aede84a9a43085b97ba1af2c9"
HITS = dict.fromkeys(("merge_forward", "merge_backward", "expand_forward", "expand_backward"), 0)


@triton.jit
def _merge_forward(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < H * W * C
    c = i % (4 * C)
    col = (i // (4 * C)) % (W // 2)
    row = i // (4 * C * (W // 2))
    group = c // C
    offset = (2 * row + group % 2) * S0 + (2 * col + group // 2) * S1 + (c % C) * S2
    tl.store(Y + i, tl.load(X + offset, valid, other=0), valid)


@triton.jit
def _merge_backward(
    G,
    X,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < H * W * C
    c = i % C
    col = (i // C) % W
    row = i // (C * W)
    group = row % 2 + 2 * (col % 2)
    offset = (row // 2) * S0 + (col // 2) * S1 + (group * C + c) * S2
    tl.store(X + i, tl.load(G + offset, valid, other=0), valid)


@triton.jit
def _expand_forward(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < H * W * 4 * C
    c = i % C
    col = (i // C) % (2 * W)
    row = i // (C * 2 * W)
    group = 2 * (row % 2) + col % 2
    offset = (row // 2) * S0 + (col // 2) * S1 + (group * C + c) * S2
    tl.store(Y + i, tl.load(X + offset, valid, other=0), valid)


@triton.jit
def _expand_backward(
    G,
    X,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < H * W * 4 * C
    c = i % (4 * C)
    col = (i // (4 * C)) % W
    row = i // (4 * C * W)
    group = c // C
    offset = (2 * row + group // 2) * S0 + (2 * col + group % 2) * S1 + (c % C) * S2
    tl.store(X + i, tl.load(G + offset, valid, other=0), valid)


def eligible(x):
    return (
        x.device.type == "cuda"
        and x.dtype == torch.float32
        and x.ndim == 4
        and x.shape[0] == 1
        and all(s >= 0 for s in x.stride())
    )


class Merge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        assert eligible(x)
        _, h, w, c = x.shape
        assert h % 2 == w % 2 == 0
        out = torch.empty((1, h // 2, w // 2, 4 * c), device=x.device, dtype=x.dtype)
        _merge_forward[(triton.cdiv(x.numel(), 1024),)](
            x, out, h, w, c, *x.stride()[1:], 1024, num_warps=4
        )
        HITS["merge_forward"] += 1
        ctx.shape = (h, w, c)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        if g is None:
            return None
        h, w, c = ctx.shape
        assert eligible(g) and tuple(g.shape) == (1, h // 2, w // 2, 4 * c)
        out = torch.empty((1, h, w, c), device=g.device, dtype=g.dtype)
        _merge_backward[(triton.cdiv(out.numel(), 1024),)](
            g, out, h, w, c, *g.stride()[1:], 1024, num_warps=4
        )
        HITS["merge_backward"] += 1
        return out


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        assert eligible(x) and x.shape[-1] % 4 == 0
        _, h, w, channels = x.shape
        c = channels // 4
        out = torch.empty((1, 2 * h, 2 * w, c), device=x.device, dtype=x.dtype)
        _expand_forward[(triton.cdiv(x.numel(), 1024),)](
            x, out, h, w, c, *x.stride()[1:], 1024, num_warps=4
        )
        HITS["expand_forward"] += 1
        ctx.shape = (h, w, c)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, g):
        if g is None:
            return None
        h, w, c = ctx.shape
        assert eligible(g) and tuple(g.shape) == (1, 2 * h, 2 * w, c)
        out = torch.empty((1, h, w, 4 * c), device=g.device, dtype=g.dtype)
        _expand_backward[(triton.cdiv(out.numel(), 1024),)](
            g, out, h, w, c, *g.stride()[1:], 1024, num_warps=4
        )
        HITS["expand_backward"] += 1
        return out


def _identity(model):
    return (
        tuple((n, id(p)) for n, p in model.named_parameters()),
        tuple(model.state_dict()),
        tuple(
            (n, id(m), id(m.module))
            for n, m in model.named_modules()
            if type(m).__name__ == "checkpoint_wrapper"
        ),
    )


def install(model):
    before = _identity(model)
    prepared = []
    for name, module in model.named_modules():
        kind = type(module).__name__
        if kind not in ("PatchMerging", "PatchExpand"):
            continue
        assert not hasattr(module, "_pyramid_original_forward")
        fn = module.forward.__func__
        file = inspect.getsourcefile(fn)
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == SOURCE_SHA
        source = textwrap.dedent(inspect.getsource(fn))
        if kind == "PatchMerging":
            first = source.index("    x0 = x[:, 0::2, 0::2, :]")
            last = source.index("    x = x.view(B, -1, 4 * C)", first)
            source = source[:first] + "    x = _pyramid_merge(x)\n" + source[last:]
        else:
            token = "x = rearrange(x, 'b h w (p1 p2 c)-> b (h p1) (w p2) c', p1=2, p2=2, c=C//4)"
            assert source.count(token) == 1
            source = source.replace(token, "x = _pyramid_expand(x)")
        namespace = dict(fn.__globals__, _pyramid_merge=Merge.apply, _pyramid_expand=Expand.apply)
        exec(compile(source, __file__ + "::<pyramid_layout>", "exec"), namespace)
        new = namespace[fn.__name__]
        old = module.forward

        def forward(owner, x, previous=old, proposed=new):
            if not eligible(x):
                return previous(x)
            return proposed(owner, x)

        prepared.append((name, module, old, forward))
    assert prepared and {type(m).__name__ for _, m, _, _ in prepared} == {
        "PatchMerging",
        "PatchExpand",
    }
    for _, module, old, forward in prepared:
        module._pyramid_original_forward = old
        module.forward = types.MethodType(forward, module)
    assert _identity(model) == before
    return {
        "changed": [n for n, _, _, _ in prepared],
        "FP_arithmetic_changed": False,
        "atomics": False,
        "checkpoint_owners_unchanged": True,
        "first_order_only": True,
    }


def uninstall(model):
    for m in model.modules():
        if hasattr(m, "_pyramid_original_forward"):
            m.forward = m._pyramid_original_forward
            del m._pyramid_original_forward


def reference_merge(x):
    return torch.cat(
        (x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]), -1
    )


def reference_expand(x):
    from einops import rearrange

    return rearrange(x, "b h w (p1 p2 c)-> b (h p1) (w p2) c", p1=2, p2=2, c=x.shape[-1] // 4)


def component(kind, x, upstream):
    leaf = x.detach().requires_grad_(True)
    fn, ref = (
        (Merge.apply, reference_merge) if kind == "merge" else (Expand.apply, reference_expand)
    )
    expected = ref(leaf)
    actual = fn(leaf)
    # Component-only workaround for this SDK's cold FG launch on autograd worker.
    # Full original train_one_step A1/A2/B never changes engine threading.
    with torch.autograd.set_multithreading_enabled(False):
        (ga,) = torch.autograd.grad(expected, leaf, upstream)
        (gb,) = torch.autograd.grad(actual, leaf, upstream)
    assert torch.equal(actual, expected) and torch.equal(ga, gb)
    assert actual.stride() == expected.stride() and bool(torch.isfinite(gb).all().item())
    return {
        "kind": kind,
        "shape": list(x.shape),
        "stride": list(x.stride()),
        "upstream_stride": list(upstream.stride()),
        "forward_equal": True,
        "input_VJP_equal": True,
        "output_stride_equal": True,
        "component_only_autograd_multithreading": False,
    }
