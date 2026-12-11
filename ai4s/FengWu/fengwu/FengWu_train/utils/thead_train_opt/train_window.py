"""New PPU window/index first-order VJP port, qualification pending."""

"""UNVALIDATED training-only research: exact window/roll layout + inverse VJP.

Evidence motivating this candidate is the successful inference window indexing
in the 2026-10-16 MUSA experiment. This is a NEW autograd implementation, not
deleting the inference implementation's grad/training guards. It changes no
floating arithmetic, attention/Softmax/GEMM algorithm, parameters, optimizer,
RNG, or activation-checkpoint wrapper. Both first-order inverse VJPs are
implemented; no Tensor values need saving, no atomics/reductions are used.

The new gradient layout can change a downstream native BMM's layout choice;
component exactness is therefore insufficient for whole-model qualification.
Require checkpoint/full gradients/AdamW update, short train/val, actual FG path
coverage and ordinary timing before any performance/deployment claim.

One original surface encoder is retained as real existing model work, not a
synthetic coverage call. This does NOT itself certify training FG coverage.
Can install standalone, or after the fingerprint-qualified train_rope.py only.
Other modified attention forwards are rejected. Uninstall in reverse order and
only after all live autograd graphs have completed. Double backward is rejected.
"""

import hashlib
import inspect
import pathlib
import pickle
import random
import textwrap
import types

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

STATUS = "offline prototype; NOT device-qualified"
ATTENTION_SHA = "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b"
UTILS_SHA = "146ea85bfc19e484c61b7fc160c7ae46bcd5a64aa96e407a4a448bba5581ba0c"
ROPE_SHA = "531bc96b43a5efd91d413db10b776e699b72683c3b1408d0be7abea499b61204"
CHECKPOINT_SHA = "6af600d8d82af89dc2ebcd667d4f83e85ae9312c1b367fbdb69cba8e4c669967"


@triton.jit
def _pack(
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
    channel = i % C
    token = (i // C) % (WH * WW)
    window = i // (C * WH * WW)
    dy = (window % (DH * DW)) // DW
    dx = window % DW
    tile = window // (DH * DW)
    h = ((tile // (W // (WW * DW))) * WH * DH + (token // WW) * DH + dy + SH) % H
    w = ((tile % (W // (WW * DW))) * WW * DW + (token % WW) * DW + dx + SW) % W
    value = tl.load(X + h * S0 + w * S1 + channel * S2, ok, other=0)
    tl.store(Y + i, value, ok)


@triton.jit
def _pack_vjp(
    G,
    DX,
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
    channel = i % C
    h = ((i // (C * W)) + H - SH) % H
    w = ((i // C) % W + W - SW) % W
    tile_h = h // (WH * DH)
    tile_w = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    window = (tile_h * (W // (WW * DW)) + tile_w) * DH * DW + (rh % DH) * DW + rw % DW
    token = (rh // DH) * WW + rw // DW
    value = tl.load(G + window * S0 + token * S1 + channel * S2, ok, other=0)
    tl.store(DX + i, value, ok)


@triton.jit
def _unpack(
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
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    channel = i % C
    h = ((i // (C * W)) + H - SH) % H
    w = ((i // C) % W + W - SW) % W
    tile_h = h // (WH * DH)
    tile_w = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    window = (tile_h * (W // (WW * DW)) + tile_w) * DH * DW + (rh % DH) * DW + rw % DW
    token = (rh // DH) * WW + rw // DW
    width: tl.constexpr = C // NH
    source = window * S0 + (channel // width) * S1 + token * S2 + (channel % width) * S3
    tl.store(Y + i, tl.load(X + source, ok, other=0), ok)


@triton.jit
def _unpack_vjp(
    G,
    DX,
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
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    width: tl.constexpr = C // NH
    token = (i // width) % (WH * WW)
    head = (i // (width * WH * WW)) % NH
    window = i // (C * WH * WW)
    channel = head * width + i % width
    dy = (window % (DH * DW)) // DW
    dx = window % DW
    tile = window // (DH * DW)
    h = ((tile // (W // (WW * DW))) * WH * DH + (token // WW) * DH + dy + SH) % H
    w = ((tile % (W // (WW * DW))) * WW * DW + (token % WW) * DW + dx + SW) % W
    value = tl.load(G + h * S0 + w * S1 + channel * S2, ok, other=0)
    tl.store(DX + i, value, ok)


def geometry(module, height, width):
    assert len(module.window_size) == len(module.dilated_size) == 2
    wh, ww = tuple(module.window_size)
    dh, dw = tuple(module.dilated_size)
    assert len(module.shift_size) == 2 or (
        len(module.shift_size) == 3 and not any(module.shift_size)
    ), "Only the original two-dimensional shift or all-zero default is audited"
    sh, sw = tuple(module.shift_size[-2:])
    assert all(type(value) is int and value > 0 for value in (height, width, wh, ww, dh, dw))
    assert height % (wh * dh) == width % (ww * dw) == 0
    assert 0 <= sh < height and 0 <= sw < width
    assert (sh == 0) == (sw == 0), "Audited forward/reverse shift predicates differ otherwise"
    return height, width, wh, ww, dh, dw, sh, sw


def _tensor(tensor, rank):
    assert tensor.ndim == rank and tensor.dtype == torch.float32 and tensor.device.type == "cuda"
    assert all(stride >= 0 for stride in tensor.stride())


class PackWindows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spec):
        _tensor(x, 4)
        assert x.shape[0] == 1
        h, w, wh, ww, dh, dw, sh, sw = spec
        assert tuple(x.shape[1:3]) == (h, w)
        c = x.shape[-1]
        out = torch.empty((h * w // (wh * ww), wh * ww, c), device=x.device, dtype=x.dtype)
        _pack[(triton.cdiv(x.numel(), 1024),)](
            x, out, h, w, c, wh, ww, dh, dw, sh, sw, *x.stride()[1:], 1024, num_warps=4
        )
        ctx.spec, ctx.channels, ctx.device = spec, c, x.device
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if grad is None:
            return None, None
        _tensor(grad, 3)
        h, w, wh, ww, dh, dw, sh, sw = ctx.spec
        c = ctx.channels
        assert tuple(grad.shape) == (h * w // (wh * ww), wh * ww, c)
        assert grad.device == ctx.device
        out = torch.empty((1, h, w, c), device=grad.device, dtype=grad.dtype)
        _pack_vjp[(triton.cdiv(out.numel(), 1024),)](
            grad, out, h, w, c, wh, ww, dh, dw, sh, sw, *grad.stride(), 1024, num_warps=4
        )
        return out, None


class UnpackWindows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, product, spec):
        _tensor(product, 4)
        h, w, wh, ww, dh, dw, sh, sw = spec
        windows, heads, tokens, width = product.shape
        assert windows == h * w // (wh * ww) and tokens == wh * ww
        c = heads * width
        out = torch.empty((1, h, w, c), device=product.device, dtype=product.dtype)
        _unpack[(triton.cdiv(out.numel(), 1024),)](
            product,
            out,
            h,
            w,
            c,
            wh,
            ww,
            dh,
            dw,
            sh,
            sw,
            heads,
            *product.stride(),
            1024,
            num_warps=4,
        )
        ctx.spec, ctx.heads, ctx.device, ctx.channels = spec, heads, product.device, c
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if grad is None:
            return None, None
        _tensor(grad, 4)
        h, w, wh, ww, dh, dw, sh, sw = ctx.spec
        heads, c = ctx.heads, ctx.channels
        assert tuple(grad.shape) == (1, h, w, c) and grad.device == ctx.device
        out = torch.empty(
            (h * w // (wh * ww), heads, wh * ww, c // heads), device=grad.device, dtype=grad.dtype
        )
        _unpack_vjp[(triton.cdiv(out.numel(), 1024),)](
            grad, out, h, w, c, wh, ww, dh, dw, sh, sw, heads, *grad.stride()[1:], 1024, num_warps=4
        )
        return out, None


def pack(x, module):
    return PackWindows.apply(x, geometry(module, *x.shape[1:3]))


def unpack(product, x, module):
    return UnpackWindows.apply(product, geometry(module, *x.shape[1:3]))


def reference_pack(x, module):
    from networks.utils.utils import window_partition

    _, h, w, c = x.shape
    wh, ww = module.window_size
    dh, dw = module.dilated_size
    shifted = (
        torch.roll(x, tuple(-value for value in module.shift_size[-2:]), (1, 2))
        if module.shift_size[-1] > 0
        else x
    )
    result = window_partition(shifted, module.total_window_size)
    result = result.reshape(-1, *module.total_window_size, c)
    batch_windows = result.shape[0]
    return (
        window_partition(result, module.dilated_size)
        .reshape(batch_windows, -1, dh * dw, c)
        .permute(0, 2, 1, 3)
        .reshape(batch_windows * dh * dw, wh * ww, c)
    )


def reference_unpack(product, x, module):
    from networks.utils.utils import window_reverse

    _, h, w, c = x.shape
    wh, ww = module.window_size
    dh, dw = module.dilated_size
    windows = h * w // (wh * ww)
    base_windows = windows // (dh * dw)
    result = product.transpose(1, 2).reshape(windows, wh * ww, c)
    result = (
        result.reshape(base_windows, -1, wh * ww, c).permute(0, 2, 1, 3).reshape(-1, dh * dw, c)
    )
    result = window_reverse(result, module.dilated_size, 1, *module.total_window_size)
    result = window_reverse(result, module.total_window_size, 1, h, w)
    return (
        torch.roll(result, tuple(module.shift_size[-2:]), (1, 2))
        if module.shift_size[0] > 0
        else result
    )


def _identity(model):
    return (
        tuple((name, id(value)) for name, value in model.named_parameters()),
        tuple(model.state_dict()),
        tuple(
            (name, id(module), id(module.module))
            for name, module in model.named_modules()
            if type(module).__name__ == "checkpoint_wrapper"
        ),
    )


def _source(attention):
    current = attention.forward
    rope_original = getattr(attention, "_train_rope_original_forward", None)
    original = rope_original if rope_original is not None else current
    path = pathlib.Path(inspect.getsourcefile(original.__func__))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == ATTENTION_SHA
    assert hashlib.sha256((path.parent / "utils.py").read_bytes()).hexdigest() == UTILS_SHA
    source = textwrap.dedent(inspect.getsource(original.__func__))
    namespace = dict(original.__func__.__globals__)
    if rope_original is not None:
        run = current.__func__.__globals__.get("_train_rope_run")
        assert run is not None, "Unknown wrapper on top of train_rope"
        rope_path = pathlib.Path(inspect.getsourcefile(run))
        assert hashlib.sha256(rope_path.read_bytes()).hexdigest() == ROPE_SHA
        namespace["_train_rope_run"] = run
        tokens = (
            "q, k, v = qkv.unbind(0)",
            "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "q = q * self.scale.to(q)",
        )
        assert all(source.count(token) == 1 for token in tokens)
        source = source.replace(tokens[0], "q, k, v = _train_rope_run(self, qkv)")
        for token in tokens[1:]:
            source = source.replace(token, "")
    start = source.index("    if self.shift_size[-1] > 0:")
    marker = "    B_, N, C = x_windows.shape"
    end = source.index(marker, start) + len(marker)
    source = (
        source[:start]
        + (
            "    x_windows = _train_window_pack(x, self)\n"
            "    B = x_windows.shape[0] // (self.dilated_size[0] * self.dilated_size[1])\n"
            "    B_, N, C = x_windows.shape"
        )
        + source[end:]
    )
    start = source.index("    attn_windows = (attn @ v).transpose(1, 2).reshape(B_, N, C)")
    end = source.index("    x = self.proj(x)", start)
    source = (
        source[:start]
        + ("    product = attn @ v\n    x = _train_window_unpack(product, x, self)\n\n")
        + source[end:]
    )
    namespace.update(_train_window_pack=pack, _train_window_unpack=unpack)
    exec(compile(source, __file__ + "::<training_attention>", "exec"), namespace)
    return (
        current,
        namespace[original.__func__.__name__],
        hashlib.sha256(source.encode()).hexdigest(),
    )


def install(model, keep_original_prefix="enc.enc_list.0."):
    """Replace only exact attention layout fragments; keep checkpoint owners."""
    before = _identity(model)
    parameters = list(model.parameters())
    assert parameters and all(
        value.device.type == "cuda" and value.dtype == torch.float32 for value in parameters
    )
    assert torch.backends.cudnn.allow_tf32 is True
    prepared, retained = [], []
    for name, attention in model.named_modules():
        if type(attention).__name__ != "SD_attn":
            continue
        assert not hasattr(attention, "_train_window_original_forward"), "Already installed"
        if name.startswith(keep_original_prefix):
            retained.append(name)
            continue
        assert len(attention.window_size) == 2
        original, candidate, source_sha = _source(attention)
        prepared.append((name, attention, original, candidate, source_sha))
    assert prepared and retained, "Keep a real original encoder branch; no synthetic work"
    for _, attention, original, candidate, _ in prepared:

        def forward(self, x, prior=original, specialized=candidate):
            if (
                x.device.type != "cuda"
                or x.dtype != torch.float32
                or x.ndim != 4
                or x.shape[0] != 1
            ):
                return prior(x)
            geometry(self, *x.shape[1:3])
            return specialized(self, x)

        attention._train_window_original_forward = original
        attention.forward = types.MethodType(forward, attention)
    assert _identity(model) == before, "Parameter/state_dict/checkpoint identity changed"
    return {
        "status": STATUS,
        "strategy": "exact window+roll layout and inverse VJPs",
        "changed": [{"name": name, "source_sha256": sha} for name, _, _, _, sha in prepared],
        "retained_original": retained,
        "FlagGems_credit": False,
        "new_fp_arithmetic_or_atomics_or_rng": False,
        "checkpoint_boundaries_and_parameter_identity_preserved": True,
        "full_backward_parameter_update_and_coverage_validation_required": True,
    }


def uninstall(model):
    changed = []
    for name, attention in model.named_modules():
        if hasattr(attention, "_train_window_original_forward"):
            attention.forward = attention._train_window_original_forward
            del attention._train_window_original_forward
            changed.append(name)
    return changed


def _comparison(actual, expected):
    return {
        "exact": bool(torch.equal(actual, expected)),
        "finite": bool(torch.isfinite(actual).all().item()),
        "max_abs": float((actual - expected).abs().max().item()),
    }


def component_test(module, x, product, grad_windows=None, grad_image=None, require_exact=True):
    """Exact first-order pack/unpack tests on supplied real contract tensors.

    Calling this performs diagnostics/syncs, never ordinary performance timing.
    Re-run with actual strided and contiguous upstreams, both shift geometries,
    checkpoint and model update gates; no full-model acceptance is implied.
    """
    spec = geometry(module, *x.shape[1:3])
    _tensor(x, 4)
    _tensor(product, 4)
    windows, heads, tokens, width = product.shape
    assert x.shape == (1, spec[0], spec[1], heads * width)
    assert windows == spec[0] * spec[1] // (spec[2] * spec[3]) and tokens == spec[2] * spec[3]
    if grad_windows is None:
        pattern = (
            torch.arange(tokens * heads * width, device=x.device, dtype=torch.int32)
            .remainder(31)
            .to(torch.float32)
            - 15.0
        ) / 16.0
        grad_windows = pattern.view(1, tokens, heads * width).expand(windows, -1, -1)
    if grad_image is None:
        pattern = (
            torch.arange(spec[0] * spec[1], device=x.device, dtype=torch.int32)
            .remainder(29)
            .to(torch.float32)
            - 14.0
        ) / 16.0
        grad_image = pattern.view(1, spec[0], spec[1], 1).expand_as(x)
    input_leaf = x.detach().requires_grad_(True)
    original = reference_pack(input_leaf, module)
    proposed = pack(input_leaf, module)
    (grad_original,) = torch.autograd.grad(original, input_leaf, grad_windows)
    (grad_proposed,) = torch.autograd.grad(proposed, input_leaf, grad_windows)
    pack_report = {
        "forward": _comparison(proposed, original),
        "backward": _comparison(grad_proposed, grad_original),
        "upstream_stride": list(grad_windows.stride()),
    }
    product_leaf = product.detach().requires_grad_(True)
    original = reference_unpack(product_leaf, x, module)
    proposed = unpack(product_leaf, x, module)
    (grad_original,) = torch.autograd.grad(original, product_leaf, grad_image)
    (grad_proposed,) = torch.autograd.grad(proposed, product_leaf, grad_image)
    unpack_report = {
        "forward": _comparison(proposed, original),
        "backward": _comparison(grad_proposed, grad_original),
        "upstream_stride": list(grad_image.stride()),
    }
    report = {
        "status": "component only; device/full-model qualification pending",
        "geometry": list(spec),
        "x_shape": list(x.shape),
        "x_stride": list(x.stride()),
        "product_shape": list(product.shape),
        "product_stride": list(product.stride()),
        "dtype": str(x.dtype),
        "pack": pack_report,
        "unpack": unpack_report,
    }
    for operation in (pack_report, unpack_report):
        for phase in ("forward", "backward"):
            assert operation[phase]["finite"], report
            if require_exact:
                assert operation[phase]["exact"], report
    return report


def checkpoint_component_test(module, x, grad_image=None, require_exact=True):
    """Exercise the ORIGINAL checkpoint_wrapper with an explicit recompute anchor.

    The diagnostic returns square(unpack(pack(x))).  The same native square in
    both versions requires saving an input and forces non-reentrant checkpoint
    recomputation, rather than falsely 'passing' an index-only graph that saves
    no tensors and never recomputes. This test-only anchor is NOT installed in
    attention, not included in performance, and not full-model acceptance.
    """
    from networks.utils.checkpoint_wrapper import checkpoint_wrapper

    source = pathlib.Path(inspect.getsourcefile(checkpoint_wrapper))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == CHECKPOINT_SHA
    geometry(module, *x.shape[1:3])
    heads = module.num_heads
    assert x.shape[-1] % heads == 0
    if grad_image is None:
        grad_image = torch.ones_like(x)

    class LayoutPair(torch.nn.Module):
        def __init__(self, proposed):
            super().__init__()
            self.proposed = proposed
            self.calls = 0

        def forward(self, value):
            self.calls += 1
            windows = pack(value, module) if self.proposed else reference_pack(value, module)
            count, tokens, channels = windows.shape
            product = windows.view(count, tokens, heads, channels // heads).permute(0, 2, 1, 3)
            restored = (
                unpack(product, value, module)
                if self.proposed
                else reference_unpack(product, value, module)
            )
            # Test-only saving/recompute anchor, identical in both paths.
            return restored * restored

    reference_module = LayoutPair(False)
    proposed_module = LayoutPair(True)
    ref_wrapper = checkpoint_wrapper(reference_module, offload_to_cpu=True)
    new_wrapper = checkpoint_wrapper(proposed_module, offload_to_cpu=True)
    assert ref_wrapper.module is reference_module and new_wrapper.module is proposed_module
    input_leaf = x.detach().requires_grad_(True)
    reference_output = ref_wrapper(input_leaf)
    proposed_output = new_wrapper(input_leaf)
    (ref_gradient,) = torch.autograd.grad(reference_output, input_leaf, grad_image)
    (new_gradient,) = torch.autograd.grad(proposed_output, input_leaf, grad_image)
    report = {
        "scope": "original checkpoint_wrapper component diagnostic only",
        "test_only_recompute_anchor": "same native square on both outputs; not installed",
        "checkpoint_source_sha256": CHECKPOINT_SHA,
        "reference_forward_calls": reference_module.calls,
        "candidate_forward_calls": proposed_module.calls,
        "non_reentrant_recompute_exercised": reference_module.calls >= 2
        and proposed_module.calls >= 2,
        "forward": _comparison(proposed_output, reference_output),
        "backward": _comparison(new_gradient, ref_gradient),
    }
    assert report["non_reentrant_recompute_exercised"], report
    assert report["forward"]["finite"] and report["backward"]["finite"], report
    if require_exact:
        assert report["forward"]["exact"] and report["backward"]["exact"], report
    return report


def _rng_snapshot():
    import numpy as np

    assert callable(getattr(torch.cuda, "get_rng_state", None))
    return {
        "torch_cpu": torch.get_rng_state().clone(),
        "musa:0": torch.cuda.get_rng_state(0).cpu().clone(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _rng_hashes(snapshot):
    result = {}
    for name, value in snapshot.items():
        raw = bytes(value.tolist()) if torch.is_tensor(value) else pickle.dumps(value, protocol=4)
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


def component_gate(cases, require_exact=True, checkpoint=True):
    """Multi-real-geometry FWD/VJP gate using caller-supplied source contracts.

    Each case is {'name', 'module': actual SD_attn, 'x': real-size NHWC Tensor,
    'product': real-size [window,head,token,head_dim] Tensor}. Supply actual
    zero/shifted/global geometries; this API does not invent observations or
    allocate a full model. Both original and candidate operations are tested
    with contiguous and zero-stride upstreams. A supplied product may itself be
    strided. No device timers are reported and a full model update stays pending.
    """
    before = _rng_snapshot()
    rows, seen = [], set()
    for case in cases:
        module, x, product = case["module"], case["x"], case["product"]
        spec = geometry(module, *x.shape[1:3])
        key = (
            spec,
            tuple(x.shape),
            tuple(product.shape),
            tuple(x.stride()),
            tuple(product.stride()),
        )
        assert key not in seen, "Duplicate geometry/stride case is not extra coverage"
        seen.add(key)
        _tensor(x, 4)
        _tensor(product, 4)
        windows, heads, tokens, width = product.shape
        # First uses varying broadcast/zero strides; second materializes the
        # SAME upstream values contiguously. Both execute each inverse VJP.
        gw_pattern = (
            torch.arange(tokens * heads * width, device=x.device, dtype=torch.int32)
            .remainder(31)
            .to(torch.float32)
            - 15.0
        ) / 16.0
        gi_pattern = (
            torch.arange(x.shape[1] * x.shape[2], device=x.device, dtype=torch.int32)
            .remainder(29)
            .to(torch.float32)
            - 14.0
        ) / 16.0
        gw = gw_pattern.view(1, tokens, heads * width).expand(windows, -1, -1)
        gi = gi_pattern.view(1, x.shape[1], x.shape[2], 1).expand_as(x)
        row = {
            "name": str(case["name"]),
            "geometry": list(spec),
            "grad_layouts": [
                component_test(module, x, product, gw, gi, require_exact),
                component_test(module, x, product, gw.contiguous(), gi.contiguous(), require_exact),
            ],
            "all_zero_upstream": component_test(
                module, x, product, torch.zeros_like(gw), torch.zeros_like(gi), require_exact
            ),
            "none_handler_direct_contract": {
                "pack": PackWindows.backward(None, None) == (None, None),
                "unpack": UnpackWindows.backward(None, None) == (None, None),
                "scope": "direct no-materialization handlers; not a claimed invoked unused graph",
            },
        }
        assert all(row["none_handler_direct_contract"][name] for name in ("pack", "unpack"))
        if checkpoint:
            row["checkpoint"] = checkpoint_component_test(module, x, gi, require_exact)
        rows.append(row)
    assert rows, "At least one actual source-derived geometry is required"
    after = _rng_snapshot()
    assert _rng_hashes(before) == _rng_hashes(after), "Candidate component gate changed an RNG"
    return {
        "status": "passed_window_components_only",
        "cases": rows,
        "rng_before": _rng_hashes(before),
        "rng_after": _rng_hashes(after),
        "CPU_MUSA_Python_NumPy_rng_unchanged": True,
        "full_model_gradient_update_loss_FG_and_performance_gates_pending": True,
        "qualified_for_deployment": False,
    }
