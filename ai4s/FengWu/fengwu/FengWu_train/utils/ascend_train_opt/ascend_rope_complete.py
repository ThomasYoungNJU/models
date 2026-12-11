"""Unvalidated, process-local strict-FP32 RoPE forward/backward research candidate.

Only the exact local and global position_enc contracts of this model are eligible. This is
new autograd support, not deletion of an inference kernel's requires_grad guard.
All model/optimizer/checkpoint/precision policies remain outside this helper.
These project-developed kernels are part of the merged FlagGems project per
the human's current requirement. Credit still requires real successful launches
and a proved semantic mapping, not merely this source declaration.

No vendor module is imported until install(model) is explicitly called on an
already admitted NPU.  No device/numerical validation has been performed merely
by creating or syntax-checking this file.
"""

from __future__ import annotations

import collections
import functools
import hashlib
import inspect
import pathlib
import types

_POSITION_SHA = "6f202d59d9cfc4690b2e4f77ba890ad2aa381cb72ee4e746e2743fc19852b6db"
_ATTENTION_SHA = "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b"
_KERNELS = None


def _forward_kernel(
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
    ST0: tl.constexpr,
    ST1: tl.constexpr,
    ST2: tl.constexpr,
    ST3: tl.constexpr,
    BN: tl.constexpr,
    TI: tl.constexpr,
):
    i = tl.program_id(1) * TI + tl.arange(0, TI)[:, None, None]
    j = tl.program_id(2) * 12 + tl.arange(0, 12)[None, :, None]
    quarter: tl.constexpr = D // 4
    c = tl.arange(0, quarter)[None, None, :]
    valid = (i < H) & (j < W)
    trig = (i * W + j) * quarter + c
    s1 = tl.load(S1 + trig, valid, other=0)
    c1 = tl.load(C1 + trig, valid, other=0)
    s2 = tl.load(S2 + trig, valid, other=0)
    c2 = tl.load(C2 + trig, valid, other=0)
    for n in range(BN):
        b = tl.program_id(0) * BN + n
        mask = valid & (b < B)
        src = b * ST0 + i * ST1 + j * ST2 + c * ST3
        a = tl.load(X + src, mask, other=0)
        b2 = tl.load(X + src + quarter * ST3, mask, other=0)
        c3 = tl.load(X + src + 2 * quarter * ST3, mask, other=0)
        d = tl.load(X + src + 3 * quarter * ST3, mask, other=0)
        # Original mul, then sub/add expressions; no FMA reassociation.
        y0 = a * c1 - c3 * s1
        y1 = b2 * c2 - d * s2
        y2 = c3 * c1 + a * s1
        y3 = d * c2 + b2 * s2
        dst = b * H * W * D + (i * W + j) * D + c
        tl.store(Y + dst, y0, mask)
        tl.store(Y + dst + quarter, y1, mask)
        tl.store(Y + dst + 2 * quarter, y2, mask)
        tl.store(Y + dst + 3 * quarter, y3, mask)


def _backward_kernel(
    G,
    DX,
    S1,
    C1,
    S2,
    C2,
    B: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    ST0: tl.constexpr,
    ST1: tl.constexpr,
    ST2: tl.constexpr,
    ST3: tl.constexpr,
    BN: tl.constexpr,
    TI: tl.constexpr,
):
    i = tl.program_id(1) * TI + tl.arange(0, TI)[:, None, None]
    j = tl.program_id(2) * 12 + tl.arange(0, 12)[None, :, None]
    quarter: tl.constexpr = D // 4
    c = tl.arange(0, quarter)[None, None, :]
    valid = (i < H) & (j < W)
    trig = (i * W + j) * quarter + c
    s1 = tl.load(S1 + trig, valid, other=0)
    c1 = tl.load(C1 + trig, valid, other=0)
    s2 = tl.load(S2 + trig, valid, other=0)
    c2 = tl.load(C2 + trig, valid, other=0)
    for n in range(BN):
        b = tl.program_id(0) * BN + n
        mask = valid & (b < B)
        src = b * ST0 + i * ST1 + j * ST2 + c * ST3
        g0 = tl.load(G + src, mask, other=0)
        g1 = tl.load(G + src + quarter * ST3, mask, other=0)
        g2 = tl.load(G + src + 2 * quarter * ST3, mask, other=0)
        g3 = tl.load(G + src + 3 * quarter * ST3, mask, other=0)
        # Transpose Jacobian of the exact four original expressions.
        # Preserve SubBackward's negation before the corresponding product.
        # Each input has only two contributions, with no atomics/reductions.
        negative_g0 = -g0
        negative_g1 = -g1
        d0 = g2 * s1 + g0 * c1
        d1 = g3 * s2 + g1 * c2
        d2 = g2 * c1 + negative_g0 * s1
        d3 = g3 * c2 + negative_g1 * s2
        dst = b * H * W * D + (i * W + j) * D + c
        tl.store(DX + dst, d0, mask)
        tl.store(DX + dst + quarter, d1, mask)
        tl.store(DX + dst + 2 * quarter, d2, mask)
        tl.store(DX + dst + 3 * quarter, d3, mask)


def _get_kernels():
    global _KERNELS, tl
    if _KERNELS is None:
        import triton
        import triton.language as tl

        # Top-level source functions avoid unverified nested-kernel closure lookup.
        # Deferred annotations allow standard-library-only import of this file.
        _KERNELS = (triton, triton.jit(_forward_kernel), triton.jit(_backward_kernel))
    return _KERNELS


class _Handle:
    def __init__(self, retained, head_dims):
        self.retained = retained
        self.head_dims = head_dims
        self.hits = collections.Counter()
        self.originals = []
        self.active = True

    def metadata(self):
        return {
            "candidate": "ascend_complete_rope_autograd_v1",
            "state": "installed_device_unvalidated" if self.active else "uninstalled",
            "retained_real_original_module": self.retained,
            "head_dims": sorted(self.head_dims),
            "hits": dict(self.hits),
            "first_order_training_only": True,
            "strict_fp32": True,
            "enable_fp_fusion": False,
            "native_matmul_hf32_changed": False,
            "FlagGems_policy_changed": False,
            "project_kernels_in_merged_FlagGems_per_user": True,
            "checkpoint_wrappers_RNG_optimizer_parameters_unchanged": True,
            "backward_saves": "four immutable trig constants, shape/stride metadata; no input activation saved",
            "not_validated": [
                "installed-compiler IEEE FP32 code generation",
                "real component FWD/VJP including strided incoming gradients",
                "non-reentrant checkpoint first/recompute saved tensor consistency",
                "A/A vs A/B full-138-channel loss/all-gradients/AdamW update",
                "stable timing/peak memory/actual FG coverage",
            ],
        }

    def uninstall(self):
        if not self.active:
            return
        for module in reversed(self.originals):
            delattr(module, "forward")
        self.active = False


def install(model, *, head_dims=(32, 64, 192), retain_name=None):
    """Wrap only unchanged, local 6x12 training position encoders of this model.

    Validation/eval/no-grad, unsupported geometry/dtype, autocast, observing
    hooks and one retained real module use the entire original native-autograd
    implementation.  Do not combine helpers until each is independently gated.
    """
    import torch

    if tuple(head_dims) != (32, 64, 192):
        raise ValueError("Only source-observed local32/64/192 and global192 are admitted")
    parameters = list(model.parameters())
    if (
        not parameters
        or parameters[0].device.type != "npu"
        or any(p.device != parameters[0].device or p.dtype != torch.float32 for p in parameters)
        or torch.is_autocast_enabled("npu")
    ):
        raise RuntimeError("Requires admitted single-NPU FP32 model and AMP off")
    device = parameters[0].device
    candidates = []
    for name, attention in model.named_modules():
        if type(attention).__name__ == "SD_attn" and type(attention).__module__.endswith(
            "networks.utils.Attention"
        ):
            head = attention.dim // attention.num_heads
            rope = attention.position_enc
            if (
                tuple(attention.window_size) in ((6, 12), (90, 180))
                and head in head_dims
                and type(rope).__name__ == "rope2"
            ):
                candidates.append(
                    (name + ".position_enc", rope, head, tuple(attention.window_size))
                )
    if not candidates:
        raise RuntimeError("No exact studied local position-encoder modules found")
    if retain_name is None:
        retain_name = candidates[0][0]
    if retain_name not in {name for name, _, _, _ in candidates}:
        raise ValueError("retain_name must be a real eligible position encoder")
    if len({id(rope) for _, rope, _, _ in candidates}) != len(candidates):
        raise RuntimeError("Shared position encoders are outside this candidate contract")
    first = candidates[0][1]
    root = pathlib.Path(inspect.getfile(type(first))).resolve().parent
    if (
        hashlib.sha256((root / "positional_encodings.py").read_bytes()).hexdigest() != _POSITION_SHA
        or hashlib.sha256((root / "Attention.py").read_bytes()).hexdigest() != _ATTENTION_SHA
    ):
        raise RuntimeError("Original training RoPE/attention source SHA changed")
    for _, rope, _, _ in candidates:
        if (
            "forward" in rope.__dict__
            or pathlib.Path(type(rope).forward.__code__.co_filename).resolve()
            != root / "positional_encodings.py"
        ):
            raise RuntimeError("Position encoder already wrapped or class method replaced")
    handle = _Handle(retain_name, set(head_dims))
    triton, forward_kernel, backward_kernel = _get_kernels()

    class _RoPE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, s1, c1, s2, c2):
            batch, height, width, dim = x.shape
            y = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
            bn, ti = (8, 6) if dim <= 64 else (1, 3)
            forward_kernel[
                (triton.cdiv(batch, bn), triton.cdiv(height, ti), triton.cdiv(width, 12))
            ](
                x,
                y,
                s1,
                c1,
                s2,
                c2,
                batch,
                height,
                width,
                dim,
                *x.stride(),
                BN=bn,
                TI=ti,
                enable_fp_fusion=False,
            )
            ctx.save_for_backward(s1, c1, s2, c2)
            ctx.shape = tuple(x.shape)
            handle.hits["private_forward"] += 1
            return y

        @staticmethod
        def backward(ctx, gradient):
            if torch.is_grad_enabled():
                raise RuntimeError("Higher-order gradients were not implemented or validated")
            if gradient.dtype != torch.float32 or gradient.device != device:
                raise RuntimeError("Unexpected incoming RoPE VJP dtype/device")
            batch, height, width, dim = ctx.shape
            dx = torch.empty(ctx.shape, dtype=gradient.dtype, device=gradient.device)
            bn, ti = (8, 6) if dim <= 64 else (1, 3)
            backward_kernel[
                (triton.cdiv(batch, bn), triton.cdiv(height, ti), triton.cdiv(width, 12))
            ](
                gradient,
                dx,
                *ctx.saved_tensors,
                batch,
                height,
                width,
                dim,
                *gradient.stride(),
                BN=bn,
                TI=ti,
                enable_fp_fusion=False,
            )
            handle.hits["private_backward"] += 1
            return dx, None, None, None, None

    def observer_present(module):
        if any(
            bool(getattr(module, key, {}))
            for key in (
                "_forward_hooks",
                "_forward_pre_hooks",
                "_backward_hooks",
                "_backward_pre_hooks",
            )
        ):
            return True
        registry = torch.nn.modules.module
        return any(
            bool(getattr(registry, key, {}))
            for key in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
                "_global_backward_pre_hooks",
            )
        )

    def wrapper(original, name, dim, shape):
        @functools.wraps(original)
        def forward(rope, x):
            valid = (
                handle.active
                and name != retain_name
                and rope.training
                and torch.is_grad_enabled()
                and x.requires_grad
                and x.device == device
                and x.dtype == torch.float32
                and tuple(x.shape[1:]) == tuple(shape) + (dim,)
                and rope.dim1_size == rope.dim2_size == dim // 4
                and not torch.is_autocast_enabled("npu")
                and not observer_present(rope)
            )
            if not valid:
                handle.hits["real_original_forward"] += 1
                return original(x)
            constants = []
            for attribute in ("sin1", "cos1", "sin2", "cos2"):
                value = getattr(rope, attribute)
                if (
                    value.requires_grad
                    or value.dtype != torch.float32
                    or tuple(value.shape) != tuple(shape) + (dim // 4,)
                    or not value.is_contiguous()
                ):
                    raise RuntimeError("RoPE constant contract changed")
                value = value.to(x)
                setattr(rope, attribute, value)  # Same ordinary-attribute move as the original.
                constants.append(value)
            return _RoPE.apply(x, *constants)

        return forward

    before = tuple(id(p) for p in parameters), tuple(model.state_dict().keys())
    try:
        for name, rope, dim, shape in candidates:
            rope.forward = types.MethodType(wrapper(rope.forward, name, dim, shape), rope)
            handle.originals.append(rope)
        after = tuple(id(p) for p in model.parameters()), tuple(model.state_dict().keys())
        if after != before:
            raise RuntimeError("Parameter identity/state_dict contract changed")
    except BaseException:
        handle.uninstall()
        raise
    return handle
