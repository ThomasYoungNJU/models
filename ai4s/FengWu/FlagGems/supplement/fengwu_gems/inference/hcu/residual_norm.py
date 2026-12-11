"""Inference-only residual/LayerNorm carry, ported from accepted MTT math.

Only the device admission and parent wrapper are new. Original FP32 residual
rounding, LayerNorm epsilon/parameters, attention, MLP and down/up path stay.
The actual HCU device and complete numerical gates must still qualify it.
"""

import collections
import types

import numpy as np
import torch
import triton
from utils.mthreads_infer_opt.round2 import selected_norm

HITS = collections.Counter()
CHECKS = []
_CHECKED = set()


def fused(a, b, norm):
    # Same accepted kernel/arguments; omit only its Python Counter update so
    # Dynamo can trace the mathematical call without instrumentation breaks.
    c = a.shape[-1]
    rows = a.numel() // c
    residual = torch.empty_like(a)
    out = torch.empty_like(a)
    selected_norm.kernel[(triton.cdiv(rows, 4),)](
        a,
        b,
        norm.weight,
        norm.bias,
        residual,
        out,
        rows,
        c,
        norm.eps,
        4,
        triton.next_power_of_2(c),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return residual, out


def add_norm(a, b, norm):
    assert a.is_contiguous() and b.is_contiguous() and a.shape == b.shape
    assert a.dtype == b.dtype == torch.float32 and a.device == b.device and a.device.type == "cuda"
    key = (tuple(a.shape), tuple(a.stride()), norm.eps)
    if not torch.compiler.is_compiling() and key not in _CHECKED:
        ref = a + b
        norm_ref = norm(ref)
        r, n = fused(a, b, norm)
        rc = ref.cpu().numpy()
        ac = r.cpu().numpy()
        nr = norm_ref.cpu().numpy().astype(np.float64)
        nc = n.cpu().numpy().astype(np.float64)
        rr = float(np.sqrt(np.square(nr - nc).sum() / max(np.square(nr).sum(), 1e-300)))
        check = {
            "shape": list(a.shape),
            "residual_bit_equal": bool(np.array_equal(rc, ac)),
            "norm_rrmse": rr,
        }
        CHECKS.append(check)
        assert check["residual_bit_equal"] and rr < 1e-5, check
        _CHECKED.add(key)
    if not torch.compiler.is_compiling():
        HITS[key] += 1
    return fused(a, b, norm)


def install(model):
    changed = []
    for name, parent in model.named_modules():
        # Keep the real surface branch in the original implementation.
        if name.startswith("enc.enc_list.0."):
            continue
        if (
            type(parent).__name__ not in ("BasicLayer", "BasicLayer_up", "Layer")
            or not hasattr(parent, "blocks")
            or len(parent.blocks) < 2
        ):
            continue
        blocks = list(parent.blocks)
        if any(
            type(b).__name__ != "Windowattn_block"
            or not b.pre_norm
            or b.save_attn
            or type(b.drop_path) is not torch.nn.Identity
            for b in blocks
        ):
            continue
        if any(
            type(n) is not torch.nn.LayerNorm
            or n.weight is None
            or n.bias is None
            or n._forward_hooks
            or n._forward_pre_hooks
            for b in blocks
            for n in (b.norm, b.norm2)
        ):
            continue
        c = blocks[0].norm.normalized_shape[0]
        if c not in (96, 384, 1152) or any(
            tuple(n.normalized_shape) != (c,) for b in blocks for n in (b.norm, b.norm2)
        ):
            continue
        if (
            parent._forward_hooks
            or parent._forward_pre_hooks
            or any(
                b._forward_hooks
                or b._forward_pre_hooks
                or b.drop_path._forward_hooks
                or b.drop_path._forward_pre_hooks
                for b in blocks
            )
        ):
            continue
        prior = parent.forward

        def forward(self, x, prior=prior, c=c):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or x.device.type != "cuda"
                or x.shape[0] != 1
                or self._forward_hooks
                or self._forward_pre_hooks
            ):
                return prior(x)
            if any(
                b._forward_hooks
                or b._forward_pre_hooks
                or b.norm._forward_hooks
                or b.norm._forward_pre_hooks
                or b.norm2._forward_hooks
                or b.norm2._forward_pre_hooks
                for b in self.blocks
            ):
                return prior(x)
            if getattr(self, "downsample", None) is not None:
                x = self.downsample(x)
            assert x.is_contiguous() and x.shape[-1] == c
            carry = None
            for i, b in enumerate(self.blocks):
                normalized = b.norm(x) if carry is None else carry
                attention, _ = b.attn(normalized)
                residual, mid = add_norm(x, attention, b.norm2)
                ff = b.mlp(mid)
                if i + 1 < len(self.blocks):
                    x, carry = add_norm(residual, ff, self.blocks[i + 1].norm)
                else:
                    x = residual + ff
                    carry = None
            if getattr(self, "upsample", None) is not None:
                x = self.upsample(x)
            return x

        parent.forward = types.MethodType(forward, parent)
        changed.append({"module": name, "width": c, "edges": len(blocks) - 1})
    assert changed
    return {
        "strategy": "FP32 residual + LayerNorm carry, original surface branch retained",
        "modules": changed,
    }
