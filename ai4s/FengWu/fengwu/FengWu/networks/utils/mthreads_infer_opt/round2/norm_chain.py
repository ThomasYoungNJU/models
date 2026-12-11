"""Inference-only carry of exact residual+next-block LayerNorm output."""

import collections
import types

import torch
from utils.mthreads_infer_opt.round2 import selected_norm

CHECKER = None
HITS = collections.Counter()


def add_norm(a, b, norm, name):
    assert a.is_contiguous() and b.is_contiguous() and a.shape == b.shape
    if CHECKER is not None:

        def reference():
            residual = a + b
            return residual, norm(residual)

        CHECKER.check(
            ("chain", name, tuple(a.shape), tuple(a.stride())),
            reference,
            lambda: selected_norm.run(a, b, norm, 4),
            0.0,
        )
    HITS[name] += 1
    return selected_norm.run(a, b, norm, 4)


def install(model):
    assert not model.training
    changed = []
    for name, parent in model.named_modules():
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
        surface = name.startswith("enc.enc_list.0.")

        def forward(self, x, prior=prior, name=name, surface=surface, c=c):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or x.device.type != "musa"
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
                if surface:
                    residual = x + attention
                    mid = b.norm2(residual)
                else:
                    residual, mid = selected_norm.run(x, attention, b.norm2, 4)
                ff = b.mlp(mid)
                if i + 1 < len(self.blocks):
                    x, carry = add_norm(
                        residual, ff, self.blocks[i + 1].norm, name + f".blocks.{i + 1}.norm"
                    )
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
        "strategy": "exact residual add + next block norm carry; existing selected norm2, attention, MLP, down/up and math unchanged",
        "modules": changed,
        "FlagGems_credit": False,
    }
