"""Experimental add+LayerNorm with FP32 residual, guarded inference blocks only.

This does not alter weights or use FP16. Correctness/performance on MUSA must
still pass actual component, four-step, and forty-step checks before deployment.
"""

import collections
import types

import torch
import triton
import triton.language as tl

HITS = collections.Counter()


@triton.jit
def kernel(
    A,
    B,
    W,
    BIAS,
    R,
    Y,
    ROWS: tl.constexpr,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, BC)
    valid = (row[:, None] < ROWS) & (col[None, :] < C)
    a = tl.load(A + row[:, None] * C + col[None, :], valid, other=0).to(tl.float32)
    b = tl.load(B + row[:, None] * C + col[None, :], valid, other=0).to(tl.float32)
    residual = (a + b).to(tl.float32)
    tl.store(R + row[:, None] * C + col[None, :], residual, valid)
    mean = tl.sum(tl.where(col[None, :] < C, residual, 0), 1) / C
    centered = tl.where(col[None, :] < C, residual - mean[:, None], 0)
    variance = tl.sum(centered * centered, 1) / C
    normalized = centered * tl.rsqrt(variance + EPS)[:, None]
    weight = tl.load(W + col, col < C, other=0).to(tl.float32)
    bias = tl.load(BIAS + col, col < C, other=0).to(tl.float32)
    out = normalized * weight[None, :] + bias[None, :]
    tl.store(Y + row[:, None] * C + col[None, :], out, valid)


def run(a, b, norm, br):
    c = a.shape[-1]
    residual = torch.empty_like(a)
    out = torch.empty_like(a)
    rows = a.numel() // c
    kernel[(triton.cdiv(rows, br),)](
        a,
        b,
        norm.weight,
        norm.bias,
        residual,
        out,
        rows,
        c,
        norm.eps,
        br,
        triton.next_power_of_2(c),
        num_warps=4,
        enable_fp_fusion=False,
    )
    HITS[(c, br)] += 1
    return residual, out


def install(model, br=4):
    assert br in (1, 4, 8)
    selected = []
    for name, block in model.named_modules():
        if type(block).__name__ != "Windowattn_block" or name.startswith("enc.enc_list.0."):
            continue
        if (
            not block.pre_norm
            or block.save_attn
            or not isinstance(block.drop_path, torch.nn.Identity)
            or type(block.norm2) is not torch.nn.LayerNorm
            or block.norm2.weight is None
            or block.norm2.bias is None
        ):
            continue
        previous = block.forward

        def forward(self, x, prior=previous):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or x.device.type != "musa"
                or not x.is_contiguous()
                or self.norm2._forward_hooks
                or self.norm2._forward_pre_hooks
                or x.shape[-1] not in (96, 384, 1152)
                or tuple(self.norm2.normalized_shape) != (x.shape[-1],)
            ):
                return prior(x)
            attention, _ = self.attn(self.norm(x))
            if (
                attention.shape != x.shape
                or attention.dtype != x.dtype
                or not attention.is_contiguous()
                or self.norm2.weight.dtype != torch.float32
                or self.norm2.bias.dtype != torch.float32
            ):
                # Reuse this already-computed attention; do not execute it twice.
                residual = x + self.drop_path(attention)
                return residual + self.drop_path(self.mlp(self.norm2(residual)))
            residual, normalized = run(x, attention, self.norm2, br)
            return residual + self.drop_path(self.mlp(normalized))

        block.forward = types.MethodType(forward, block)
        selected.append(name)
    return {
        "strategy": "FP32 residual add + norm2",
        "rows_per_program": br,
        "modules": selected,
        "original_encoder_preserved": True,
        "flaggems_credit": False,
    }
