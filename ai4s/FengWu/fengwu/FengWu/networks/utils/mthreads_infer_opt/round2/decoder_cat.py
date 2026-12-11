"""Index-only decoder skip concatenation, including projected strided input."""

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
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    A1: tl.constexpr,
    A2: tl.constexpr,
    A3: tl.constexpr,
    B1: tl.constexpr,
    B2: tl.constexpr,
    B3: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < H * W * C * 2
    c = i % (2 * C)
    sp = i // (2 * C)
    h = sp // W
    w = sp % W
    a = tl.load(A + h * A1 + w * A2 + c * A3, valid & (c < C), other=0)
    b = tl.load(B + h * B1 + w * B2 + (c - C) * B3, valid & (c >= C), other=0)
    tl.store(Y + i, tl.where(c < C, a, b), valid)


def run(a, b):
    assert (
        a.shape == b.shape
        and a.shape[0] == 1
        and a.dtype == b.dtype == torch.float32
        and a.device == b.device
        and a.device.type == "musa"
    )
    _, h, w, c = a.shape
    y = torch.empty((1, h, w, c * 2), dtype=a.dtype, device=a.device)
    kernel[(triton.cdiv(y.numel(), 2048),)](
        a, b, y, h, w, c, *a.stride()[1:], *b.stride()[1:], 2048, num_warps=4
    )
    HITS[(h, w, c)] += 1
    return y


def install(model):
    modules = []
    for name, m in model.named_modules():
        if type(m).__name__ != "Transformer_Decoder":
            continue
        assert not m._forward_hooks and not m._forward_pre_hooks
        prior = m.forward

        def forward(self, x, down, prior=prior):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or x.device.type != "musa"
                or x.shape[0] != 1
            ):
                return prior(x, down)
            for i, layer in enumerate(self.layers_up):
                x = run(x, down[len(down) - 1 - i])
                x = self.concat_back_dim[i](x)
                x = layer(x)
            return self.norm_up(x)

        m.forward = types.MethodType(forward, m)
        modules.append(name)
    assert len(modules) == 6
    return {
        "strategy": "exact decoder skip concat, original concat_back_dim, layers and norm unchanged",
        "modules": modules,
        "FlagGems_credit": False,
    }
