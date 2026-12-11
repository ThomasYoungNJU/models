"""Index-only NHWC-storage -> contiguous NCHW before native ConvTranspose."""

import collections

import torch
import triton
import triton.language as tl

HITS = collections.Counter()


@triton.jit
def transpose(X, Y, L: tl.constexpr, C: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    valid = (row[:, None] < L) & (col[None, :] < C)
    v = tl.load(X + row[:, None] * C + col[None, :], valid, other=0)
    tl.store(Y + col[None, :] * L + row[:, None], v, valid)


def pack(x):
    assert x.shape == (1, 96, 360, 720) and x.stride() == (24883200, 1, 69120, 96)
    assert x.dtype == torch.float32 and x.device.type == "musa"
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    transpose[(triton.cdiv(360 * 720, 64), triton.cdiv(96, 32))](
        x, y, 360 * 720, 96, 64, 32, num_warps=4
    )
    HITS["transpose"] += 1
    return y


def install(model):
    handles = []
    for m in model.dec.final_proj_list:
        assert type(m) is torch.nn.ConvTranspose2d and not m._forward_pre_hooks

        def hook(mod, args):
            x = args[0]
            if (
                mod.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or x.device.type != "musa"
                or tuple(x.shape) != (1, 96, 360, 720)
                or x.stride() != (24883200, 1, 69120, 96)
            ):
                return args
            return (pack(x), *args[1:])

        handles.append(m.register_forward_pre_hook(hook))
    return {
        "strategy": "exact transpose prepack before same native ConvTranspose2d; weights and backend settings unchanged",
        "modules": 6,
        "FlagGems_credit": False,
    }
