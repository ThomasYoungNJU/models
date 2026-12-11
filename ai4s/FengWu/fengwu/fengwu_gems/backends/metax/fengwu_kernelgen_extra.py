# KernelGen supplementary candidates; backend-local validated contracts only.
"""Local single-input dense copy adaptation of KernelGen cat v3; exact MetaX contract only."""

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK": 2048}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK": 4096}, num_warps=8, num_stages=4),
    ],
    key=["N"],
)
@triton.jit
def _kgx__to_copycopy_dense(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + idx, mask=idx < N, other=0.0)
    tl.store(Y + idx, value, mask=idx < N)


def _kgx__to_copyrun(
    x,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    non_blocking=False,
    memory_format=None,
):
    assert tuple(x.shape) == (1, 96, 360, 720) and tuple(x.stride()) == (96, 1, 69120, 96)
    assert (
        x.dtype == torch.float32
        and x.storage_offset() == 0
        and x.is_contiguous(memory_format=torch.channels_last)
    )
    assert (
        dtype in (None, torch.float32)
        and layout in (None, torch.strided)
        and (device in (None, x.device))
        and (pin_memory is None)
        and (not non_blocking)
        and (memory_format is torch.channels_last)
    )
    out = torch.empty_like(x, memory_format=torch.channels_last)
    with getattr(torch, x.device.type).device(x.device):
        _kgx__to_copycopy_dense[lambda meta: (triton.cdiv(x.numel(), meta["BLOCK"]),)](
            x, out, x.numel()
        )
    return out
