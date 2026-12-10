"""Strict model-only FP32 pointwise kernels (optimized): addcdiv_ + softplus_backward.

Optimizations over the semantic seed:
  * value / beta / threshold / N are runtime scalars -> no recompilation per optimizer step.
  * Grid-stride loop keeps grid <= 65535 (Ascend coreDim limit) for any numel.
  * Fixed UB-bounded BLOCK_SIZE (48KB working set, double-buffer safe in 192KB UB).
  * Flat contiguous indexing, streaming eviction hints, in-place single pass.
  * enable_fp_fusion=False preserved for strict FP32 semantics.
"""
import torch
import triton
import triton.language as tl

_MAX_GRID = 65535
_ADD_BLOCK = 4096
_SOFT_BLOCK = 4096
_NUM_WARPS = 4
_NUM_STAGES = 2


@triton.jit
def _addcdiv_kernel(X, Y, Z, N, V, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, step):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N
        x = tl.load(X + offs, mask=m, other=0.0, eviction_policy="evict_first")
        y = tl.load(Y + offs, mask=m, other=0.0, eviction_policy="evict_first")
        z = tl.load(Z + offs, mask=m, other=1.0, eviction_policy="evict_first")
        tl.store(X + offs, x + V * (y / z), mask=m)


@triton.jit
def _softplus_backward_kernel(G, X, Y, N, BETA, THRESHOLD, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    for start in range(pid * BLOCK, N, step):
        offs = start + tl.arange(0, BLOCK)
        m = offs < N
        g = tl.load(G + offs, mask=m, other=0.0, eviction_policy="evict_first")
        x = tl.load(X + offs, mask=m, other=0.0, eviction_policy="evict_first")
        v = x * BETA
        s = 1.0 / (1.0 + tl.exp(-v))
        tl.store(Y + offs, tl.where(v > THRESHOLD, g, g * s), mask=m)


def addcdiv_(inp, tensor1, tensor2, value=1.0):
    assert (
        inp.dtype == torch.float32
        and inp.is_contiguous()
        and inp.device.type != "cpu"
        and all(
            t.dtype == torch.float32
            and t.device == inp.device
            and t.is_contiguous()
            and t.numel() == inp.numel()
            for t in (tensor1, tensor2)
        )
    ), "addcdiv_: fp32 / non-CPU / contiguous / same-numel operands required"
    n = inp.numel()
    if n == 0:
        return inp
    grid = (min(_MAX_GRID, triton.cdiv(n, _ADD_BLOCK)),)
    _addcdiv_kernel[grid](
        inp,
        tensor1,
        tensor2,
        n,
        value,
        BLOCK=_ADD_BLOCK,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        enable_fp_fusion=False,
    )
    return inp


def softplus_backward(grad_output, self, beta=1.0, threshold=20.0):
    assert (
        self.dtype == torch.float32
        and grad_output.dtype == self.dtype
        and self.device == grad_output.device
        and self.is_contiguous()
        and grad_output.is_contiguous()
        and self.device.type != "cpu"
        and self.numel() == grad_output.numel()
    ), "softplus_backward: fp32 / non-CPU / contiguous / same-numel operands required"
    n = self.numel()
    y = torch.empty_like(self)
    if n == 0:
        return y
    grid = (min(_MAX_GRID, triton.cdiv(n, _SOFT_BLOCK)),)
    _softplus_backward_kernel[grid](
        grad_output,
        self,
        y,
        n,
        float(beta),
        float(threshold),
        BLOCK=_SOFT_BLOCK,
        num_warps=_NUM_WARPS,
        num_stages=_NUM_STAGES,
        enable_fp_fusion=False,
    )
    return y