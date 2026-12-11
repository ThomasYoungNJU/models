"""Correct bounded segmentation seed for KernelGen; not installed."""

import struct
import torch
import triton
import triton.language as tl


@triton.jit
def _compute(T, META, TOTAL: tl.constexpr, NT: tl.constexpr, OP: tl.constexpr, B: tl.constexpr):
    NP = tl.num_programs(0)
    for bid in range(tl.program_id(0), TOTAL, NP):
        lo = 0
        hi = NT
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            prefix = tl.load(META + mid * 7 + 5)
            le = prefix <= bid
            lo = tl.where(le, mid, lo)
            hi = tl.where(le, hi, mid)
        row = META + lo * 7
        xp = tl.load(row + 0).to(tl.pointer_type(tl.float32))
        yp = tl.load(row + 1).to(tl.pointer_type(tl.float32))
        zp = tl.load(row + 2).to(tl.pointer_type(tl.float32))
        op = tl.load(row + 3).to(tl.pointer_type(tl.float32))
        n = tl.load(row + 4)
        begin = tl.load(row + 5)
        v = tl.load(row + 6).to(tl.int32).to(tl.float32, bitcast=True)
        i = (bid - begin).to(tl.int32) * B + tl.arange(0, B)
        m = i < n.to(tl.int32)
        x = tl.load(xp + i, mask=m, other=0.0, eviction_policy="evict_last")
        if OP == 0:
            r = x + v
        elif OP == 1:
            r = x * v
        elif OP == 2:
            r = x / v
        elif OP == 3:
            y = tl.load(yp + i, mask=m, other=0.0, eviction_policy="evict_last")
            r = tl.where(v < 0.5, x + v * (y - x), y - (1.0 - v) * (y - x))
        elif OP == 4:
            y = tl.load(yp + i, mask=m, other=0.0, eviction_policy="evict_last")
            z = tl.load(zp + i, mask=m, other=1.0, eviction_policy="evict_last")
            r = x + v * (y * z)
        elif OP == 5:
            y = tl.load(yp + i, mask=m, other=0.0, eviction_policy="evict_last")
            z = tl.load(zp + i, mask=m, other=1.0, eviction_policy="evict_last")
            r = x + v * (y / z)
        else:
            r = tl.sqrt(x)
        tl.store(op + i, r, mask=m, eviction_policy="evict_last")


def run(op, tensors, other=None, third=None, scalar=1.0, values=None, alpha=1.0):
    code = {"add": 0, "mul": 1, "div": 2, "lerp": 3, "addcmul": 4, "addcdiv": 5, "sqrt": 6}[op]
    if not tensors:
        return [] if code == 6 else None
    outputs = [torch.empty_like(x) for x in tensors] if code == 6 else tensors
    rows = []
    blocks = 0
    B = 4096
    for j, x in enumerate(tensors):
        y = other[j] if other is not None else x
        z = third[j] if third is not None else x
        assert (
            all(
                t.dtype == torch.float32
                and t.device == x.device
                and t.is_contiguous()
                and t.shape == x.shape
                for t in (x, y, z)
            )
            and x.device.type != "cpu"
        )
        v = values[j] if values is not None else scalar
        bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        rows.append(
            [
                x.data_ptr(),
                y.data_ptr(),
                z.data_ptr(),
                outputs[j].data_ptr(),
                x.numel(),
                blocks,
                bits,
            ]
        )
        blocks += triton.cdiv(x.numel(), B)
    meta = torch.tensor(rows, device=tensors[0].device, dtype=torch.int64)
    grid = max(1, min(65535, blocks))
    num_warps = 4 if code in (0, 1, 2, 6) else 8
    _compute[(grid,)](
        tensors[0], meta, blocks, len(tensors), code, B, num_warps=num_warps, enable_fp_fusion=False
    )
    return outputs if code == 6 else None
