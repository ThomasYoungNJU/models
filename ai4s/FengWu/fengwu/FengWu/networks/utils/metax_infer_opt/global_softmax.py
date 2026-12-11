"""Finite true FP32 global-row softmax tuning. Private, not FG credit."""

import json
import pathlib

import numpy as np
import torch
import triton
import triton.language as tl

CAPTURE = None
CAPTURING = False
WARPS = None
REPORT = []


@triton.jit
def kernel(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    x = tl.load(X + row * N + i, i < N, other=-float("inf"))
    p = tl.exp(x - tl.max(x, 0))
    y = p / tl.sum(p, 0)
    tl.store(Y + row * N + i, y, i < N)


def run(x, warps):
    assert x.shape == (1, 6, 16200, 16200) and x.dtype == torch.float32 and x.is_contiguous()
    y = torch.empty_like(x)
    kernel[(6 * 16200,)](x, y, 16200, 16384, num_warps=warps)
    return y


def install():
    original = torch.nn.Softmax.forward

    def forward(self, x):
        global CAPTURE
        valid = (
            self.dim in [-1, 3]
            and tuple(x.shape) == (1, 6, 16200, 16200)
            and x.dtype == torch.float32
            and x.device.type == "cuda"
            and x.is_contiguous()
        )
        if valid:
            if CAPTURING and CAPTURE is None and not torch.compiler.is_compiling():
                CAPTURE = x.clone()
            if WARPS is not None:
                return run(x, WARPS)
        return original(self, x)

    torch.nn.Softmax.forward = forward


def micro(directory):
    global CAPTURE, WARPS
    assert CAPTURE is not None
    x = CAPTURE

    def bench(fn):
        for _ in range(2):
            y = fn()
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            y = fn()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        return sorted(times)[2], y

    refms, ref = bench(lambda: torch.softmax(x, -1))
    a = ref.cpu().numpy().reshape(-1, 16200)
    del ref
    for warps in [4, 8, 16]:
        row = {
            "warps": warps,
            "reference_fg_ms": refms,
            "input_dtype": str(x.dtype),
            "shape": list(x.shape),
        }
        try:
            ms, out = bench(lambda warps=warps: run(x, warps))
            b = out.cpu().numpy().reshape(-1, 16200)
            total = 0.0
            norm = 0.0
            maximum = 0.0
            finite = True
            for start in range(0, a.shape[0], 512):
                aa = a[start : start + 512].astype(np.float64)
                bb = b[start : start + 512].astype(np.float64)
                dif = bb - aa
                total += float(np.square(dif).sum())
                norm += float(np.square(aa).sum())
                maximum = max(maximum, float(abs(dif).max()))
                finite = finite and bool(np.isfinite(bb).all())
            rr = float(np.sqrt(total / max(norm, 1e-300)))
            sum_error = float(abs(b.sum(axis=-1, dtype=np.float64) - 1).max())
            row.update(
                ms=ms,
                rrmse=rr,
                max_abs=maximum,
                finite=finite,
                max_row_sum_error=sum_error,
                speedup=refms / ms,
                comparison="all97200rows x16200 values, chunked float64 accumulation",
            )
            row["selected"] = finite and rr < 1e-5 and sum_error < 2e-6 and row["speedup"] > 1.05
            del b, out
        except Exception:
            import traceback

            row.update(selected=False, error=traceback.format_exc())
        REPORT.append(row)
        (pathlib.Path(directory) / "global_softmax_micro_progress.json").write_text(
            json.dumps(REPORT, indent=2)
        )
        print("[Global FP32 softmax]", row, flush=True)
    choices = [r for r in REPORT if r["selected"]]
    WARPS = min(choices, key=lambda z: z["ms"])["warps"] if choices else None
    CAPTURE = None
    return REPORT
