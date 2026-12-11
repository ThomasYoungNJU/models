"""Isolated TF32-RNE transport with installed BLAS FP32 accumulation.

The original/public tensors and outputs remain FP32. Packing must represent
the RNE-rounded values exactly; unsupported ranges use the original FG call.
This is not native TF32 and not an FP16 model. BLAS math itself earns no
FlagGems/project-kernel coverage credit. Every range check and transfer is
inside the measured invocation, not silently moved to preparation.
"""

import atexit
import collections
import ctypes as C

import torch
import triton
import triton.language as tl

from . import scaled_rne as fastpacked

HITS = collections.Counter()
_LIB = None
_HANDLES = {}


def checked(status, operation):
    if status:
        raise RuntimeError(f"{operation} returned rocBLAS status {status}")


def library():
    global _LIB
    if _LIB is None:
        lib = C.CDLL("/opt/dtk/lib/librocblas.so")
        vp = C.c_void_p
        i = C.c_int
        lib.rocblas_create_handle.argtypes = [C.POINTER(vp)]
        lib.rocblas_destroy_handle.argtypes = [vp]
        lib.rocblas_set_stream.argtypes = [vp, vp]
        lib.rocblas_gemm_ex.argtypes = [
            vp,
            i,
            i,
            i,
            i,
            i,
            vp,
            vp,
            i,
            i,
            vp,
            i,
            i,
            vp,
            vp,
            i,
            i,
            vp,
            i,
            i,
            i,
            i,
            i,
            C.c_uint32,
        ]
        for name in (
            "rocblas_create_handle",
            "rocblas_destroy_handle",
            "rocblas_set_stream",
            "rocblas_gemm_ex",
        ):
            getattr(lib, name).restype = i
        _LIB = lib
    return _LIB


def handle():
    assert torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0
    stream = torch.cuda.current_stream().cuda_stream
    if stream not in _HANDLES:
        h = C.c_void_p()
        checked(library().rocblas_create_handle(C.byref(h)), "create_handle")
        checked(library().rocblas_set_stream(h, C.c_void_p(stream)), "set_stream")
        _HANDLES[stream] = h
    return _HANDLES[stream]


def close():
    if _LIB is not None:
        for h in _HANDLES.values():
            _LIB.rocblas_destroy_handle(h)
        _HANDLES.clear()


atexit.register(close)


@triton.jit
def rescale(
    Y,
    SA,
    SB,
    Bias,
    M: tl.constexpr,
    N: tl.constexpr,
    BIAS: tl.constexpr,
    TILE: tl.constexpr,
    FAST: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    y = tl.load(Y + b * M * N + i, i < M * N, other=0.0)
    if FAST:
        ia = (0x7F000000 - tl.load(SA + b).to(tl.uint32, bitcast=True)).to(tl.float32, bitcast=True)
        ib = (0x7F000000 - tl.load(SB + b).to(tl.uint32, bitcast=True)).to(tl.float32, bitcast=True)
        y = (y * ia) * ib
    else:
        y = (y / tl.load(SA + b)) / tl.load(SB + b)
    if BIAS:
        y = y + tl.load(Bias + i % N, i < M * N, other=0.0)
    tl.store(Y + b * M * N + i, y, i < M * N)


def run(a, b, bias=None, tile=None, metadata=False, rescale_mul=False):
    assert not torch.is_grad_enabled() and a.dtype == b.dtype == torch.float32
    assert (
        a.device == b.device and a.device.type == "cuda" and a.ndim == b.ndim and a.ndim in (2, 3)
    )
    batch = a.shape[0] if a.ndim == 3 else 1
    m, k = a.shape[-2:]
    n = b.shape[-1]
    assert b.shape[-2] == k and (a.ndim == 2 or b.shape[0] == batch)
    if bias is not None:
        assert (
            bias.device == a.device
            and bias.dtype == a.dtype
            and bias.shape == (n,)
            and bias.stride() == (1,)
        )
    ah, sa, fa = fastpacked.pack(a)
    bh, sb, fb = fastpacked.pack(b, cache=b.data_ptr() in fastpacked.STATIC_POINTERS)
    safe = not bool(fa.cpu().numpy().any()) and not bool(fb.cpu().numpy().any())
    if not safe:
        HITS["range_IEEE_FG_fallback"] += 1
        y = (
            torch.bmm(a, b)
            if a.ndim == 3
            else torch.mm(a, b)
            if bias is None
            else torch.addmm(bias, a, b)
        )
        return (y, None, fa, fb) if metadata else y
    y = torch.empty((*a.shape[:-1], n), device=a.device, dtype=torch.float32)
    h = handle()
    lib = library()
    alpha = C.c_float(1.0)
    beta = C.c_float(0.0)
    # Row-major C=A@B is column-major C^T=B^T@A^T. No output transpose.
    for j in range(batch):
        yp = C.c_void_p(y.data_ptr() + j * m * n * 4)
        checked(
            lib.rocblas_gemm_ex(
                h,
                111,
                111,
                n,
                m,
                k,
                C.byref(alpha),
                C.c_void_p(bh.data_ptr() + j * k * n * 2),
                150,
                n,
                C.c_void_p(ah.data_ptr() + j * m * k * 2),
                150,
                k,
                C.byref(beta),
                yp,
                151,
                n,
                yp,
                151,
                n,
                151,
                0,
                0,
                0,
            ),
            "gemm_ex(F16,F16,F32,F32)",
        )
    kernel = rescale[(triton.cdiv(m * n, 2048), batch)](
        y,
        sa,
        sb,
        y if bias is None else bias,
        m,
        n,
        bias is not None,
        2048,
        rescale_mul,
        num_warps=4,
        enable_fp_fusion=False,
    )
    HITS["native_BLAS_calls_not_FG"] += batch
    HITS["rescale_project_math_success"] += 1
    return (y, kernel, fa, fb) if metadata else y


def run_mul(a, b, bias=None, tile=None, metadata=False):
    return run(a, b, bias, tile, metadata, rescale_mul=True)
