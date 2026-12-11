"""Isolated private-BLAS-handle XF32, with explicit FP32 RNE producers.

No global Torch precision setting changes. Inputs, packed transport, FP32
accumulation and outputs are all FP32. Vendor GEMM is NOT FlagGems coverage.
No scientific/device qualification is inferred from a successful mode setter.
"""

import atexit
import collections
import ctypes as C

import torch
import triton
import triton.language as tl

from . import private_blas as blaspacked
from .scaled_rne import rne

HITS = collections.Counter()
HANDLES = {}
CACHE = {}
STATIC_POINTERS = set()


def handle():
    assert torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0
    stream = torch.cuda.current_stream().cuda_stream
    if stream not in HANDLES:
        lib = blaspacked.library()
        vp = C.c_void_p
        lib.rocblas_set_math_mode.argtypes = [vp, C.c_int]
        lib.rocblas_set_math_mode.restype = C.c_int
        lib.rocblas_get_math_mode.argtypes = [vp, C.POINTER(C.c_int)]
        lib.rocblas_get_math_mode.restype = C.c_int
        h = vp()
        blaspacked.checked(lib.rocblas_create_handle(C.byref(h)), "private create_handle")
        try:
            blaspacked.checked(lib.rocblas_set_stream(h, vp(stream)), "private set_stream")
            blaspacked.checked(lib.rocblas_set_math_mode(h, 1), "private XF32 mode")
            mode = C.c_int(-1)
            blaspacked.checked(lib.rocblas_get_math_mode(h, C.byref(mode)), "get private XF32 mode")
            assert mode.value == 1, ("XF32 mode did not take effect", mode.value)
        except BaseException:
            lib.rocblas_destroy_handle(h)
            raise
        HANDLES[stream] = h
    return HANDLES[stream]


def close():
    if blaspacked._LIB is not None:
        for h in HANDLES.values():
            blaspacked._LIB.rocblas_destroy_handle(h)
        HANDLES.clear()


atexit.register(close)


@triton.jit
def pack_kernel(
    X,
    Y,
    F,
    R: tl.constexpr,
    COLS: tl.constexpr,
    SB: tl.constexpr,
    SR: tl.constexpr,
    SC: tl.constexpr,
    T: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < R * COLS
    x = tl.load(X + b * SB + (i // COLS) * SR + (i % COLS) * SC, valid, other=0.0)
    rounded = rne(x)
    bad = valid & ((tl.abs(x) == float("inf")) | (x != x) | (tl.abs(rounded) == float("inf")))
    if tl.max(bad.to(tl.int32), 0) > 0:
        tl.atomic_or(F + b, 1)
    tl.store(Y + b * R * COLS + i, rounded, valid)


@triton.jit
def bias_kernel(Y, Bias, M: tl.constexpr, N: tl.constexpr, T: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < M * N
    value = tl.load(Y + i, valid, other=0.0) + tl.load(Bias + i % N, valid, other=0.0)
    tl.store(Y + i, value, valid)


def pack(x, cache=False):
    try:
        key = (x.data_ptr(), x._version, tuple(x.shape), tuple(x.stride())) if cache else None
    except RuntimeError:
        key = None
        cache = False
    if cache and key in CACHE:
        return CACHE[key][1]
    batch = x.shape[0] if x.ndim == 3 else 1
    r, c = x.shape[-2:]
    stride = (0, *x.stride()) if x.ndim == 2 else x.stride()
    y = torch.empty((batch, r, c), device=x.device, dtype=torch.float32)
    flag = torch.zeros((batch,), device=x.device, dtype=torch.int32)
    pack_kernel[(triton.cdiv(r * c, 2048), batch)](
        x, y, flag, r, c, *stride, 2048, num_warps=4, enable_fp_fusion=False
    )
    value = (y, flag)
    if cache:
        CACHE[key] = (x, value)
    return value


def run(a, b, bias=None, tile=None, metadata=False, batched=False):
    assert not torch.is_grad_enabled() and a.dtype == b.dtype == torch.float32
    assert (
        a.device == b.device and a.device.type == "cuda" and a.ndim == b.ndim and a.ndim in (2, 3)
    )
    batch = a.shape[0] if a.ndim == 3 else 1
    m, k = a.shape[-2:]
    n = b.shape[-1]
    assert b.shape[-2] == k and (a.ndim == 2 or b.shape[0] == batch)
    assert bias is None or (
        bias.shape == (n,)
        and bias.dtype == a.dtype
        and bias.device == a.device
        and bias.stride() == (1,)
    )
    ap, fa = pack(a)
    bp, fb = pack(b, cache=b.data_ptr() in STATIC_POINTERS)
    if bool(fa.cpu().numpy().any()) or bool(fb.cpu().numpy().any()):
        HITS["nonfinite_IEEE_FG_fallback"] += 1
        out = (
            torch.bmm(a, b)
            if a.ndim == 3
            else torch.mm(a, b)
            if bias is None
            else torch.addmm(bias, a, b)
        )
        return (out, None, fa, fb) if metadata else out
    original = torch.backends.cuda.matmul.allow_tf32
    assert original is False, "This test must not inherit a changed native Torch mode"
    lib = blaspacked.library()
    h = handle()
    out = torch.empty((*a.shape[:-1], n), device=a.device, dtype=torch.float32)
    alpha = C.c_float(1.0)
    beta = C.c_float(0.0)
    if batched and a.ndim == 3:
        # ABI verified from the installed rocblas-functions.h, including
        # 64-bit element strides. One native launch dispatches all heads or
        # windows; do not change the global Torch mode or loop per tiny batch.
        vp = C.c_void_p
        i = C.c_int
        s = C.c_int64
        lib.rocblas_gemm_strided_batched_ex.argtypes = [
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
            s,
            vp,
            i,
            i,
            s,
            vp,
            vp,
            i,
            i,
            s,
            vp,
            i,
            i,
            s,
            i,
            i,
            i,
            i,
            C.c_uint32,
        ]
        lib.rocblas_gemm_strided_batched_ex.restype = i
        ptr = vp(out.data_ptr())
        blaspacked.checked(
            lib.rocblas_gemm_strided_batched_ex(
                h,
                111,
                111,
                n,
                m,
                k,
                C.byref(alpha),
                vp(bp.data_ptr()),
                151,
                n,
                k * n,
                vp(ap.data_ptr()),
                151,
                k,
                m * k,
                C.byref(beta),
                ptr,
                151,
                n,
                m * n,
                ptr,
                151,
                n,
                m * n,
                batch,
                151,
                0,
                0,
                0,
            ),
            "private XF32 strided batched F32 GEMM",
        )
        HITS["vendor_strided_batch_calls_not_FG"] += 1
    else:
        for j in range(batch):
            ptr = C.c_void_p(out.data_ptr() + j * m * n * 4)
            blaspacked.checked(
                lib.rocblas_gemm_ex(
                    h,
                    111,
                    111,
                    n,
                    m,
                    k,
                    C.byref(alpha),
                    C.c_void_p(bp.data_ptr() + j * k * n * 4),
                    151,
                    n,
                    C.c_void_p(ap.data_ptr() + j * m * k * 4),
                    151,
                    k,
                    C.byref(beta),
                    ptr,
                    151,
                    n,
                    ptr,
                    151,
                    n,
                    151,
                    0,
                    0,
                    0,
                ),
                "private XF32 F32 GEMM",
            )
    kernel = None
    if bias is not None:
        kernel = bias_kernel[(triton.cdiv(m * n, 2048),)](
            out, bias, m, n, 2048, num_warps=4, enable_fp_fusion=False
        )
    assert torch.backends.cuda.matmul.allow_tf32 is original
    HITS["vendor_XF32_calls_not_FG"] += batch
    return (out, kernel, fa, fb) if metadata else out
