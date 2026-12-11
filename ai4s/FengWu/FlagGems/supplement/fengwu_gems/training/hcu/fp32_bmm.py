"""Isolated standard-FP32 strided BLAS trial, not XF32/TF32/packed transport.

Only a private handle is touched. Public tensors and copied operands retain
every FP32 bit, compute/output are F32, private math_mode is read back as 0.
Vendor BLAS receives NO FlagGems/project-kernel coverage credit. No deployment
or scientific qualification follows from the ABI/mode setters succeeding.
"""

import atexit
import ctypes as C
import hashlib
import json
from pathlib import Path

import torch
from torch.autograd.function import once_differentiable

LIB = None
HANDLES = {}
SELECTION = None
HITS = {"native_F32": 0, "original_FG": 0}


def signature(a, b):
    return (tuple(a.shape), tuple(a.stride()), tuple(b.shape), tuple(b.stride()))


def configure(exact_only=False):
    global SELECTION
    path = Path(__file__).with_name("bmm_shapes.json")
    data = json.loads(path.read_text())
    assert data["state"] == "passed"
    selected = [
        row for row in data["selection"] if not exact_only or row["comparison"]["max_abs"] == 0
    ]
    SELECTION = {
        (
            tuple(row["tensors"][0][0]),
            tuple(row["tensors"][0][1]),
            tuple(row["tensors"][1][0]),
            tuple(row["tensors"][1][1]),
        )
        for row in selected
    }
    assert SELECTION, "No qualified and useful matrix component"
    return {
        "selection_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "selected": selected,
        "exact_only": exact_only,
        "private_math_mode": 0,
        "vendor_BLAS_not_FG_credit": True,
        "hits": HITS,
    }


def checked(status, operation):
    if status:
        raise RuntimeError(f"{operation}: rocBLAS status {status}")


def library():
    global LIB
    if LIB is None:
        lib = C.CDLL("/opt/dtk/lib/librocblas.so")
        vp = C.c_void_p
        i = C.c_int
        s = C.c_int64
        lib.rocblas_create_handle.argtypes = [C.POINTER(vp)]
        lib.rocblas_destroy_handle.argtypes = [vp]
        lib.rocblas_set_stream.argtypes = [vp, vp]
        lib.rocblas_set_math_mode.argtypes = [vp, i]
        lib.rocblas_get_math_mode.argtypes = [vp, C.POINTER(i)]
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
        for name in (
            "rocblas_create_handle",
            "rocblas_destroy_handle",
            "rocblas_set_stream",
            "rocblas_set_math_mode",
            "rocblas_get_math_mode",
            "rocblas_gemm_strided_batched_ex",
        ):
            getattr(lib, name).restype = i
        LIB = lib
    return LIB


def handle():
    assert torch.cuda.device_count() == 1 and torch.cuda.current_device() == 0
    stream = torch.cuda.current_stream().cuda_stream
    if stream not in HANDLES:
        lib = library()
        h = C.c_void_p()
        checked(lib.rocblas_create_handle(C.byref(h)), "private create")
        try:
            checked(lib.rocblas_set_stream(h, C.c_void_p(stream)), "private stream")
            checked(lib.rocblas_set_math_mode(h, 0), "private standard-F32 mode")
            mode = C.c_int(-1)
            checked(lib.rocblas_get_math_mode(h, C.byref(mode)), "read private mode")
            assert mode.value == 0
        except BaseException:
            lib.rocblas_destroy_handle(h)
            raise
        HANDLES[stream] = h
    return HANDLES[stream]


def close():
    if LIB is not None:
        for h in HANDLES.values():
            LIB.rocblas_destroy_handle(h)
        HANDLES.clear()


atexit.register(close)


def run(a, b):
    assert a.ndim == b.ndim == 3 and a.dtype == b.dtype == torch.float32 and a.device == b.device
    assert a.device.type == "cuda" and a.shape[0] == b.shape[0] and a.shape[2] == b.shape[1]
    assert (
        not torch.backends.cuda.matmul.allow_tf32
        and torch.get_float32_matmul_precision() == "highest"
    )
    batch, m, k = a.shape
    n = b.shape[2]
    # These are ordinary exact FP32 copies only, included in every timed call.
    ap = a.contiguous()
    bp = b.contiguous()
    output = torch.empty((batch, m, n), device=a.device, dtype=torch.float32)
    lib = library()
    h = handle()
    vp = C.c_void_p
    alpha = C.c_float(1.0)
    beta = C.c_float(0.0)
    ptr = vp(output.data_ptr())
    checked(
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
        "standard-F32 strided batched GEMM",
    )
    assert not torch.backends.cuda.matmul.allow_tf32
    return output


def product(a, b):
    if signature(a, b) in SELECTION:
        HITS["native_F32"] += 1
        return run(a, b)
    HITS["original_FG"] += 1
    return torch.bmm(a, b)


class Matmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        ctx.set_materialize_grads(False)
        return product(a, b)

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        if gradient is None:
            return None, None
        a, b = ctx.saved_tensors
        ga = product(gradient, b.transpose(-2, -1)) if ctx.needs_input_grad[0] else None
        gb = product(a.transpose(-2, -1), gradient) if ctx.needs_input_grad[1] else None
        return ga, gb


def attention_matmul(a, b):
    assert SELECTION is not None and a.ndim == b.ndim == 4 and a.shape[:2] == b.shape[:2]
    batch = a.shape[0] * a.shape[1]
    m, k = a.shape[-2:]
    n = b.shape[-1]
    # Same reshape/copy boundary as the original four-dimensional matmul. No
    # hidden host work, new precision or detached gradient path is introduced.
    return Matmul.apply(a.reshape(batch, m, k), b.reshape(batch, k, n)).view(*a.shape[:2], m, n)
