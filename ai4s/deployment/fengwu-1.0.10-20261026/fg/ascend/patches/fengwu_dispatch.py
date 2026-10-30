"""Personal Ascend FengWu path predicates and layout metadata.

This module never launches a kernel and never imports fengwu_operators.
Checks preserve the pre-refactor eligibility (including its existing scope).
"""
from __future__ import annotations
import math
import os
from typing import Any, Optional
import torch

def mean_dim_plan(x, dims, shape):
    if len(dims) == 1:
        dim0 = dims[0]
        M = math.prod(shape[:dim0])
        N = shape[dim0]
        K = math.prod(shape[dim0 + 1:])
        if dim0 != x.ndim - 1 and x.is_contiguous() and K >= 1024:
            return M, N, K, dim0
    return None

def use_softmax_72(x, M, N, was_contiguous, half_to_float):
    # Caller reaches this branch only for K == 1; layout is BEFORE contiguous().
    return N == 72 and M >= 4096 and was_contiguous and x.dtype == torch.float32 and not half_to_float

_LAYERNORM_TILES = {
    (1,360,720,96): (64,128),
    (1,90,180,384): (16,512),
    (1,180,360,192): (32,256),
    (1,90,180,1152): (4,2048),
    (1,64800,384): (16,512),
    (1,16200,768): (8,1024),
}

def layer_norm_plan(x, normalized_shape, weight, bias):
    shape = tuple(x.shape)
    if (x.dtype == torch.float32 and weight is not None and bias is not None
            and weight.dtype == torch.float32 and bias.dtype == torch.float32
            and tuple(normalized_shape) == (shape[-1],)):
        return _LAYERNORM_TILES.get(shape)
    return None

def use_native_mixed_mul(A, B):
    return (isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor)
            and A.device.type == "npu" and B.device == A.device and A.dtype != B.dtype)

def prepare_addmm_inputs(bias, mat1, mat2, output_shape):
    # Preserve compact bias and row/column-contiguous matrix views.
    if mat1.stride(0) > 1 and mat1.stride(1) > 1:
        mat1 = mat1.contiguous()
    if mat2.stride(0) > 1 and mat2.stride(1) > 1:
        mat2 = mat2.contiguous()
    N = mat2.shape[1]
    vector = bias.ndim == 1 and bias.shape[0] == N
    scalar = not vector and bias.numel() == 1
    if vector:
        sm, sn = 0, bias.stride(0)
    elif scalar:
        sm, sn = 0, 0
    else:
        bias = bias.broadcast_to(output_shape)
        sm, sn = bias.stride(0), bias.stride(1)
    return bias, mat1, mat2, sm, sn, vector, scalar

# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_X_SHAPE = (1, 6, 16200, 192)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_Y_SHAPE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_X_STRIDE = (18662400, 3110400, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_Y_STRIDE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_OUTPUT_STRIDE = (18662400, 3110400, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
TOP10_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
def _mul_top10_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
def can_use_top10(x: Any, y: Any) -> bool:
    """Return True only for the one profiled Top10 layout."""

    return (
        _mul_top10_is_npu_tensor(x)
        and _mul_top10_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP10_X_SHAPE
        and tuple(y.shape) == TOP10_Y_SHAPE
        and tuple(x.stride()) == TOP10_X_STRIDE
        and tuple(y.stride()) == TOP10_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP10_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP10_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top10_stride_aware.py
def _mul_top10_check_top10_dx_inputs(grad_out: Any, y: Any) -> bool:
    return (
        _mul_top10_is_npu_tensor(grad_out)
        and _mul_top10_is_npu_tensor(y)
        and grad_out.device == y.device
        and grad_out.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(grad_out.shape) == TOP10_X_SHAPE
        and tuple(grad_out.stride()) == TOP10_OUTPUT_STRIDE
        and tuple(y.shape) == TOP10_Y_SHAPE
        and tuple(y.stride()) == TOP10_Y_STRIDE
        and int(grad_out.storage_offset()) == TOP10_OUTPUT_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP10_Y_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and y.is_contiguous()
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_X_SHAPE = (225, 6, 72, 64)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_Y_SHAPE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_X_STRIDE = (27648, 4608, 64, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_Y_STRIDE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_OUTPUT_STRIDE = (27648, 4608, 64, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
TOP11_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
def _mul_top11_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
def can_use_top11(x: Any, y: Any) -> bool:
    """Return True only for the exact profiled Top11 layout."""

    return (
        _mul_top11_is_npu_tensor(x)
        and _mul_top11_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP11_X_SHAPE
        and tuple(y.shape) == TOP11_Y_SHAPE
        and tuple(x.stride()) == TOP11_X_STRIDE
        and tuple(y.stride()) == TOP11_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP11_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP11_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top11_stride_aware.py
def _mul_top11_check_top11_dx_inputs(grad_out: Any, y: Any) -> bool:
    return (
        _mul_top11_is_npu_tensor(grad_out)
        and _mul_top11_is_npu_tensor(y)
        and grad_out.device == y.device
        and grad_out.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(grad_out.shape) == TOP11_X_SHAPE
        and tuple(grad_out.stride()) == TOP11_OUTPUT_STRIDE
        and tuple(y.shape) == TOP11_Y_SHAPE
        and tuple(y.stride()) == TOP11_Y_STRIDE
        and int(grad_out.storage_offset()) == TOP11_OUTPUT_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP11_Y_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and y.is_contiguous()
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
TOP1_X_SHAPE = (10800, 6, 12, 8)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
TOP1_Y_SHAPE = (6, 12, 8)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
TOP1_Y_STRIDE = (96, 8, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
TOP1_X_LAYOUT_STRIDES = {
    "contiguous": (576, 96, 8, 1),
    "stride_block4": (2304, 384, 32, 1),
    "stride_permuted_last": (2304, 12, 1, 72),
}


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
def is_top1_shape(x: torch.Tensor, y: torch.Tensor) -> bool:
    return tuple(x.shape) == TOP1_X_SHAPE and tuple(y.shape) == TOP1_Y_SHAPE


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
def top1_x_layout_name(x: torch.Tensor) -> Optional[str]:
    stride = tuple(x.stride())
    for name, expected in TOP1_X_LAYOUT_STRIDES.items():
        if stride == expected:
            return name
    return None


# Extracted unchanged (apart from private name qualification): fengwu_mul/top1_stride_aware.py
def can_use_top1(x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and is_top1_shape(x, y)
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.device.type == "npu"
        and y.device.type == "npu"
        and x.device == y.device
        and top1_x_layout_name(x) is not None
        and tuple(y.stride()) == TOP1_Y_STRIDE
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_X_SHAPE = (5400, 6, 12, 8)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_Y_SHAPE = (6, 12, 8)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_BLOCK4_X_STRIDE = (2304, 384, 32, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_PERMUTED_X_STRIDE = (2304, 12, 1, 72)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_CONTIGUOUS_X_STRIDE = (576, 96, 8, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_Y_STRIDE = (96, 8, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_OUTPUT_STRIDE = (576, 96, 8, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 8, 16, 24)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 576, 1152, 1728)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_X_STRIDE = TOP2_BLOCK4_X_STRIDE


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
TOP2_SUPPORTED_X_STORAGE_OFFSETS = TOP2_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
def _mul_top2_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
def can_use_top2(x: Any, y: Any) -> bool:
    """Strict forward guard for the three profiled Top2 layouts."""
    return (
        _mul_top2_is_npu_tensor(x)
        and _mul_top2_is_npu_tensor(y)
        and tuple(x.shape) == TOP2_X_SHAPE
        and tuple(y.shape) == TOP2_Y_SHAPE
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and y.device == x.device
        and tuple(y.stride()) == TOP2_Y_STRIDE
        and y.is_contiguous()
        and int(y.storage_offset()) == 0
        and (
            (
                tuple(x.stride()) == TOP2_BLOCK4_X_STRIDE
                and not x.is_contiguous()
                and int(x.storage_offset()) in TOP2_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS
            )
            or (
                tuple(x.stride()) == TOP2_PERMUTED_X_STRIDE
                and not x.is_contiguous()
                and int(x.storage_offset()) in TOP2_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS
            )
            or (
                tuple(x.stride()) == TOP2_CONTIGUOUS_X_STRIDE
                and x.is_contiguous()
                and int(x.storage_offset()) in TOP2_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS
            )
        )
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
def _mul_top2_triton_top2_backward_enabled() -> bool:
    import os

    return os.environ.get("FENGWU_TRAIN_TRITON_TOP2_BACKWARD", "0").strip().lower() not in {
        "0",
        "false",
        "off",
        "none",
        "no",
    }


# Extracted unchanged (apart from private name qualification): fengwu_mul/top2_stride_aware.py
def _mul_top2_check_backward_inputs(grad_out: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        can_use_top2(x, y)
        and tuple(grad_out.shape) == TOP2_X_SHAPE
        and grad_out.dtype == torch.float32
        and grad_out.device == x.device
        and tuple(grad_out.stride()) == TOP2_OUTPUT_STRIDE
        and int(grad_out.storage_offset()) == 0
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_X_SHAPE = (1350, 6, 12, 16)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_Y_SHAPE = (6, 12, 16)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_BLOCK4_X_STRIDE = (4608, 768, 64, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_PERMUTED_X_STRIDE = (4608, 12, 1, 72)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_CONTIGUOUS_X_STRIDE = (1152, 192, 16, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_Y_STRIDE = (192, 16, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_OUTPUT_STRIDE = (1152, 192, 16, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 16, 32, 48)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 1152, 2304, 3456)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_X_STRIDE = TOP3_PERMUTED_X_STRIDE


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
TOP3_SUPPORTED_X_STORAGE_OFFSETS = TOP3_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
def _mul_top3_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
def top3_x_layout_name(x: torch.Tensor) -> str | None:
    stride = tuple(x.stride())
    if (
        stride == TOP3_BLOCK4_X_STRIDE
        and not x.is_contiguous()
        and int(x.storage_offset()) in TOP3_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "block4"
    if (
        stride == TOP3_PERMUTED_X_STRIDE
        and not x.is_contiguous()
        and int(x.storage_offset()) in TOP3_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "permuted"
    if (
        stride == TOP3_CONTIGUOUS_X_STRIDE
        and x.is_contiguous()
        and int(x.storage_offset()) in TOP3_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "contiguous"
    return None


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
def can_use_top3(x: Any, y: Any) -> bool:
    """Strict guard for the currently implemented Top3 layouts."""
    return (
        _mul_top3_is_npu_tensor(x)
        and _mul_top3_is_npu_tensor(y)
        and tuple(x.shape) == TOP3_X_SHAPE
        and tuple(y.shape) == TOP3_Y_SHAPE
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.device == y.device
        and top3_x_layout_name(x) is not None
        and tuple(y.stride()) == TOP3_Y_STRIDE
        and y.is_contiguous()
        and int(y.storage_offset()) == 0
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
def _mul_top3_check_backward_inputs(
    grad_out: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> bool:
    return (
        can_use_top3(x, y)
        and tuple(grad_out.shape) == TOP3_X_SHAPE
        and grad_out.dtype == torch.float32
        and grad_out.device == x.device
        and tuple(grad_out.stride()) == TOP3_OUTPUT_STRIDE
        and int(grad_out.storage_offset()) == 0
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top3_stride_aware.py
def _mul_top3_triton_top3_backward_enabled() -> bool:
    return os.environ.get("FENGWU_TRAIN_TRITON_TOP3_BACKWARD", "0").strip().lower() not in {
        "0",
        "false",
        "off",
        "none",
        "no",
    }


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_X_SHAPE = (1350, 6, 12, 48)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_Y_SHAPE = (6, 12, 48)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_BLOCK4_X_STRIDE = (13824, 2304, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_PERMUTED_X_STRIDE = (13824, 12, 1, 72)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_CONTIGUOUS_X_STRIDE = (3456, 576, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_Y_STRIDE = (576, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_OUTPUT_STRIDE = (3456, 576, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 3456, 6912, 10368)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_X_STRIDE = TOP4_BLOCK4_X_STRIDE


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
TOP4_SUPPORTED_X_STORAGE_OFFSETS = TOP4_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
def _mul_top4_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
def top4_x_layout_name(x: torch.Tensor) -> str | None:
    stride = tuple(x.stride())
    if (
        stride == TOP4_BLOCK4_X_STRIDE
        and not x.is_contiguous()
        and int(x.storage_offset()) in TOP4_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "block4"
    if (
        stride == TOP4_PERMUTED_X_STRIDE
        and not x.is_contiguous()
        and int(x.storage_offset()) in TOP4_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "permuted"
    if (
        stride == TOP4_CONTIGUOUS_X_STRIDE
        and x.is_contiguous()
        and int(x.storage_offset()) in TOP4_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "contiguous"
    return None


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
def can_use_top4(x: Any, y: Any) -> bool:
    return (
        _mul_top4_is_npu_tensor(x)
        and _mul_top4_is_npu_tensor(y)
        and tuple(x.shape) == TOP4_X_SHAPE
        and tuple(y.shape) == TOP4_Y_SHAPE
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.device == y.device
        and top4_x_layout_name(x) is not None
        and tuple(y.stride()) == TOP4_Y_STRIDE
        and y.is_contiguous()
        and int(y.storage_offset()) == 0
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
def _mul_top4_check_backward_inputs(
    grad_out: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> bool:
    return (
        can_use_top4(x, y)
        and tuple(grad_out.shape) == TOP4_X_SHAPE
        and grad_out.dtype == torch.float32
        and grad_out.device == x.device
        and tuple(grad_out.stride()) == TOP4_OUTPUT_STRIDE
        and int(grad_out.storage_offset()) == 0
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top4_stride_aware.py
def _mul_top4_triton_top4_backward_enabled() -> bool:
    return os.environ.get("FENGWU_TRAIN_TRITON_TOP4_BACKWARD", "0").strip().lower() not in {
        "0",
        "false",
        "off",
        "none",
        "no",
    }


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_X_SHAPE = (6, 90, 180, 48)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_Y_SHAPE = (90, 180, 48)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_BLOCK4_A_X_STRIDE = (192, 622080, 3456, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_BLOCK4_B_X_STRIDE = (3110400, 34560, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_PERMUTED_X_STRIDE = (3110400, 180, 1, 16200)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_CONTIGUOUS_X_STRIDE = (777600, 8640, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_Y_STRIDE = (8640, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_OUTPUT_STRIDE = (777600, 8640, 48, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_BLOCK4_A_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144, 1152, 1200, 1248, 1296)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_BLOCK4_B_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 777600, 1555200, 2332800)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
TOP5_X_STRIDES = (
    TOP5_BLOCK4_A_X_STRIDE,
    TOP5_BLOCK4_B_X_STRIDE,
    TOP5_PERMUTED_X_STRIDE,
    TOP5_CONTIGUOUS_X_STRIDE,
)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
def _mul_top5_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
def top5_x_layout_name(x: torch.Tensor) -> str | None:
    stride = tuple(x.stride())
    offset = int(x.storage_offset())
    if (
        stride == TOP5_BLOCK4_A_X_STRIDE
        and not x.is_contiguous()
        and offset in TOP5_BLOCK4_A_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "block4_a"
    if (
        stride == TOP5_BLOCK4_B_X_STRIDE
        and not x.is_contiguous()
        and offset in TOP5_BLOCK4_B_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "block4_b"
    if (
        stride == TOP5_PERMUTED_X_STRIDE
        and not x.is_contiguous()
        and offset in TOP5_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "permuted"
    if (
        stride == TOP5_CONTIGUOUS_X_STRIDE
        and x.is_contiguous()
        and offset in TOP5_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS
    ):
        return "contiguous"
    return None


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
def can_use_top5(x: Any, y: Any) -> bool:
    if not (_mul_top5_is_npu_tensor(x) and _mul_top5_is_npu_tensor(y)):
        return False
    if x.device != y.device or x.dtype != torch.float32 or y.dtype != torch.float32:
        return False
    if tuple(x.shape) != TOP5_X_SHAPE or tuple(y.shape) != TOP5_Y_SHAPE:
        return False
    if tuple(y.stride()) != TOP5_Y_STRIDE or int(y.storage_offset()) != 0:
        return False
    if top5_x_layout_name(x) is None:
        return False
    return True


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
def _mul_top5_check_backward_inputs(grad_out: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        can_use_top5(x, y)
        and tuple(grad_out.shape) == TOP5_X_SHAPE
        and tuple(grad_out.stride()) == TOP5_OUTPUT_STRIDE
        and int(grad_out.storage_offset()) == 0
        and grad_out.dtype == torch.float32
        and grad_out.device == x.device
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top5_stride_aware.py
def _mul_top5_triton_top5_backward_enabled() -> bool:
    return os.environ.get("FENGWU_TRAIN_TRITON_TOP5_BACKWARD", "0").strip().lower() not in {
        "0",
        "false",
        "off",
        "none",
        "no",
    }


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_X_SHAPE = (3600, 3, 72, 32)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_Y_SHAPE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_X_STRIDE = (6912, 2304, 32, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_Y_STRIDE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_OUTPUT_STRIDE = (6912, 2304, 32, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
TOP6_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
def _mul_top6_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
def can_use_top6(x: Any, y: Any) -> bool:
    """Return True only for the one profiled Top6 layout."""

    return (
        _mul_top6_is_npu_tensor(x)
        and _mul_top6_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP6_X_SHAPE
        and tuple(y.shape) == TOP6_Y_SHAPE
        and tuple(x.stride()) == TOP6_X_STRIDE
        and tuple(y.stride()) == TOP6_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP6_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP6_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top6_stride_aware.py
def _mul_top6_check_top6_dx_inputs(grad_out: Any, y: Any) -> bool:
    return (
        _mul_top6_is_npu_tensor(grad_out)
        and _mul_top6_is_npu_tensor(y)
        and grad_out.device == y.device
        and grad_out.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(grad_out.shape) == TOP6_X_SHAPE
        and tuple(grad_out.stride()) == TOP6_OUTPUT_STRIDE
        and tuple(y.shape) == TOP6_Y_SHAPE
        and tuple(y.stride()) == TOP6_Y_STRIDE
        and int(grad_out.storage_offset()) == TOP6_OUTPUT_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP6_Y_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and y.is_contiguous()
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_X_SHAPE = (900, 6, 72, 32)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_Y_SHAPE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_X_STRIDE = (13824, 2304, 32, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_Y_STRIDE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_OUTPUT_STRIDE = (13824, 2304, 32, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
TOP7_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
def _mul_top7_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
def can_use_top7(x: Any, y: Any) -> bool:
    """Return True only for the one profiled Top7 layout."""

    return (
        _mul_top7_is_npu_tensor(x)
        and _mul_top7_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP7_X_SHAPE
        and tuple(y.shape) == TOP7_Y_SHAPE
        and tuple(x.stride()) == TOP7_X_STRIDE
        and tuple(y.stride()) == TOP7_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP7_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP7_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top7_stride_aware.py
def _mul_top7_check_top7_dx_inputs(grad_out: Any, y: Any) -> bool:
    return (
        _mul_top7_is_npu_tensor(grad_out)
        and _mul_top7_is_npu_tensor(y)
        and grad_out.device == y.device
        and grad_out.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(grad_out.shape) == TOP7_X_SHAPE
        and tuple(grad_out.stride()) == TOP7_OUTPUT_STRIDE
        and tuple(y.shape) == TOP7_Y_SHAPE
        and tuple(y.stride()) == TOP7_Y_STRIDE
        and int(grad_out.storage_offset()) == TOP7_OUTPUT_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP7_Y_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and y.is_contiguous()
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_X_SHAPE = (1, 69, 721, 1440)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_Y_SHAPE = (1, 69, 721, 1440)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_X_STRIDE = (71638560, 1038240, 1440, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_Y_STRIDE = (71638560, 1038240, 1440, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_OUTPUT_STRIDE = (71638560, 1038240, 1440, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
TOP8_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
def _mul_top8_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
def can_use_top8(x: Any, y: Any) -> bool:
    """Return True only for the exact profiled Top8 layout."""

    return (
        _mul_top8_is_npu_tensor(x)
        and _mul_top8_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP8_X_SHAPE
        and tuple(y.shape) == TOP8_Y_SHAPE
        and tuple(x.stride()) == TOP8_X_STRIDE
        and tuple(y.stride()) == TOP8_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP8_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP8_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top8_stride_aware.py
def _mul_top8_check_top8_backward_inputs(grad_out: Any, other: Any) -> bool:
    return (
        _mul_top8_is_npu_tensor(grad_out)
        and _mul_top8_is_npu_tensor(other)
        and grad_out.device == other.device
        and grad_out.dtype == torch.float32
        and other.dtype == torch.float32
        and tuple(grad_out.shape) == TOP8_X_SHAPE
        and tuple(grad_out.stride()) == TOP8_OUTPUT_STRIDE
        and tuple(other.shape) == TOP8_X_SHAPE
        and tuple(other.stride()) == TOP8_X_STRIDE
        and int(grad_out.storage_offset()) == TOP8_OUTPUT_STORAGE_OFFSET
        and int(other.storage_offset()) == TOP8_X_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and other.is_contiguous()
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_X_SHAPE = (225, 6, 72, 192)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_Y_SHAPE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_X_STRIDE = (82944, 13824, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_Y_STRIDE = ()


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_OUTPUT_STRIDE = (82944, 13824, 192, 1)


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_X_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_Y_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
TOP9_OUTPUT_STORAGE_OFFSET = 0


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
def _mul_top9_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == "npu"


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
def can_use_top9(x: Any, y: Any) -> bool:
    """Return True only for the one profiled Top9 layout."""

    return (
        _mul_top9_is_npu_tensor(x)
        and _mul_top9_is_npu_tensor(y)
        and x.device == y.device
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(x.shape) == TOP9_X_SHAPE
        and tuple(y.shape) == TOP9_Y_SHAPE
        and tuple(x.stride()) == TOP9_X_STRIDE
        and tuple(y.stride()) == TOP9_Y_STRIDE
        and x.is_contiguous()
        and y.is_contiguous()
        and int(x.storage_offset()) == TOP9_X_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP9_Y_STORAGE_OFFSET
    )


# Extracted unchanged (apart from private name qualification): fengwu_mul/top9_stride_aware.py
def _mul_top9_check_top9_dx_inputs(grad_out: Any, y: Any) -> bool:
    return (
        _mul_top9_is_npu_tensor(grad_out)
        and _mul_top9_is_npu_tensor(y)
        and grad_out.device == y.device
        and grad_out.dtype == torch.float32
        and y.dtype == torch.float32
        and tuple(grad_out.shape) == TOP9_X_SHAPE
        and tuple(grad_out.stride()) == TOP9_OUTPUT_STRIDE
        and tuple(y.shape) == TOP9_Y_SHAPE
        and tuple(y.stride()) == TOP9_Y_STRIDE
        and int(grad_out.storage_offset()) == TOP9_OUTPUT_STORAGE_OFFSET
        and int(y.storage_offset()) == TOP9_Y_STORAGE_OFFSET
        and grad_out.is_contiguous()
        and y.is_contiguous()
    )


def _can_use_top1_strict(x: Any, y: Any) -> bool:
    if not can_use_top1(x, y):
        return False
    layout = top1_x_layout_name(x)
    allowed_offsets = {
        "contiguous": (0, 576),
        "stride_block4": (0, 8, 16, 24),
        "stride_permuted_last": (0, 576, 1152, 1728),
    }
    return (
        int(x.storage_offset()) in allowed_offsets[layout]
        and int(y.storage_offset()) == 0
        and y.is_contiguous()
    )

_MUL_CASES = {
    ((10800, 6, 12, 8), (6, 12, 8)): (1, _can_use_top1_strict),
    ((5400, 6, 12, 8), (6, 12, 8)): (2, can_use_top2),
    ((1350, 6, 12, 16), (6, 12, 16)): (3, can_use_top3),
    ((1350, 6, 12, 48), (6, 12, 48)): (4, can_use_top4),
    ((6, 90, 180, 48), (90, 180, 48)): (5, can_use_top5),
    ((3600, 3, 72, 32), ()): (6, can_use_top6),
    ((900, 6, 72, 32), ()): (7, can_use_top7),
    ((1, 69, 721, 1440), (1, 69, 721, 1440)): (8, can_use_top8),
    ((225, 6, 72, 192), ()): (9, can_use_top9),
    ((1, 6, 16200, 192), ()): (10, can_use_top10),
    ((225, 6, 72, 64), ()): (11, can_use_top11),
}

def select_mul(A, B):
    if not (isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor)
            and A.device.type == "npu" and B.device == A.device
            and A.dtype == torch.float32 and B.dtype == torch.float32):
        return None
    entry = _MUL_CASES.get((tuple(A.shape), tuple(B.shape)))
    if entry is not None:
        case, guard = entry
        if guard(A, B):
            return case, A, B
    entry = _MUL_CASES.get((tuple(B.shape), tuple(A.shape)))
    if entry is not None:
        case, guard = entry
        if guard(B, A):
            return case, B, A
    return None


# KernelGen verified exact-contract additions, 2026-10-10.
_KG_ALLOW = {'gelu': ((((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),), (((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),), (((1, 180, 360, 768), (49766400, 276480, 768, 1)),), (((1, 360, 720, 384), (99532800, 276480, 384, 1)),)), 'gelu_backward': ((((1, 90, 180, 1536), (24883200, 276480, 1536, 1)), ((1, 90, 180, 1536), (24883200, 276480, 1536, 1))), (((1, 90, 180, 4608), (74649600, 829440, 4608, 1)), ((1, 90, 180, 4608), (74649600, 829440, 4608, 1))), (((1, 180, 360, 768), (49766400, 276480, 768, 1)), ((1, 180, 360, 768), (49766400, 276480, 768, 1))), (((1, 360, 720, 384), (99532800, 276480, 384, 1)), ((1, 360, 720, 384), (99532800, 276480, 384, 1)))), '_softmax_backward_data': ((((225, 6, 72, 72), (31104, 5184, 72, 1)), ((225, 6, 72, 72), (31104, 5184, 72, 1))), (((900, 6, 72, 72), (31104, 5184, 72, 1)), ((900, 6, 72, 72), (31104, 5184, 72, 1))), (((3600, 3, 72, 72), (15552, 5184, 72, 1)), ((3600, 3, 72, 72), (15552, 5184, 72, 1)))), 'sub': ((((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))), (((1350, 6, 12, 16), (1152, 192, 16, 1)), ((1350, 6, 12, 16), (1152, 192, 16, 1))), (((5400, 6, 12, 8), (576, 96, 8, 1)), ((5400, 6, 12, 8), (576, 96, 8, 1))), (((10800, 6, 12, 8), (576, 96, 8, 1)), ((10800, 6, 12, 8), (576, 96, 8, 1)))), 'stack': ((((225, 6, 72, 64), (27648, 4608, 64, 1)), ((225, 6, 72, 64), (27648, 4608, 64, 1)), ((225, 6, 72, 64), (27648, 4608, 64, 1))), (((900, 6, 72, 32), (13824, 2304, 32, 1)), ((900, 6, 72, 32), (13824, 2304, 32, 1)), ((900, 6, 72, 32), (13824, 2304, 32, 1))), (((3600, 3, 72, 32), (6912, 2304, 32, 1)), ((3600, 3, 72, 32), (6912, 2304, 32, 1)), ((3600, 3, 72, 32), (6912, 2304, 32, 1)))), 'mm': ((((259200, 96), (96, 1)), ((96, 384), (384, 1))),), 'neg': ((((1, 71638560), (71638560, 1)),),), 'add': ((((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))),), 'add_': ((((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))),), 'mean': ((((3600, 3, 72, 72), (15552, 5184, 72, 1)),),)}

def kg_eligible(op, *tensors, alpha=1, approximate="none", dim=None,
                keepdim=False, dtype=None):
    """Fail closed before launch. Existing FlagGems remains the fallback."""
    if not tensors or not all(isinstance(t, torch.Tensor) for t in tensors):
        return False
    if not all(t.device.type == 'npu' and t.dtype == torch.float32
               and t.device == tensors[0].device and t.storage_offset() == 0
               for t in tensors):
        return False
    if op in ('add', 'add_', 'sub') and (type(alpha) not in (int,float) or alpha != 1):
        return False
    if op in ('gelu', 'gelu_backward') and approximate != 'none':
        return False
    if op == 'stack' and (type(dim) is not int or dim != 0):
        return False
    if op == '_softmax_backward_data':
        if type(dim) is not int or dim not in (-1, tensors[0].ndim-1) or dtype != torch.float32:
            return False
    if op in ('mean', 'sum'):
        target = -3 if op == 'mean' else 0
        if isinstance(dim, int):
            dims = (dim,)
        elif isinstance(dim, (list,tuple)):
            dims = tuple(dim)
        else:
            return False
        if dims not in ((target,), (target % tensors[0].ndim,)):
            return False
        if dtype not in (None, torch.float32):
            return False
        if bool(keepdim) != (op == 'sum'):
            return False
    signature = tuple((tuple(t.shape), tuple(t.stride())) for t in tensors)
    return signature in _KG_ALLOW.get(op, ())
