"""Platform-specific admission policy and shared FengWu shape predicates."""

from __future__ import annotations
from typing import Any, Optional
import math
import os
import json
import pathlib
import torch

_DEVICE_TYPE = "cuda"


def mean_dim_plan(x, dims, shape):
    if len(dims) == 1:
        dim0 = dims[0]
        M = math.prod(shape[:dim0])
        N = shape[dim0]
        K = math.prod(shape[dim0 + 1 :])
        if dim0 != x.ndim - 1 and x.is_contiguous() and K >= 1024:
            return M, N, K, dim0
    return None


def use_softmax_72(x, M, N, was_contiguous, half_to_float):
    # Caller reaches this branch only for K == 1; layout is BEFORE contiguous().
    return (
        N == 72 and M >= 4096 and was_contiguous and x.dtype == torch.float32 and not half_to_float
    )


_LAYERNORM_TILES = {
    (1, 360, 720, 96): (64, 128),
    (1, 90, 180, 384): (16, 512),
    (1, 180, 360, 192): (32, 256),
    (1, 90, 180, 1152): (4, 2048),
    (1, 64800, 384): (16, 512),
    (1, 16200, 768): (8, 1024),
}


def layer_norm_plan(x, normalized_shape, weight, bias):
    shape = tuple(x.shape)
    if (
        x.dtype == torch.float32
        and weight is not None
        and bias is not None
        and weight.dtype == torch.float32
        and bias.dtype == torch.float32
        and tuple(normalized_shape) == (shape[-1],)
    ):
        return _LAYERNORM_TILES.get(shape)
    return None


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


TOP10_X_SHAPE = (1, 6, 16200, 192)

TOP10_Y_SHAPE = ()

TOP10_X_STRIDE = (18662400, 3110400, 192, 1)

TOP10_Y_STRIDE = ()

TOP10_OUTPUT_STRIDE = (18662400, 3110400, 192, 1)

TOP10_X_STORAGE_OFFSET = 0

TOP10_Y_STORAGE_OFFSET = 0

TOP10_OUTPUT_STORAGE_OFFSET = 0


def _mul_top10_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP11_X_SHAPE = (225, 6, 72, 64)

TOP11_Y_SHAPE = ()

TOP11_X_STRIDE = (27648, 4608, 64, 1)

TOP11_Y_STRIDE = ()

TOP11_OUTPUT_STRIDE = (27648, 4608, 64, 1)

TOP11_X_STORAGE_OFFSET = 0

TOP11_Y_STORAGE_OFFSET = 0

TOP11_OUTPUT_STORAGE_OFFSET = 0


def _mul_top11_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP1_X_SHAPE = (10800, 6, 12, 8)

TOP1_Y_SHAPE = (6, 12, 8)

TOP1_Y_STRIDE = (96, 8, 1)

TOP1_X_LAYOUT_STRIDES = {
    "contiguous": (576, 96, 8, 1),
    "stride_block4": (2304, 384, 32, 1),
    "stride_permuted_last": (2304, 12, 1, 72),
}


def is_top1_shape(x: torch.Tensor, y: torch.Tensor) -> bool:
    return tuple(x.shape) == TOP1_X_SHAPE and tuple(y.shape) == TOP1_Y_SHAPE


def top1_x_layout_name(x: torch.Tensor) -> str | None:
    stride = tuple(x.stride())
    for name, expected in TOP1_X_LAYOUT_STRIDES.items():
        if stride == expected:
            return name
    return None


def can_use_top1(x: torch.Tensor, y: torch.Tensor) -> bool:
    return (
        isinstance(x, torch.Tensor)
        and isinstance(y, torch.Tensor)
        and is_top1_shape(x, y)
        and x.dtype == torch.float32
        and y.dtype == torch.float32
        and x.device.type == _DEVICE_TYPE
        and y.device.type == _DEVICE_TYPE
        and x.device == y.device
        and top1_x_layout_name(x) is not None
        and tuple(y.stride()) == TOP1_Y_STRIDE
    )


TOP2_X_SHAPE = (5400, 6, 12, 8)

TOP2_Y_SHAPE = (6, 12, 8)

TOP2_BLOCK4_X_STRIDE = (2304, 384, 32, 1)

TOP2_PERMUTED_X_STRIDE = (2304, 12, 1, 72)

TOP2_CONTIGUOUS_X_STRIDE = (576, 96, 8, 1)

TOP2_Y_STRIDE = (96, 8, 1)

TOP2_OUTPUT_STRIDE = (576, 96, 8, 1)

TOP2_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 8, 16, 24)

TOP2_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 576, 1152, 1728)

TOP2_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


def _mul_top2_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP3_X_SHAPE = (1350, 6, 12, 16)

TOP3_Y_SHAPE = (6, 12, 16)

TOP3_BLOCK4_X_STRIDE = (4608, 768, 64, 1)

TOP3_PERMUTED_X_STRIDE = (4608, 12, 1, 72)

TOP3_CONTIGUOUS_X_STRIDE = (1152, 192, 16, 1)

TOP3_Y_STRIDE = (192, 16, 1)

TOP3_OUTPUT_STRIDE = (1152, 192, 16, 1)

TOP3_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 16, 32, 48)

TOP3_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 1152, 2304, 3456)

TOP3_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


def _mul_top3_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP4_X_SHAPE = (1350, 6, 12, 48)

TOP4_Y_SHAPE = (6, 12, 48)

TOP4_BLOCK4_X_STRIDE = (13824, 2304, 192, 1)

TOP4_PERMUTED_X_STRIDE = (13824, 12, 1, 72)

TOP4_CONTIGUOUS_X_STRIDE = (3456, 576, 48, 1)

TOP4_Y_STRIDE = (576, 48, 1)

TOP4_OUTPUT_STRIDE = (3456, 576, 48, 1)

TOP4_BLOCK4_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144)

TOP4_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 3456, 6912, 10368)

TOP4_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


def _mul_top4_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP5_X_SHAPE = (6, 90, 180, 48)

TOP5_Y_SHAPE = (90, 180, 48)

TOP5_BLOCK4_A_X_STRIDE = (192, 622080, 3456, 1)

TOP5_BLOCK4_B_X_STRIDE = (3110400, 34560, 192, 1)

TOP5_PERMUTED_X_STRIDE = (3110400, 180, 1, 16200)

TOP5_CONTIGUOUS_X_STRIDE = (777600, 8640, 48, 1)

TOP5_Y_STRIDE = (8640, 48, 1)

TOP5_OUTPUT_STRIDE = (777600, 8640, 48, 1)

TOP5_BLOCK4_A_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144, 1152, 1200, 1248, 1296)

TOP5_BLOCK4_B_SUPPORTED_X_STORAGE_OFFSETS = (0, 48, 96, 144)

TOP5_PERMUTED_SUPPORTED_X_STORAGE_OFFSETS = (0, 777600, 1555200, 2332800)

TOP5_CONTIGUOUS_SUPPORTED_X_STORAGE_OFFSETS = (0,)


def _mul_top5_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP6_X_SHAPE = (3600, 3, 72, 32)

TOP6_Y_SHAPE = ()

TOP6_X_STRIDE = (6912, 2304, 32, 1)

TOP6_Y_STRIDE = ()

TOP6_OUTPUT_STRIDE = (6912, 2304, 32, 1)

TOP6_X_STORAGE_OFFSET = 0

TOP6_Y_STORAGE_OFFSET = 0

TOP6_OUTPUT_STORAGE_OFFSET = 0


def _mul_top6_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP7_X_SHAPE = (900, 6, 72, 32)

TOP7_Y_SHAPE = ()

TOP7_X_STRIDE = (13824, 2304, 32, 1)

TOP7_Y_STRIDE = ()

TOP7_OUTPUT_STRIDE = (13824, 2304, 32, 1)

TOP7_X_STORAGE_OFFSET = 0

TOP7_Y_STORAGE_OFFSET = 0

TOP7_OUTPUT_STORAGE_OFFSET = 0


def _mul_top7_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP8_X_SHAPE = (1, 69, 721, 1440)

TOP8_Y_SHAPE = (1, 69, 721, 1440)

TOP8_X_STRIDE = (71638560, 1038240, 1440, 1)

TOP8_Y_STRIDE = (71638560, 1038240, 1440, 1)

TOP8_OUTPUT_STRIDE = (71638560, 1038240, 1440, 1)

TOP8_X_STORAGE_OFFSET = 0

TOP8_Y_STORAGE_OFFSET = 0

TOP8_OUTPUT_STORAGE_OFFSET = 0


def _mul_top8_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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


TOP9_X_SHAPE = (225, 6, 72, 192)

TOP9_Y_SHAPE = ()

TOP9_X_STRIDE = (82944, 13824, 192, 1)

TOP9_Y_STRIDE = ()

TOP9_OUTPUT_STRIDE = (82944, 13824, 192, 1)

TOP9_X_STORAGE_OFFSET = 0

TOP9_Y_STORAGE_OFFSET = 0

TOP9_OUTPUT_STORAGE_OFFSET = 0


def _mul_top9_is_npu_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.device.type == _DEVICE_TYPE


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
    if not (
        isinstance(A, torch.Tensor)
        and isinstance(B, torch.Tensor)
        and A.device.type == _DEVICE_TYPE
        and B.device == A.device
        and A.dtype == torch.float32
        and B.dtype == torch.float32
    ):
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


def key(kind, *tensors):
    return json.dumps(
        [
            kind,
            [
                [list(t.shape), list(t.stride()), str(t.dtype), int(t.storage_offset())]
                for t in tensors
            ],
        ],
        separators=(",", ":"),
    )


_policy_file = pathlib.Path(__file__).with_name("fengwu_port_policy.json")
_POLICY = json.loads(_policy_file.read_text()) if _policy_file.exists() else {}
_ALLOWED = set(_POLICY.get("allowed", []))
_ADDMM_TILES = _POLICY.get("addmm_tiles", {})


def get_addmm_tiles(M, N, K):
    return _ADDMM_TILES.get(f"{M},{N},{K}", (128, 128, 32))


def enabled(kind, *tensors):
    return (os.environ.get("FENGWU_PORT_TEST") == "1" or key(kind, *tensors) in _ALLOWED) and all(
        t.device.type == _DEVICE_TYPE for t in tensors
    )


def use_addmm(bias, mat1, mat2, alpha, beta):
    return (
        alpha == 1
        and beta == 1
        and mat1.ndim == mat2.ndim == 2
        and bias.ndim == 1
        and bias.shape[0] == mat2.shape[1]
        and mat1.shape[1] == mat2.shape[0]
        and all(t.dtype == torch.float32 and t.device == mat1.device for t in (bias, mat1, mat2))
    )


# Locally verified KernelGen additions, 2026-10-10; unmatched contracts stay original.
_KG_ALLOW = {
    "add": ((((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))),),
    "add_": ((((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))),),
    "mean": ((((3600, 3, 72, 72), (15552, 5184, 72, 1)),),),
    "neg": ((((1, 71638560), (71638560, 1)),),),
    "sub": (
        (((1350, 6, 12, 16), (1152, 192, 16, 1)), ((1350, 6, 12, 16), (1152, 192, 16, 1))),
        (((5400, 6, 12, 8), (576, 96, 8, 1)), ((5400, 6, 12, 8), (576, 96, 8, 1))),
        (((10800, 6, 12, 8), (576, 96, 8, 1)), ((10800, 6, 12, 8), (576, 96, 8, 1))),
        (((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1))),
    ),
    "gelu": (
        (((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),),
        (((1, 180, 360, 768), (49766400, 276480, 768, 1)),),
        (((1, 360, 720, 384), (99532800, 276480, 384, 1)),),
        (((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),),
    ),
    "gelu_backward": (
        (
            ((1, 360, 720, 384), (99532800, 276480, 384, 1)),
            ((1, 360, 720, 384), (99532800, 276480, 384, 1)),
        ),
        (
            ((1, 180, 360, 768), (49766400, 276480, 768, 1)),
            ((1, 180, 360, 768), (49766400, 276480, 768, 1)),
        ),
        (
            ((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),
            ((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),
        ),
        (
            ((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),
            ((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),
        ),
    ),
}
_KG_VARIANTS = {
    ("add", (((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1)))): "tool",
    ("add_", (((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1)))): "direct",
    ("mean", (((3600, 3, 72, 72), (15552, 5184, 72, 1)),)): "tool",
    ("neg", (((1, 71638560), (71638560, 1)),)): "tool",
    (
        "sub",
        (((1350, 6, 12, 16), (1152, 192, 16, 1)), ((1350, 6, 12, 16), (1152, 192, 16, 1))),
    ): "tool",
    ("sub", (((5400, 6, 12, 8), (576, 96, 8, 1)), ((5400, 6, 12, 8), (576, 96, 8, 1)))): "tool",
    ("sub", (((10800, 6, 12, 8), (576, 96, 8, 1)), ((10800, 6, 12, 8), (576, 96, 8, 1)))): "tool",
    ("sub", (((1, 71638560), (71638560, 1)), ((1, 71638560), (71638560, 1)))): "tool",
    ("gelu", (((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),)): "tool",
    ("gelu", (((1, 180, 360, 768), (49766400, 276480, 768, 1)),)): "tool",
    ("gelu", (((1, 360, 720, 384), (99532800, 276480, 384, 1)),)): "tool",
    ("gelu", (((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),)): "tool",
    (
        "gelu_backward",
        (
            ((1, 360, 720, 384), (99532800, 276480, 384, 1)),
            ((1, 360, 720, 384), (99532800, 276480, 384, 1)),
        ),
    ): "tool",
    (
        "gelu_backward",
        (
            ((1, 180, 360, 768), (49766400, 276480, 768, 1)),
            ((1, 180, 360, 768), (49766400, 276480, 768, 1)),
        ),
    ): "tool",
    (
        "gelu_backward",
        (
            ((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),
            ((1, 90, 180, 1536), (24883200, 276480, 1536, 1)),
        ),
    ): "tool",
    (
        "gelu_backward",
        (
            ((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),
            ((1, 90, 180, 4608), (74649600, 829440, 4608, 1)),
        ),
    ): "tool",
}


def kg_eligible(op, *tensors, alpha=1, approximate="none", dim=None, keepdim=False, dtype=None):
    """Fail closed before launch. Existing FlagGems remains the fallback."""
    if not tensors or not all(isinstance(t, torch.Tensor) for t in tensors):
        return False
    if not all(
        t.device.type == _DEVICE_TYPE
        and t.dtype == torch.float32
        and t.device == tensors[0].device
        and t.storage_offset() == 0
        for t in tensors
    ):
        return False
    if op in ("add", "add_", "sub") and (type(alpha) not in (int, float) or alpha != 1):
        return False
    if op in ("gelu", "gelu_backward") and approximate != "none":
        return False
    if op == "stack" and (type(dim) is not int or dim != 0):
        return False
    if op == "_softmax_backward_data":
        if type(dim) is not int or dim not in (-1, tensors[0].ndim - 1) or dtype != torch.float32:
            return False
    if op in ("mean", "sum"):
        target = -3 if op == "mean" else 0
        if isinstance(dim, int):
            dims = (dim,)
        elif isinstance(dim, list | tuple):
            dims = tuple(dim)
        else:
            return False
        if dims not in ((target,), (target % tensors[0].ndim,)):
            return False
        if dtype not in (None, torch.float32):
            return False
        if bool(keepdim) != (op == "sum"):
            return False
    signature = tuple((tuple(t.shape), tuple(t.stride())) for t in tensors)
    return signature in _KG_ALLOW.get(op, ())


def kg_variant(op, *tensors):
    return _KG_VARIANTS.get(
        (op, tuple((tuple(t.shape), tuple(t.stride())) for t in tensors)), "tool"
    )


# KernelGen extra hotspots: fail-closed guards kept out of original operator files.
_KGX_POLICY = json.loads(
    pathlib.Path(__file__).with_name("fengwu_kernelgen_extra_policy.json").read_text()
)
_KGX_SIGNATURES = {
    op: {
        tuple((tuple(x["shape"]), tuple(x["stride"])) for x in c["inputs"] if x["kind"] == "tensor")
        for c in cases
    }
    for op, cases in _KGX_POLICY["contracts"].items()
}


def kg_extra_eligible(
    op,
    *tensors,
    alpha=1,
    beta=1,
    dim=None,
    memory_format=None,
    eps=None,
    normalized_shape=None,
    half_to_float=False,
    dtype=None,
    device=None,
    non_blocking=False,
    pin_memory=None,
    layout=None,
):
    if not tensors or not all(
        isinstance(t, torch.Tensor)
        and t.device.type == _DEVICE_TYPE
        and t.device == tensors[0].device
        and t.dtype == torch.float32
        and t.storage_offset() == 0
        for t in tensors
    ):
        return False
    if op == "addmm" and (alpha != 1 or beta != 1):
        return False
    if op == "cat" and dim not in (1, -3):
        return False
    if op == "_softmax" and (dim not in (-1, tensors[0].ndim - 1) or half_to_float):
        return False
    if op == "native_layer_norm" and (
        eps != 1e-6 or tuple(normalized_shape) != (tensors[0].shape[-1],)
    ):
        return False
    if op == "contiguous" and memory_format is not torch.contiguous_format:
        return False
    if op == "_to_copy" and (
        memory_format is not torch.channels_last
        or dtype not in (None, torch.float32)
        or device not in (None, tensors[0].device)
        or non_blocking
        or pin_memory is not None
        or layout not in (None, torch.strided)
    ):
        return False
    if op == "roll":
        return False  # shifts/dims need an exact separate parameter guard before admission.
    return tuple((tuple(t.shape), tuple(t.stride())) for t in tensors) in _KGX_SIGNATURES.get(
        op, set()
    )


# Multi-round KernelGen exact-contract admission. Unmatched cases preserve prior FG.
import json as _kgd_json
import pathlib as _kgd_path

_KGD_POLICY = _kgd_json.loads(
    _kgd_path.Path(__file__).with_name("fengwu_kernelgen_deep_policy.json").read_text()
)
_KGD_SIGNATURES = {
    op: {
        tuple((tuple(t["shape"]), tuple(t["stride"])) for t in c["inputs"] if t["kind"] == "tensor")
        for c in cases
    }
    for op, cases in _KGD_POLICY["contracts"].items()
}


def kg_deep_eligible(op, *tensors, alpha=1, beta=1, approximate="none", dim=None):
    if alpha != 1 or beta != 1 or approximate != "none":
        return False
    if op == "cat" and dim not in (-1, 3):
        return False
    if not tensors or not all(
        isinstance(t, torch.Tensor)
        and t.device.type == "cuda"
        and t.device == tensors[0].device
        and t.dtype == torch.float32
        and t.storage_offset() == 0
        for t in tensors
    ):
        return False
    if op == "copy_" and (
        torch._C._is_alias_of(*tensors)
        or any(t.is_conj() or t.is_neg() or t._is_zerotensor() for t in tensors)
    ):
        return False
    return tuple((tuple(t.shape), tuple(t.stride())) for t in tensors) in _KGD_SIGNATURES.get(
        op, set()
    )


# Personal BW1000 TF32-RNE equivalent path. Native Triton TF32 is unsupported.
# Admission/routing stays here; kernels are isolated in fengwu_hcu_tf32.py.
import atexit as _hcut_atexit

_HCUT_POLICY = json.loads(
    pathlib.Path(__file__).with_name("fengwu_hcu_tf32_policy.json").read_text()
)
_HCUT_PLANS = {
    (c["op"], tuple((tuple(t["shape"]), tuple(t["stride"])) for t in c["inputs"])): c
    for c in _HCUT_POLICY["contracts"]
}
_HCUT_STATS = {}
_HCUT_ANNOUNCED = False
_HCUT_ARCH = {}


def hcu_tf32_plan(kind, *tensors, alpha=1, beta=1):
    global _HCUT_ANNOUNCED
    mode = os.environ.get(
        "FENGWU_GEMS_TF32", "on" if _HCUT_POLICY.get("default_enabled", False) else "off"
    ).lower()
    if mode in ("off", "0", "false", "no"):
        return None
    if mode not in ("on", "1", "true", "yes"):
        raise ValueError("FENGWU_GEMS_TF32 must be on or off")
    from flag_gems import vendor_name

    if vendor_name != "hygon" or alpha != 1 or beta != 1:
        return None
    if not tensors or not all(
        isinstance(t, torch.Tensor)
        and t.device.type == "cuda"
        and t.device == tensors[0].device
        and t.dtype == torch.float32
        and t.storage_offset() == 0
        for t in tensors
    ):
        return None
    key = (kind, tuple((tuple(t.shape), tuple(t.stride())) for t in tensors))
    plan = _HCUT_PLANS.get(key)
    if plan is None:
        return None
    device = tensors[0].device
    if device not in _HCUT_ARCH:
        _HCUT_ARCH[device] = str(
            getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        )
    if not _HCUT_ARCH[device].startswith("gfx936"):
        return None
    if not _HCUT_ANNOUNCED:
        print(
            "[FlagGemsTF32] guarded TF32-RNE emulation; FP16 transport, FP32 accumulation; NOT native TF32; native matmul allow_tf32="
            + str(bool(torch.backends.cuda.matmul.allow_tf32)),
            flush=True,
        )
        _HCUT_ANNOUNCED = True
    if os.environ.get("FENGWU_GEMS_TF32_DIAG_DIR"):
        _HCUT_STATS[plan["label"]] = _HCUT_STATS.get(plan["label"], 0) + 1
    return tuple(plan["tile"])


def _hcu_tf32_save_stats():
    root = os.environ.get("FENGWU_GEMS_TF32_DIAG_DIR")
    if not root or not _HCUT_STATS:
        return
    data = {
        "pid": os.getpid(),
        "mode": os.environ.get("FENGWU_GEMS_TF32"),
        "path": "TF32-RNE emulation with exact FP16 transport and IEEE range fallback",
        "calls": _HCUT_STATS,
        "native_matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
    }
    pathlib.Path(
        root,
        os.environ.get("FENGWU_GEMS_TF32_TAG", "job") + "_gems_tf32_" + str(os.getpid()) + ".json",
    ).write_text(json.dumps(data, indent=2))


_hcut_atexit.register(_hcu_tf32_save_stats)
