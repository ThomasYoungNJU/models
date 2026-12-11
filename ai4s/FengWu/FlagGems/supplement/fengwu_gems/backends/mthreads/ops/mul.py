import logging

import torch
import triton

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.pointwise_dynamic import ComplexMode

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def mul_func(x, y):
    return x * y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def mul_func_scalar(x, y):
    return x * y


@pointwise_dynamic(
    is_tensor=[True, True, True, True],  # ar, ai, br, bi
    num_outputs=2,
    promotion_methods=[(0, 1, 2, 3, "DEFAULT"), (0, 1, 2, 3, "DEFAULT")],
)
@triton.jit
def mul_complex_kernel(ar, ai, br, bi):
    real = ar * br - ai * bi
    imag = ar * bi + ai * br
    return real, imag


# Register complex support
mul_func.register_complex(mode=ComplexMode.CROSS, cross_kernel=mul_complex_kernel)
mul_func_scalar.register_complex(
    mode=ComplexMode.CROSS, tensorize_scalars=True, fallback_target=mul_func
)


def mul(A, B):
    logger.debug("GEMS MUL")
    if isinstance(A, torch.Tensor) and isinstance(B, torch.Tensor):
        return mul_func(A, B)
    elif isinstance(A, torch.Tensor):
        return mul_func_scalar(A, B)
    elif isinstance(B, torch.Tensor):
        return mul_func_scalar(B, A)
    else:
        # Both scalar
        return torch.tensor(A * B)


def mul_(A, B):
    logger.debug("GEMS MUL_")
    if isinstance(B, torch.Tensor):
        return mul_func(A, B, out0=A)
    else:
        return mul_func_scalar(A, B, out0=A)


# Personal FengWu cross-platform fast path; original implementation remains fallback.
_fengwu_original_mul = mul


def mul(A, B):
    from flag_gems.fengwu_dispatch import enabled, select_mul

    selection = select_mul(A, B)
    if selection is not None:
        _, left, right = selection
        if enabled("mul", left, right):
            from flag_gems.fengwu_operators import fengwu_mul_forward

            return fengwu_mul_forward(selection)
    return _fengwu_original_mul(A, B)


# Personal deep optimization; prior implementation remains fallback.
from flag_gems.fengwu_dispatch import kg_deep_eligible
from flag_gems.fengwu_operators import kg_deep_mul_forward

_kgd_prior_mul = mul


def mul(A, B):
    if kg_deep_eligible("mul", A, B):
        return kg_deep_mul_forward(A, B)
    return _kgd_prior_mul(A, B)
