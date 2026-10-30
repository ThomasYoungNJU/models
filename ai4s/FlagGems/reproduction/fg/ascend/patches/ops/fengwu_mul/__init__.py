"""Compatibility entry; path selection and kernels live in central files."""
from flag_gems.fengwu_dispatch import select_mul
from flag_gems.fengwu_operators import fengwu_mul_forward

def try_fengwu_mul(left, right):
    selection = select_mul(left, right)
    if selection is None:
        return False, None
    return True, fengwu_mul_forward(selection)

__all__ = ["try_fengwu_mul"]
