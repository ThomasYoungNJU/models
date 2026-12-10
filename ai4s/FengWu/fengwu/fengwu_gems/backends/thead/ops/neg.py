from flag_gems.fengwu_dispatch import kg_eligible,kg_variant
from flag_gems.fengwu_operators import kg_neg_forward
import logging

import triton

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def neg_func(x):
    return -x


def neg(A):
    # Only locally measured exact contracts; original implementation below.
    if kg_eligible("neg", A):
        return kg_neg_forward(A)
    logger.debug("GEMS NEG")
    return neg_func(A)


def neg_(A):
    logger.debug("GEMS NEG_")
    return neg_func(A, out0=A)
