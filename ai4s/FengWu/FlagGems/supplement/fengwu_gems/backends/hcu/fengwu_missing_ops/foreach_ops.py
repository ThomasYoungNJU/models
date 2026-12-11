"""Actual FengWu FP32 optimizer TensorLists; verified device kernels."""

from . import _HITS, foreach_candidate


def add_(self, scalar):
    _HITS["_foreach_add_.Scalar:kernelgen"] += 1
    return foreach_candidate.run("add", self, scalar=scalar)


def mul_(self, scalar):
    _HITS["_foreach_mul_.Scalar:kernelgen"] += 1
    return foreach_candidate.run("mul", self, scalar=scalar)


def div_(self, scalars):
    _HITS["_foreach_div_.ScalarList:kernelgen"] += 1
    return foreach_candidate.run("div", self, values=scalars)


def lerp_(self, tensors1, weight):
    _HITS["_foreach_lerp_.Scalar:kernelgen"] += 1
    return foreach_candidate.run("lerp", self, other=tensors1, scalar=weight)


def addcmul_(self, tensor1, tensor2, value=1.0):
    _HITS["_foreach_addcmul_.Scalar:kernelgen"] += 1
    return foreach_candidate.run("addcmul", self, other=tensor1, third=tensor2, scalar=value)


def addcdiv_(self, tensor1, tensor2, scalars):
    _HITS["_foreach_addcdiv_.ScalarList:kernelgen"] += 1
    return foreach_candidate.run("addcdiv", self, other=tensor1, third=tensor2, values=scalars)


def sqrt(self):
    _HITS["_foreach_sqrt:kernelgen"] += 1
    return foreach_candidate.run("sqrt", self)


def extend(config):
    entries = (
        ("_foreach_add_.Scalar", add_),
        ("_foreach_mul_.Scalar", mul_),
        ("_foreach_div_.ScalarList", div_),
        ("_foreach_lerp_.Scalar", lerp_),
        ("_foreach_addcmul_.Scalar", addcmul_),
        ("_foreach_addcdiv_.ScalarList", addcdiv_),
        ("_foreach_sqrt", sqrt),
    )
    assert not any(x[0] in {e[0] for e in entries} for x in config)
    return config + entries
