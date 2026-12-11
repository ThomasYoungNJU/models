"""Private staged backport; existing forward operators stay unchanged."""

import collections
import json
import pathlib
from . import official_addcdiv, official_softplus

_POLICY = json.loads((pathlib.Path(__file__).parent / "policy.json").read_text())
_HITS = collections.Counter()
if _POLICY["candidate"]:
    from . import pointwise_candidate


def _layout(t):
    return (tuple(t.shape), tuple(t.stride()))


def addcdiv_(inp, tensor1, tensor2, value=1.0):
    key = repr(tuple(_layout(t) for t in (inp, tensor1, tensor2)))
    if _POLICY["candidate"] and key in _POLICY["candidate_addcdiv"]:
        _HITS["addcdiv_:kernelgen"] += 1
        return pointwise_candidate.addcdiv_(inp, tensor1, tensor2, value=value)
    _HITS["addcdiv_:official"] += 1
    return official_addcdiv.addcdiv_(inp, tensor1, tensor2, value=value)


def softplus_backward(grad_output, self, beta=1.0, threshold=20.0):
    if (
        _POLICY["candidate_softplus"]
        and tuple(self.shape) == (1, 71638560)
        and self.is_contiguous()
        and grad_output.is_contiguous()
        and float(beta) == 1.0
        and float(threshold) == 20.0
    ):
        _HITS["softplus_backward:kernelgen"] += 1
        return pointwise_candidate.softplus_backward(grad_output, self, beta, threshold)
    _HITS["softplus_backward:official"] += 1
    return official_softplus.softplus_backward(grad_output, self, beta, threshold)


def extend(config):
    assert not any(x[0] in ("addcdiv_", "softplus_backward") for x in config), (
        "Already registered: investigate rather than override"
    )
    return config + (("addcdiv_", addcdiv_), ("softplus_backward", softplus_backward))


_pointwise_extend = extend
from .foreach_ops import extend as _foreach_extend


def extend(config):
    return _foreach_extend(_pointwise_extend(config))


_preconv_extend = extend
from .conv_ops import extend as _conv_extend


def extend(config):
    return _conv_extend(_preconv_extend(config))
