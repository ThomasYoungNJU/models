"""Model-specific convolution backward kernels; never native-Torch numerical fallback."""

from . import _HITS, conv_candidate


def convolution_backward(*args):
    _HITS["convolution_backward:kernelgen"] += 1
    return conv_candidate.run(*args)


def convolution_backward_overrideable(*args):
    _HITS["convolution_backward_overrideable:kernelgen"] += 1
    return conv_candidate.run_overrideable(*args)


def extend(config):
    entries = (("convolution_backward", convolution_backward),)
    assert not any(x[0] == "convolution_backward" for x in config)
    return config + entries
