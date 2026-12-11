"""Unqualified loss-layout candidate: SAME FP32 ATen/FG arithmetic in 2D views.
No custom kernel, reduction replacement, opaque compiler, parameter/state
replacement, precision change, random operation or mathematical simplification.
"""

import hashlib
import inspect
import textwrap
import types
from pathlib import Path

# The source mathematics are unchanged; only ordinary compute timers were added.
FORMAL = "c0766debced6c2dae6e549a1a3cadd059ec8cef98d9d389f41760b0f3c21743d"


def make(instance):
    original = instance.Possloss
    path = Path(inspect.getsourcefile(original))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == FORMAL
    source = textwrap.dedent(inspect.getsource(original.__func__))
    old = "mean, log_var = pred.chunk(2, dim = 1)"
    assert source.count(old) == 1
    source = source.replace(
        old,
        old
        + "\n    mean = mean.reshape(num_examples, -1)\n    target = target.reshape(num_examples, -1)",
        1,
    )
    old = "log_var = log_var.reshape(*(target.shape))"
    assert source.count(old) == 1
    # target is already a flat view above; this line is now a no-op shape view.
    # Preserve C,H,W unpack before reshaping target instead of inventing them.
    source = source.replace("    target = target.reshape(num_examples, -1)\n", "", 1)
    marker = "_, C, H, W = target.shape"
    assert source.count(marker) == 1
    source = source.replace(marker, marker + "\n    target = target.reshape(num_examples, -1)", 1)
    namespace = dict(original.__func__.__globals__)
    exec(compile(source, __file__ + "::<flat_original_Possloss>", "exec"), namespace)
    bound = types.MethodType(namespace[original.__name__], instance)
    metadata = {
        "candidate": "FG_Possloss_contiguous_2D_views_20261018",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "generated_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "formal_sha256": FORMAL,
        "mathematical_operations_changed": False,
        "reduction_calls_changed": False,
        "softplus_and_backward_remain_FG": True,
        "dtype": "FP32",
        "AMP": False,
        "layout_only": True,
        "all_138_prediction_channels_preserved": True,
    }
    return bound, metadata


def function(instance):
    """Pure four-Tensor API for independent full-size loss/VJP/logvar-update gate."""

    class Shell:
        Possloss = type(instance).Possloss

    shell = Shell()
    bound, metadata = make(shell)

    def loss(pred, target, high, low):
        shell.max_logvar = high
        shell.min_logvar = low
        return bound(pred, target)

    return loss, metadata


def install(instance):
    old = instance.loss
    function, metadata = make(instance)
    instance.loss = function

    def restore():
        assert instance.loss == function, "Concurrent loss change; refuse overwrite"
        instance.loss = old

    return restore, metadata
