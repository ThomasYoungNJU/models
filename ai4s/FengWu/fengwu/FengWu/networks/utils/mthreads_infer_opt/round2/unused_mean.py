"""Experimental inference-only dead-result elimination; NOT device-qualified.

Keep the existing original surface encoder branch and all requested attention
outputs. No private operation is credited as a FlagGems implementation.
"""

import inspect
import textwrap


def install(model):
    global BASELINE_FORWARD
    import utils.Attention as attention

    known = {}
    for name, block in model.named_modules():
        if type(block).__name__ == "Windowattn_block" and hasattr(block, "attn"):
            known[id(block.attn)] = (name, bool(getattr(block, "save_attn", True)))
    selected = []
    for name, module in model.named_modules():
        if type(module).__name__ != "SD_attn":
            continue
        parent = known.get(id(module))
        module._round2_needs_mean = parent is None or parent[1]
        if not module._round2_needs_mean and not getattr(module, "_keep_original_window", True):
            selected.append(name)
    old = attention.SD_attn.forward
    BASELINE_FORWARD = old
    source = textwrap.dedent(inspect.getsource(old))
    token = "save_attn = attn.mean(dim=-3)"
    assert source.count(token) == 1, "Review changed deployed fast path before reuse"
    replacement = (
        "save_attn=attn.mean(dim=-3) if "
        '(getattr(self,"_round2_needs_mean",True) or self._forward_hooks or '
        "self._forward_pre_hooks) else None"
    )
    source = source.replace(token, replacement)
    closure = inspect.getclosurevars(old)
    namespace = dict(old.__globals__, **closure.nonlocals)
    exec(compile(source, __file__ + "::<inference_forward>", "exec"), namespace)
    attention.SD_attn.forward = namespace[old.__name__]
    return {
        "strategy": "omit only unconsumed attention-head mean",
        "modules": selected,
        "original_encoder_preserved": True,
        "flaggems_credit": False,
    }
