"""Reuse the already qualified exact portable layout kernels, without copies."""


def preload(model, device):
    import torch

    names = []
    for name, m in model.named_modules():
        for attr in ("scale", "sin1", "sin2", "cos1", "cos2"):
            value = getattr(m, attr, None)
            if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                on_device = value.to(device)
                assert torch.equal(value, on_device.cpu())
                setattr(m, attr, on_device)
                names.append(name + "." + attr)
    return names


def install(model, D, pack=True):
    from utils.thead_infer_opt import mask_cache, rope_pair, window_fused

    assert not model.training and not any(getattr(m, "save_attn", False) for m in model.modules())
    generated = D / "generated"
    generated.mkdir(exist_ok=True)
    mask_cache.install(model)
    preloaded = preload(model, next(model.parameters()).device)
    rope_pair.install(generated)
    window_fused.install(model)
    window_fused.MASK_FUSION = True
    window_fused.PACK_VALUE = pack
    window_fused.SKIP_UNUSED_MEAN = True
    window_fused.FUSE_SCALE = True
    for m in model.modules():
        if type(m).__name__ == "PatchEmbed":
            m.register_forward_hook(lambda module, args, out: out.contiguous())
    return {
        "preloaded_constants": len(preloaded),
        "paired_rope": True,
        "window_roll": True,
        "masked_softmax": True,
        "pack_value": pack,
        "skip_unconsumed_mean": True,
        "FP64_device_denorm": True,
        "provenance": "exact FP32 portable math helpers from accepted Thead path; device qualification is new, not inherited",
        "final_FG_credit": "Only successful actual launches mapped to fixed semantics; no automatic registration credit",
    }
