"""Qualified FP32 MTT S5000 inference fast paths. Installed FG is untouched."""

import hashlib
import json
import os
import pathlib


class State:
    def __init__(self):
        self.enabled = False
        self.status = {
            "state": "disabled",
            "mode": os.environ.get("FENGWU_MTHREADS_INFER_OPT", "auto").lower(),
        }

    def ready(self):
        if self.enabled and not hasattr(self, "_precision"):
            from . import precision

            self._precision = precision.install(self._model)
            self.status["precision_selection"] = self._precision

    def denorm(self, x, stds, means):
        if not self.enabled:
            return x * stds + means
        from . import denorm_candidate

        return denorm_candidate.run(x, stds, means)


def configure(model, initial, runtime, fg):
    s = State()
    mode = s.status["mode"]
    if mode not in ("auto", "on", "off"):
        raise ValueError("FENGWU_MTHREADS_INFER_OPT must be auto/on/off")
    if mode == "off" or runtime.platform != "mthreads":
        s.status["reason"] = "explicit off or another platform"
        return s
    import flag_gems
    import torch
    import torch_musa
    import triton

    here = pathlib.Path(__file__).resolve().parent
    contract = json.loads((here / "contract.json").read_text())
    reasons = []
    if fg.get("state") != "enabled":
        reasons.append("FlagGems not enabled")
    if (
        torch.__version__ != "2.5.0"
        or torch_musa.__version__ != "2.5.0+40465d1"
        or triton.__version__ != "3.1.0"
    ):
        reasons.append("unqualified software version")
    if "S5000" not in torch.musa.get_device_name(initial.device):
        reasons.append("unqualified device")
    if (
        model.training
        or initial.dtype != torch.float32
        or {p.dtype for p in model.parameters()} != {torch.float32}
        or torch.is_autocast_enabled("musa")
    ):
        reasons.append("requires eval / FP32 / AMP off")
    if not torch.backends.mudnn.allow_tf32:
        reasons.append("requires qualified native TF32 setting")
    if set(fg.get("unused", fg.get("exclude_ops", []))) != set(contract["unused"]):
        reasons.append("unqualified exclusions")
    root = here.parents[1]
    g = pathlib.Path(flag_gems.__file__).resolve().parent
    for base, key in [(root, "source_sha"), (g, "fg_sha")]:
        for name, sha in contract[key].items():
            p = base / name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                reasons.append("source fingerprint mismatch: " + key + "/" + name)
                break
    for name, sha in contract.get("helper_sha", {}).items():
        p = here / name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            reasons.append("qualified helper fingerprint mismatch: " + name)
    if reasons:
        s.status["reason"] = "; ".join(reasons)
        if mode == "on":
            raise RuntimeError(s.status)
        return s
    cache = here.parents[2] / "TempFile/mthreads_infer_opt_20261016"
    cache.mkdir(parents=True, exist_ok=True)
    for key, sub in [("TRITON_CACHE_DIR", "triton"), ("TMPDIR", "tmp")]:
        p = cache / sub
        p.mkdir(exist_ok=True)
        os.environ.setdefault(key, str(p))
    from . import mask_cache, rope_pair, window_fused

    mask_cache.install(model)
    for m in model.modules():
        for name in ["scale", "sin1", "sin2", "cos1", "cos2"]:
            v = getattr(m, name, None)
            if isinstance(v, torch.Tensor):
                setattr(m, name, v.to(initial.device))
    rope_pair.install(cache)
    window_fused.install(model)
    window_fused.MASK_FUSION = True
    window_fused.PACK_VALUE = True
    for m in model.modules():
        if type(m).__name__ == "PatchEmbed":
            m.register_forward_hook(lambda m, a, out: out.contiguous())
    from . import round2

    round2.install(model)
    s._model = model
    s.enabled = True
    s.status.update(
        state="enabled",
        strategy="qualified exact layouts, residual norm carry, paired RoPE Q-scale and full decoder gather; FP64 device denorm",
        FlagGems="on",
        cache=str(cache),
        precision="FP32 parameters and inputs; native TF32 on; AMP off; FP64 device denorm",
        coverage="fixed original 20 API kinds: 16 with genuine FG launches; partial calls, private kernels not credited",
    )
    return s
