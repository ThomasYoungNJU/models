"""Conservative, version-qualified PPU-ZW810E inference layout fusion.

No torch.compile, MM precision rewrite, additional exclusions or dependency edits.
"""

import hashlib
import json
import os
import pathlib
import socket
import time


class State:
    def __init__(self):
        self.enabled = False
        self.mode = os.environ.get("FENGWU_THEAD_INFER_OPT", "auto").lower()
        self.status = {"state": "disabled", "mode": self.mode}
        if self.mode not in ("auto", "on", "off"):
            raise ValueError("FENGWU_THEAD_INFER_OPT must be auto/on/off")

    def reject(self, reasons):
        self.status.update(reason="; ".join(reasons))
        if self.mode == "on":
            raise RuntimeError(self.status)
        return self

    def denorm(self, x, stds, means):
        if not self.enabled:
            return x * stds + means
        from . import denorm_candidate

        return denorm_candidate.run(x, stds, means)

    def finish(self):
        if self.enabled:
            from . import rope_pair, window_fused

            self.status["rope_components"] = len(rope_pair.CHECKS)
            self.status["window_components"] = len(window_fused.CHECKS)
        return self.status


def configure(model, initial, runtime, fg):
    s = State()
    if s.mode == "off" or runtime.platform != "thead":
        s.status["reason"] = "explicit off or another platform"
        return s
    import importlib.util

    import torch
    import triton

    here = pathlib.Path(__file__).resolve().parent
    contract = json.loads((here / "contract.json").read_text())
    reasons = []
    spec = importlib.util.find_spec("flag_gems")
    if spec is None:
        return s.reject(["FlagGems not installed"])
    g = pathlib.Path(spec.origin).resolve().parent
    if fg.get("state") != "enabled":
        reasons.append("FlagGems not enabled")
    if set(fg.get("unused", [])) != {"addmm", "bmm", "copy_"}:
        reasons.append("unqualified explicit exclusions")
    if os.environ.get("FENGWU_FLAGGEMS_UNUSED", "").strip():
        reasons.append("custom exclusions need requalification")
    if torch.__version__ != "2.10.0" or triton.__version__ != "3.5.0":
        reasons.append("unqualified Torch/Triton")
    if not runtime.available or torch.cuda.get_device_name() != "PPU-ZW810E":
        reasons.append("unqualified device")
    if not torch.backends.cuda.matmul.allow_tf32 or not torch.backends.cudnn.allow_tf32:
        reasons.append("requires qualified native TF32 on; FG MM precision remains original")
    if (
        model.training
        or {p.dtype for p in model.parameters()} != {torch.float32}
        or initial.dtype != torch.float32
        or torch.is_autocast_enabled("cuda")
    ):
        reasons.append("requires eval, FP32 parameters/input, AMP off")
    if tuple(initial.shape) != (1, 138, 721, 1440):
        reasons.append("unqualified shape")
    if any(m.save_attn for m in model.modules() if hasattr(m, "save_attn")):
        reasons.append("attention maps requested")
    for base, key in [(here.parents[1], "source_sha"), (g, "fg_sha")]:
        for n, sha in contract[key].items():
            p = base / n
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
                reasons.append("source fingerprint mismatch: " + key + "/" + n)
                break
    if reasons:
        return s.reject(reasons)
    cache = here.parents[2] / "TempFile/thead_infer_opt_20261016"
    cache.mkdir(parents=True, exist_ok=True)
    generated = (
        cache
        / "generated"
        / (socket.gethostname() + "_" + str(os.getpid()) + "_" + str(time.time_ns()))
    )
    generated.mkdir(parents=True)
    from . import mask_cache, rope_pair, window_fused

    mask_cache.install(model)
    for m in model.modules():
        for name in ["scale", "sin1", "sin2", "cos1", "cos2"]:
            v = getattr(m, name, None)
            if isinstance(v, torch.Tensor):
                setattr(m, name, v.to(initial.device))
    rope_pair.install(generated)
    window_fused.install(model)
    window_fused.MASK_FUSION = True
    window_fused.PACK_VALUE = True
    window_fused.SKIP_UNUSED_MEAN = True
    window_fused.FUSE_SCALE = False
    for m in model.modules():
        if type(m).__name__ == "PatchEmbed":
            m.register_forward_hook(lambda m, a, out: out.contiguous())
    s.enabled = True
    s.status.update(
        state="enabled",
        strategy="conservative exact-order layout/pointwise fusion; no torch.compile",
        cache=str(cache),
        generated=str(generated),
        precision="FP32 parameters/input, AMP off; original native TF32 switches and original FlagGems MM precision; FP64 device denorm with FP fusion disabled",
        exclusions=sorted(fg["unused"]),
        coverage="Fixed original20 API kinds:16 retain genuine FG launches, partial calls only; private/native kernels are not credited",
        scope="current inference process; installed FlagGems and training unchanged",
    )
    return s
