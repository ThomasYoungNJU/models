"""910C inference-only deployment of the validated 2026-10-16 v7 policy.

Native Linear/FA are not claimed as FlagGems. No changes to installed packages,
training, parameter values, FP32 storage, or AMP. OFF restores the original path.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import socket
import tempfile
from pathlib import Path


def configure(model, initial_input, means, stds, runtime, flag_gems_status):
    mode = os.environ.get("FENGWU_ASCEND_INFER_OPT", "auto").lower()
    if mode not in {"auto", "on", "off"}:
        raise ValueError("FENGWU_ASCEND_INFER_OPT must be auto/on/off")
    if runtime.platform != "ascend" or mode == "off":
        return None
    if flag_gems_status.get("state") != "enabled":
        if mode == "on":
            raise RuntimeError("Ascend optimized profile requires FlagGems on")
        print("[AscendInferenceOpt] disabled: FlagGems is not enabled", flush=True)
        return None
    import numpy as np
    import torch

    if model.training or tuple(initial_input.shape) != (1, 138, 721, 1440):
        raise RuntimeError("Validated Ascend profile requires eval and [1,138,721,1440]")
    if initial_input.dtype != torch.float32 or {p.dtype for p in model.parameters()} != {
        torch.float32
    }:
        raise RuntimeError("Validated Ascend profile requires FP32 input/parameters")
    if torch.is_autocast_enabled("npu"):
        raise RuntimeError("Validated Ascend profile requires AMP off")
    if hasattr(model, "_fengwu_ascend_infer_opt"):
        raise RuntimeError("Ascend inference profile already installed in this process")
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "bundle_manifest.json").read_text())
    for relative, expected in manifest["files"].items():
        if Path(relative).name != relative:
            raise RuntimeError("Invalid optimization manifest path")
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Optimization file differs from deployment manifest: {relative}")
    cache = Path(__file__).resolve().parents[4] / "TempFile" / "fengwu_infer_opt_runtime"
    generated = cache / "generated"
    generated.mkdir(parents=True, exist_ok=True)
    private = Path(tempfile.mkdtemp(prefix=f"{socket.gethostname()}_{os.getpid()}_", dir=generated))
    from . import attention_fused, linear_expanded, linear_selected, rope_qk, rope_tiled

    pointers = {name: p.data_ptr() for name, p in model.named_parameters()}
    for module in model.modules():
        for attribute in ("scale", "sin1", "cos1", "sin2", "cos2"):
            value = getattr(module, attribute, None)
            if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                moved = value.to(initial_input.device)
                if not torch.equal(value, moved.cpu()):
                    raise RuntimeError("Constant upload changed values")
                setattr(module, attribute, moved)
    attention_fused.GENERATED_DIR = private
    rope_qk.GENERATED_DIR = private
    rope_tiled.install(model, verify=True)
    attention_fused.install(model)
    attention_fused.LOCAL32 = True
    attention_fused.LOCAL_DIMS = {32, 64}
    attention_fused.CACHE_MASK = True
    linear_selected.install()
    policy = json.loads((root / "policy.json").read_text())
    linear_expanded.EXTRA = {tuple(v) for v in policy["extra_linear_policy"]}
    linear_expanded.install()
    linear_expanded.ACTIVE = True
    rope_qk.POLICY = {tuple(v["shape"]): tuple(v["bn_ti"]) for v in policy["qk_policy"]}
    rope_qk.install()
    rope_qk.ACTIVE = True
    if pointers != {name: p.data_ptr() for name, p in model.named_parameters()}:
        raise RuntimeError("Installing inference profile changed parameter storage")
    library = ctypes.CDLL(str(root / "host_denorm.so"))
    function = library.fengwu_denorm
    function.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    function.restype = None

    class Profile:
        preparation_iterations = 3

        def __init__(self):
            self.library = library
            self.means = np.ascontiguousarray(means)
            self.stds = np.ascontiguousarray(stds)
            if self.means.dtype != np.float64 or self.stds.dtype != np.float64:
                raise RuntimeError("Host denormalization requires original FP64 constants")
            if self.means.size != 69 or self.stds.size != 69:
                raise RuntimeError("Host denormalization requires 69 channels")

        def denormalize(self, raw):
            if (
                raw.dtype != np.float32
                or raw.shape != (1, 69, 721, 1440)
                or not raw.flags.c_contiguous
            ):
                raise RuntimeError("Unexpected prediction contract in CPU denormalization")
            result = np.empty(raw.shape, dtype=np.float64)
            function(
                raw.ctypes.data,
                self.stds.ctypes.data,
                self.means.ctypes.data,
                result.ctypes.data,
                69,
                721 * 1440,
                2,
            )
            return result

        def evidence(self):
            return {
                "state": "enabled",
                "profile": "ascend_v7_20261016",
                "generated_sources": str(private),
                "matmul_hf32": bool(torch.npu.matmul.allow_hf32),
                "conv_hf32": bool(torch.npu.conv.allow_hf32),
                "model_dtype": "FP32",
                "AMP": False,
                "host_denorm": "FP64 mul then add; no FMA; 2 CPU threads",
                "native_linear_calls": sum(linear_selected.HITS.values())
                + sum(linear_expanded.HITS.values()),
                "native_fa_calls": sum(attention_fused.HITS.values()),
                "direct_qk_calls": sum(rope_qk.HITS.values()),
                "rope_contract_checks": rope_tiled.CHECKS,
                "coverage_scope": "native FA/Linear and custom RoPE are NOT claimed as FlagGems; remaining genuine FG paths retained",
            }

    profile = Profile()
    model._fengwu_ascend_infer_opt = profile
    print("[AscendInferenceOpt] " + json.dumps(profile.evidence()), flush=True)
    return profile
