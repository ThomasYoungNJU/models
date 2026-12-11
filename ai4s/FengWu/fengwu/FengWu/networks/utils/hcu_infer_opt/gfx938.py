"""Frozen BW1101 inference lifecycle: admission, preparation and cleanup.

No training mutation, runtime tuning, SDK patch, or research-directory lookup.
All costly numerical component checks happen in disposable preparation steps.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CONTRACT = Path(__file__).with_name("gfx938_contract.json")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_sources():
    contract = json.loads(CONTRACT.read_text(encoding="utf8"))
    for relative, expected in contract["source_SHA256"].items():
        if digest(ROOT / relative) != expected:
            raise RuntimeError("Unqualified HCU inference source: " + relative)
    return contract


def configure(model, initial, runtime, flaggems):
    import torch
    import triton

    contract = verify_sources()
    required = contract["runtime"]
    if runtime.platform != "hcu" or not runtime.available:
        raise RuntimeError("gfx938 optimization needs an available HCU")
    if torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0:
        raise RuntimeError("Expose exactly the explicitly selected HCU, as logical0")
    architecture = torch.cuda.get_device_properties(initial.device).gcnArchName
    if not architecture.startswith(required["architecture"]):
        raise RuntimeError("Unqualified HCU architecture: " + architecture)
    if (
        str(torch.__version__).split("+")[0] != required["torch"]
        or str(triton.__version__) != required["triton"]
    ):
        raise RuntimeError("Unqualified HCU Torch/Triton versions")
    if str(torch.version.hip) != required["hip"]:
        raise RuntimeError("Unqualified HCU HIP version")
    if model.training or type(model).__name__ != "LGUnet_all":
        raise RuntimeError("The accepted HCU path is inference-only LGUnet_all")
    if tuple(initial.shape) != (1, 138, 721, 1440) or initial.dtype != torch.float32:
        raise RuntimeError("HCU inference input shape/dtype changed")
    if any(p.dtype != torch.float32 for p in model.parameters()) or torch.is_autocast_enabled(
        "cuda"
    ):
        raise RuntimeError("Keep FP32 parameters/input and AMP disabled")
    if flaggems.get("state") != "enabled" or sorted(flaggems.get("effective_unused", [])) != [
        "add",
        "cat",
        "copy_",
    ]:
        raise RuntimeError("Keep qualified FlagGems registration/exclusions")
    if os.environ.get("FENGWU_GEMS_TF32", "on").lower() != "on":
        raise RuntimeError(
            "Keep the accepted project TF32-RNE policy, or explicitly disable this optimization"
        )
    if torch.backends.cuda.matmul.allow_tf32 or not torch.backends.cudnn.allow_tf32:
        raise RuntimeError("Native Torch precision differs from accepted auto baseline")
    assets = Path(os.environ.get("FENGWU_MODEL_PATH", str(ROOT / "FengWu/model")))
    for name, expected in contract["inference_asset_SHA256"].items():
        if digest(assets / name) != expected:
            raise RuntimeError("HCU inference asset changed: " + name)
    return Handle(model, initial, runtime, contract)


class Handle:
    enabled = True

    def __init__(self, model, initial, runtime, contract):
        from fengwu_gems.inference.hcu import layouts, residual_norm, routing

        self.model, self.initial, self.runtime = model, initial, runtime
        self.contract = contract
        self.parameters = {name: p.data_ptr() for name, p in model.named_parameters()}
        self.constants = None
        self.parallel_ready = self.closed = False
        cache = Path(
            os.environ.get("FENGWU_HCU_OPT_CACHE_DIR", "/root/yanglei_fengwu_hcu_infer_v1")
        )
        work = cache / "runs" / socket.gethostname() / str(os.getpid())
        work.mkdir(parents=True, exist_ok=False)
        self.status = {
            "state": "enabled",
            "version": contract["version"],
            "hardware": "BW1101/gfx938",
            "public_dtype": "FP32",
            "AMP": False,
            "workers": 2,
            "torch_compile": False,
            "native_Torch_precision_changed": False,
            "vendor_BLAS_is_not_FG": True,
        }
        self.status["layouts"] = layouts.install(model, work, pack=True)
        self.status["matrix_routes"] = routing.install(model)
        self.status["residual_norm"] = residual_norm.install(model)
        print("[HCUInferOpt] " + json.dumps(self.status, ensure_ascii=False), flush=True)

    def denorm(self, value, stds, means):
        from utils.thead_infer_opt import denorm_candidate

        self.constants = (stds, means)
        return denorm_candidate.run(value, stds, means)

    def ready(self):
        """After three sequential prep steps, warm the frozen parallel schedule.

        The normal entry still executes its additional untimed step afterwards.
        Every disposable AR input and RNG state is isolated from the forecast.
        """
        import torch
        from fengwu_gems.inference.hcu import branch_streams

        if self.parallel_ready or self.constants is None:
            raise RuntimeError("HCU preparation lifecycle called out of order")
        self.status["branch_scheduling"] = branch_streams.install(self.model, workers=2)
        stds, means = self.constants
        cpu_rng = torch.get_rng_state()
        device_rng = self.runtime.module.get_rng_state(self.initial.device)
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                x = self.initial.clone(memory_format=torch.preserve_format)
                for _ in range(3):
                    output = self.model(x)
                    x = torch.cat((x[:, 69:], output[:, :69]), dim=1)
                    prediction = self.denorm(output[:, :69], stds, means)
                    self.runtime.synchronize()
                    host = prediction.cpu().numpy()
                    del host, prediction, output
                del x
        finally:
            self.runtime.synchronize()
            torch.set_rng_state(cpu_rng)
            self.runtime.module.set_rng_state(device_rng, self.initial.device)
            self.runtime.synchronize()
        self.parallel_ready = True
        self.status["parallel_preparation_s"] = time.perf_counter() - start
        print(
            "[HCUInferOpt] parallel preparation (excluded from40 loop): {:.6f}s".format(
                self.status["parallel_preparation_s"]
            ),
            flush=True,
        )

    def finish(self):
        from fengwu_gems.inference.hcu import branch_streams, private_xf32, routing, scaled_rne

        if self.closed:
            return self.status
        self.runtime.synchronize()
        if self.parameters != {name: p.data_ptr() for name, p in self.model.named_parameters()}:
            raise RuntimeError("HCU parameter storage unexpectedly changed")
        self.status.update(
            parameter_storage_unchanged=True,
            scheduling_calls=dict(branch_streams.CALLS),
            matrix_contract_calls=dict(routing.HITS),
            project_matrix_calls=dict(scaled_rne.HITS),
            vendor_matrix_calls_not_FG=dict(private_xf32.HITS),
            qualified_source_SHA256=self.contract["source_SHA256"],
        )
        # Every stream has completed. Destroy its private BLAS handle before
        # releasing worker-owned streams; no background workers survive exit.
        private_xf32.close()
        branch_streams.close()
        self.closed = True
        output = Path(
            os.environ.get("FENGWU_METRICS_DIR", os.environ.get("FENGWU_OUTPUT_DIR", "."))
        )
        output.mkdir(parents=True, exist_ok=True)
        (output / "hcu_inference_optimization.json").write_text(
            json.dumps(self.status, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
        return self.status
