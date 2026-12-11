"""Validated BW1000 inference-only partial compilation, FG-on, FP32 public tensors.

The useful surface encoder/decoder stay eager. No dummy operators, native GEMM
replacement, model/weight cast, algorithm change or installed package mutation.
"""

import collections
import json
import os
import pathlib
import socket
import tempfile
import time

import torch

VERSION = "hcu-fengwu-infer-20261016-v1"


def configure(model, initial_input, runtime, flag_gems_status):
    mode = os.environ.get("FENGWU_HCU_INFER_OPT", "auto").lower()
    if mode not in ["auto", "on", "off", "0", "1", "false", "true"]:
        raise ValueError("FENGWU_HCU_INFER_OPT must be auto/on/off")
    if runtime.platform != "hcu" or mode in ["off", "0", "false"]:
        return None
    if flag_gems_status.get("state") != "enabled":
        if mode in ["on", "1", "true"]:
            raise RuntimeError(
                "HCU inference optimization requires FlagGems on; use OPT=off for native baseline"
            )
        print("[HCUInferOpt] disabled: FlagGems is not enabled", flush=True)
        return None
    if (
        model.training
        or initial_input.dtype != torch.float32
        or any(p.dtype != torch.float32 for p in model.parameters())
    ):
        raise RuntimeError("HCU optimization requires eval model with FP32 parameters/input")
    if not runtime.available or not str(
        torch.cuda.get_device_properties(initial_input.device).gcnArchName
    ).startswith("gfx936"):
        raise RuntimeError("HCU inference optimization validated only on BW1000 gfx936")
    if str(torch.__version__).split("+")[0] != "2.10.0":
        raise RuntimeError("Unvalidated HCU Torch version; use FENGWU_HCU_INFER_OPT=off")
    return Optimization(model, initial_input)


class Optimization:
    def __init__(self, model, initial_input):
        from flag_gems import fengwu_dispatch as route
        from torch._dynamo.backends.registry import lookup_backend

        from . import out_adapter

        self.model = model
        self.initial_input = initial_input
        self.graphs = []
        self.tile_hits = collections.Counter()
        self.tiles = json.loads(pathlib.Path(__file__).with_name("tiles.json").read_text())["tiles"]
        project = pathlib.Path(__file__).resolve().parents[3]
        cache = pathlib.Path(
            os.environ.get(
                "FENGWU_HCU_OPT_CACHE_DIR", str(project / "TempFile/hcu_infer_opt_20261016")
            )
        )
        work = cache / "runs" / socket.gethostname()
        work.mkdir(parents=True, exist_ok=True)
        self.scratch = pathlib.Path(tempfile.mkdtemp(prefix=str(os.getpid()) + "_", dir=work))
        self.adapter = out_adapter
        self.out_status = out_adapter.install(self.scratch, self.tiles)
        self.preloaded = []
        for name, module in model.named_modules():
            for attr in ["scale", "sin1", "cos1", "sin2", "cos2"]:
                value = getattr(module, attr, None)
                if isinstance(value, torch.Tensor) and value.device.type == "cpu":
                    device_value = value.to(initial_input.device)
                    if not torch.equal(value, device_value.cpu()):
                        raise RuntimeError("Preloaded constant changed: " + name + "." + attr)
                    setattr(module, attr, device_value)
                    self.preloaded.append(name + "." + attr)
        plans = {
            (tuple(c["shape"]), tuple(c["a_stride"]), tuple(c["b_stride"])): tuple(c["tile"])
            for c in self.tiles
        }
        prior_plan = route.hcu_tf32_plan

        def plan(kind, *tensors, alpha=1, beta=1):
            if (
                kind == "addmm"
                and alpha == beta == 1
                and len(tensors) == 3
                and os.environ.get("FENGWU_GEMS_TF32", "on") == "on"
            ):
                bias, a, b = tensors
                key = ((a.shape[0], b.shape[1], a.shape[1]), tuple(a.stride()), tuple(b.stride()))
                if (
                    key in plans
                    and bias.ndim == 1
                    and all(
                        t.device.type == "cuda"
                        and t.device == a.device
                        and t.dtype == torch.float32
                        and t.storage_offset() == 0
                        for t in tensors
                    )
                ):
                    self.tile_hits["FG_addmm_tuned"] += 1
                    return plans[key]
            return prior_plan(kind, *tensors, alpha=alpha, beta=beta)

        route.hcu_tf32_plan = plan
        self.backend_impl = lookup_backend("inductor")
        torch._dynamo.config.suppress_errors = False
        torch._dynamo.config.cache_size_limit = 64
        self.eager_branches = ["enc.enc_list.0", "dec.dec_list.0"]
        self.compiled_branches = []
        for group_name, group in [
            ("enc.enc_list", model.enc.enc_list),
            ("dec.dec_list", model.dec.dec_list),
        ]:
            for index, module in enumerate(group):
                if index == 0:
                    continue
                module.forward = torch.compile(
                    module.forward, backend=self._backend, fullgraph=False, dynamic=False
                )
                self.compiled_branches.append(group_name + "." + str(index))
        model.net.forward = torch.compile(
            model.net.forward, backend=self._backend, fullgraph=False, dynamic=False
        )
        self.compiled_branches.append("net")
        print(
            "[HCUInferOpt] "
            + json.dumps(
                {
                    "state": "enabled",
                    "version": VERSION,
                    "dtype": "FP32",
                    "AMP": False,
                    "eager_branches": self.eager_branches,
                    "compiled_branches": self.compiled_branches,
                    "preloaded_constants": len(self.preloaded),
                    "out": self.out_status,
                    "scratch": str(self.scratch),
                    "scope": "inference process only; no installed FG/weights/source changes",
                }
            ),
            flush=True,
        )

    def _backend(self, graph, inputs):
        record = {"index": len(self.graphs) + 1, "nodes": len(list(graph.graph.nodes))}
        self.graphs.append(record)
        (self.scratch / ("graph_" + str(record["index"]) + ".py")).write_text(graph.code)
        start = time.perf_counter()
        try:
            result = self.backend_impl(
                graph,
                inputs,
                config_patches={
                    "compile_threads": 1,
                    "comprehensive_padding": False,
                    "triton.cudagraphs": False,
                },
            )
            record["success"] = True
            return result
        finally:
            record["seconds"] = time.perf_counter() - start
            print("[HCUInferOpt] graph=" + json.dumps(record), flush=True)

    def prepare(self, means_device, stds_device, runtime):
        # Identical useful forecast starts from the original input after this
        # disposable AR preparation; all cold setup is outside the timed loop.
        cpu_rng = torch.get_rng_state()
        gpu_rng = runtime.module.get_rng_state(self.initial_input.device)
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                value = self.initial_input.clone(memory_format=torch.preserve_format)
                for _ in range(3):
                    output = self.model(value)
                    value = torch.cat((value[:, 69:], output[:, :69]), dim=1)
                    prediction = output[:, :69] * stds_device + means_device
                    runtime.synchronize()
                    host = prediction.cpu().numpy()
                    del prediction, host
                del value, output
        finally:
            runtime.synchronize()
            torch.set_rng_state(cpu_rng)
            runtime.module.set_rng_state(gpu_rng, self.initial_input.device)
            runtime.synchronize()
        self.formal_graph_count = len(self.graphs)
        self.formal_hits = dict(self.adapter.HITS)
        self.formal_tile_hits = dict(self.tile_hits)
        print(
            "[HCUInferOpt] preparation="
            + json.dumps(
                {
                    "iterations": 3,
                    "seconds": time.perf_counter() - start,
                    "graphs": self.formal_graph_count,
                    "rng_restored": True,
                    "real_input_unchanged": True,
                }
            ),
            flush=True,
        )

    def finish(self):
        data = {
            "version": VERSION,
            "graphs": self.graphs,
            "new_graphs_during_loop": len(self.graphs) - self.formal_graph_count,
            "formal_out_fast_hits": {
                k: v - self.formal_hits.get(k, 0) for k, v in self.adapter.HITS.items()
            },
            "formal_tile_hits": {
                k: v - self.formal_tile_hits.get(k, 0) for k, v in self.tile_hits.items()
            },
        }
        print("[HCUInferOpt] summary=" + json.dumps(data), flush=True)
        (self.scratch / "summary.json").write_text(json.dumps(data, indent=2))
