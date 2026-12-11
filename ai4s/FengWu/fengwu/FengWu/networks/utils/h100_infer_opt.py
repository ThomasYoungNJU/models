"""H100 inference Inductor entry; no precision/model/IO algorithm changes."""

import hashlib
import json
import os
import pathlib
import time


class State:
    def __init__(self):
        self.status = {
            "state": "disabled",
            "mode": os.environ.get("FENGWU_TORCH_COMPILE", "auto").lower(),
        }
        self.enabled = False
        self.graphs_before = 0

    def prime(self, model, initial, runtime):
        if not self.enabled:
            return
        import torch

        cpu = torch.get_rng_state()
        gpu = torch.cuda.get_rng_state(initial.device)
        try:
            with torch.inference_mode():
                discard = model(initial)
                runtime.synchronize()
                del discard
        finally:
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(gpu, initial.device)
            runtime.synchronize()

    def ready(self):
        if not self.enabled:
            return
        from torch._dynamo.utils import counters

        self.graphs_before = counters["stats"].get("unique_graphs", 0)
        self.status["graphs_after_prepare"] = self.graphs_before

    def finish(self):
        if not self.enabled:
            return self.status
        from torch._dynamo.utils import counters

        self.status.update(
            new_graphs_during_loop=counters["stats"].get("unique_graphs", 0) - self.graphs_before,
            graph_breaks=dict(counters.get("graph_break", {})),
        )
        return self.status


def configure(model, runtime, fg_status):
    s = State()
    mode = s.status["mode"]
    if mode not in ["auto", "on", "off"]:
        raise ValueError("FENGWU_TORCH_COMPILE must be auto/on/off")
    if mode == "off":
        s.status["reason"] = "explicit off"
        return model, s
    if runtime.platform != "nvidia":
        s.status["reason"] = "not NVIDIA"
        return model, s
    import torch

    reasons = []
    if fg_status["state"] not in ["disabled", "disabled_auto"]:
        reasons.append("requires native Torch / FlagGems disabled")
    if torch.__version__ != "2.10.0a0+b558c986e8.nv25.11":
        reasons.append("unqualified Torch version")
    if "H100" not in torch.cuda.get_device_name():
        reasons.append("unqualified GPU model")
    if (
        model.training
        or {p.dtype for p in model.parameters()} != {torch.float32}
        or torch.is_autocast_enabled("cuda")
    ):
        reasons.append("requires eval / FP32 / AMP off")
    if reasons:
        s.status["reason"] = "; ".join(reasons)
        if mode == "on":
            raise RuntimeError(s.status)
        return model, s
    cache = pathlib.Path(
        os.environ.get(
            "FENGWU_H100_COMPILE_CACHE_DIR",
            str(pathlib.Path(__file__).resolve().parents[2] / "TempFile/h100_compile_20261016"),
        )
    )
    for key, sub in [
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TRITON_CACHE_DIR", "triton"),
        ("TMPDIR", "tmp"),
    ]:
        p = cache / sub
        p.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(p))
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    import torch._dynamo
    from torch._dynamo.backends.registry import lookup_backend

    torch._dynamo.config.suppress_errors = False
    selected = lookup_backend("inductor")
    graphs = []

    def backend(gm, inputs):
        d = {
            "index": len(graphs) + 1,
            "nodes": len(list(gm.graph.nodes)),
            "sha256": hashlib.sha256(gm.code.encode()).hexdigest(),
        }
        graphs.append(d)
        t = time.perf_counter()
        try:
            result = selected(gm, inputs, config_patches={"compile_threads": 2})
            d["success"] = True
            return result
        finally:
            d["seconds"] = time.perf_counter() - t
            print("[H100Inductor graph] " + json.dumps(d), flush=True)

    parameters = [id(p) for p in model.parameters()]
    compiled = torch.compile(model, backend=backend, fullgraph=False, dynamic=False)
    assert parameters == [id(p) for p in compiled.parameters()], "Parameter identity changed"
    s.enabled = True
    s.status.update(
        state="enabled",
        backend="inductor",
        torch=torch.__version__,
        graphs=graphs,
        cache=str(cache),
        scope="inference only; FP32; AMP off; native precision switches unchanged",
        precision={
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
        },
    )
    return compiled, s
