"""Qualified C550 inference-only optimization; no installed FG file edits."""

import hashlib
import json
import os
import pathlib
import time


class State:
    def __init__(self, status):
        self.status = status
        self.enabled = status["state"] == "enabled"
        self.ready_graphs = None

    def denormalize(self, x, stds, means):
        from .denorm import run

        return run(x, stds, means)

    def ready(self):
        if not self.enabled:
            return
        from torch._dynamo.utils import counters

        self.ready_graphs = counters["stats"].get("unique_graphs", 0)
        self.status["graphs_after_prepare"] = self.ready_graphs

    def finish(self):
        if not self.enabled:
            return self.status
        from torch._dynamo.utils import counters

        from . import cat, mask_cache, native_matrix

        self.status.update(
            new_graphs_during_loop=counters["stats"].get("unique_graphs", 0) - self.ready_graphs,
            native_matrix_hits=dict(native_matrix.HITS),
            private_cat_hits=dict(cat.HITS),
            mask_cache_hits=dict(mask_cache.HITS),
        )
        return self.status


def configure(model, initial, stds, means, runtime, fg_status):
    mode = os.environ.get("FENGWU_METAX_INFER_OPT", "auto").lower()
    assert mode in ["auto", "on", "off"]
    status = {
        "state": "disabled",
        "mode": mode,
        "scope": "Metax inference only; FP32 parameters/input; AMP off; no installed FG source edits",
    }
    if mode == "off":
        status["reason"] = "explicit off"
        return State(status)
    if runtime.platform != "metax":
        status["reason"] = "not metax"
        return State(status)
    import flag_gems as fg
    import torch
    import triton

    policy = json.loads(pathlib.Path(__file__).with_name("policy.json").read_text())
    N = pathlib.Path(__file__).resolve().parents[2]
    problems = []
    if fg_status.get("state") != "enabled":
        problems.append("FlagGems is not enabled")
    if sorted(fg_status.get("unused", [])) != policy["qualified_unused"]:
        problems.append("unqualified exclusion policy")
    if torch.__version__ != policy["torch"] or triton.__version__ != policy["triton"]:
        problems.append("unqualified Torch/Triton version")
    if getattr(fg, "__version__", None) != "5.0.2":
        problems.append("unqualified FlagGems version")
    if (
        model.training
        or initial.dtype != torch.float32
        or {p.dtype for p in model.parameters()} != {torch.float32}
    ):
        problems.append("requires eval and FP32")
    if tuple(initial.shape) != (1, 138, 721, 1440) or not initial.is_contiguous(
        memory_format=torch.channels_last
    ):
        problems.append("unqualified input shape/layout")
    if (
        stds.dtype != torch.float64
        or means.dtype != torch.float64
        or tuple(stds.shape) != (1, 69, 1, 1)
        or means.shape != stds.shape
    ):
        problems.append("requires original double denormalization constants")
    if torch.is_autocast_enabled("cuda") or not torch.backends.cuda.matmul.allow_tf32:
        problems.append("requires AMP off and native TF32 on")
    if "C550" not in torch.cuda.get_device_name(initial.device):
        problems.append("unqualified device")
    for rel, wanted in policy["model_sources"].items():
        if hashlib.sha256((N / rel).read_bytes()).hexdigest() != wanted:
            problems.append("model source changed: " + rel)
    root = pathlib.Path(fg.__file__).parent
    for rel, wanted in policy["fg_sources"].items():
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != wanted:
            problems.append("FG source changed: " + rel)
    if problems:
        status["reason"] = "; ".join(problems)
        if mode == "on":
            raise RuntimeError(status)
        return State(status)
    cache = pathlib.Path(
        os.environ.get(
            "FENGWU_METAX_INFER_CACHE_DIR", str(N.parent / "TempFile/metax_infer_opt_20261016")
        )
    )
    for sub in ["triton", "inductor", "tmp", "native", "generated"]:
        (cache / sub).mkdir(parents=True, exist_ok=True)
    for key, sub in [
        ("TRITON_CACHE_DIR", "triton"),
        ("TORCHINDUCTOR_CACHE_DIR", "inductor"),
        ("TMPDIR", "tmp"),
    ]:
        os.environ.setdefault(key, str(cache / sub))
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    from . import cat, global_softmax, mask_cache, native_matrix, rope

    # Compile/load before applying any process-local dispatcher changes.
    native_matrix.load(cache / "native")
    native_matrix.install(model, policy["linear_contracts"], policy["weight_pack_policy"])
    cat.VERIFY = False
    cat.install()
    rope.VERIFY = False
    rope.install(cache / "generated")
    mask_cache.install(model)
    global_softmax.WARPS = policy["softmax_warps"]
    global_softmax.install()
    moved = 0
    for _, m in model.named_modules():
        for key in ["scale", "sin1", "cos1", "sin2", "cos2"]:
            v = getattr(m, key, None)
            if isinstance(v, torch.Tensor) and v.device != initial.device:
                setattr(m, key, v.to(initial.device))
                moved += 1
    torch.backends.cudnn.benchmark = True
    cpu_rng = torch.get_rng_state()
    device_rng = torch.cuda.get_rng_state(initial.device)
    try:
        with torch.inference_mode():
            temp = model(initial)
            runtime.synchronize()
            del temp
    finally:
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(device_rng, initial.device)
        runtime.synchronize()
    from torch._dynamo.backends.registry import lookup_backend

    selected = lookup_backend("inductor")
    graphs = []
    generated = cache / "generated" / str(os.getpid())
    generated.mkdir(exist_ok=False)

    def backend(gm, inputs):
        record = {"index": len(graphs) + 1, "nodes": len(list(gm.graph.nodes))}
        graphs.append(record)
        source = gm.code
        (generated / ("graph_" + str(record["index"]) + ".py")).write_text(source)
        record["sha256"] = hashlib.sha256(source.encode()).hexdigest()
        t = time.perf_counter()
        try:
            result = selected(
                gm,
                inputs,
                config_patches={
                    "compile_threads": 2,
                    "comprehensive_padding": False,
                    "triton.cudagraphs": False,
                },
            )
            record["success"] = True
            return result
        finally:
            record["seconds"] = time.perf_counter() - t
            print("[MetaXInferOpt compile] " + json.dumps(record), flush=True)

    torch._dynamo.config.suppress_errors = False
    torch._dynamo.config.cache_size_limit = 64
    branches = []
    for name, m in list(model.named_modules()):
        if name == "enc.enc_list.0.layers.0":
            continue
        if type(m).__name__ in ["BasicLayer", "BasicLayer_up"]:
            m.forward = torch.compile(m.forward, backend=backend, fullgraph=False, dynamic=False)
            branches.append(name)
    model.net.forward = torch.compile(
        model.net.forward, backend=backend, fullgraph=False, dynamic=False
    )
    branches.append("net")
    status.update(
        state="enabled",
        torch=torch.__version__,
        triton=triton.__version__,
        preloaded_constants=moved,
        cache=str(cache),
        generated=str(generated),
        graphs=graphs,
        compiled_branches=branches,
        eager_representative="enc.enc_list.0.layers.0",
        softmax_warps=policy["softmax_warps"],
        weight_pack_policy=policy["weight_pack_policy"],
        coverage_scope="independently validated fixed20 API kinds; native and private kernels not credited to FG",
    )
    return State(status)
