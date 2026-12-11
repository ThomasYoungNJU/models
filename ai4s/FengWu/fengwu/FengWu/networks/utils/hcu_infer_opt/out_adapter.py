"""Process-local, alias-safe out support for the already validated private FG kernel.

No installed FlagGems source is edited. Unknown source/layout uses a clear error
at installation, or the original registered implementation at dispatch time.
"""

import collections
import hashlib
import importlib.util
import os
import pathlib
import sys
import types

import torch

SOURCE_SHA256 = "6175066cae05344099ee05d94989b99279b1e1ff4d1bb5997c39d21aa4089054"
HITS = collections.Counter()
PLANS = {}
ORIGINALS = {}
KERNEL = None


def install(scratch, tiles):
    global KERNEL
    import flag_gems as fg
    from flag_gems import fengwu_dispatch as route

    if ORIGINALS:
        raise RuntimeError("HCU inference out adaptation already installed in this process")
    source = pathlib.Path(fg.__file__).parent / "fengwu_hcu_tf32.py"
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise RuntimeError(
            "Unverified FG HCU kernel version; set FENGWU_HCU_INFER_OPT=off or revalidate"
        )
    text = raw.decode()
    old = "def _run(a,b,bias=None,alpha=1,beta=1,tile=(64,128,32,4)):"
    allocation = "out=torch.empty(shape,dtype=torch.float32,device=a.device)"
    if text.count(old) != 1 or text.count(allocation) != 1:
        raise RuntimeError("HCU FG out adapter source contract changed")
    text = text.replace(old, old[:-2] + ",out=None):")
    text = text.replace(allocation, allocation + " if out is None else out")
    path = pathlib.Path(scratch) / "fg_out_kernels.py"
    path.write_text(text)
    name = "_fengwu_hcu_out_kernels_" + str(os.getpid())
    spec = importlib.util.spec_from_file_location(name, path)
    KERNEL = importlib.util.module_from_spec(spec)
    sys.modules[name] = KERNEL
    spec.loader.exec_module(KERNEL)
    for key, contract in route._HCUT_PLANS.items():
        inputs = contract["inputs"]
        if key[0] == "addmm":
            a, b = inputs[1:3]
            PLANS[
                ("mm", tuple(a["shape"]), tuple(a["stride"]), tuple(b["shape"]), tuple(b["stride"]))
            ] = tuple(contract["tile"])
        elif key[0] == "bmm":
            a, b = inputs[:2]
            PLANS[
                (
                    "bmm",
                    tuple(a["shape"]),
                    tuple(a["stride"]),
                    tuple(b["shape"]),
                    tuple(b["stride"]),
                )
            ] = tuple(contract["tile"])
    for contract in tiles:
        m, n, k = contract["shape"]
        PLANS[("mm", (m, k), tuple(contract["a_stride"]), (k, n), tuple(contract["b_stride"]))] = (
            tuple(contract["tile"])
        )
    for op in ["mm_out", "addmm_out", "bmm_out"]:
        fn = getattr(fg, op)
        if not isinstance(fn, types.FunctionType) or fn.__closure__:
            raise RuntimeError("Unsupported registered FG callable: " + op)
        if not any(len(c) > 1 and c[1] is fn for c in fg._FULL_CONFIG):
            raise RuntimeError("Registered FG callable identity changed: " + op)
        prior = types.FunctionType(
            fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
        )
        prior.__kwdefaults__ = fn.__kwdefaults__
        ORIGINALS[op] = prior
        fn.__globals__["_fengwu_hcu_infer_attempt"] = attempt
        fn.__globals__["_fengwu_hcu_infer_prior_" + op] = prior
        code = (
            "def adapted(*args, **kwargs):\n"
            " result = _fengwu_hcu_infer_attempt(" + repr(op) + ", args, kwargs)\n"
            " if result is not None: return result\n"
            " return _fengwu_hcu_infer_prior_" + op + "(*args, **kwargs)\n"
        )
        namespace = {}
        exec(compile(code, str(pathlib.Path(scratch) / ("adapt_" + op + ".py")), "exec"), namespace)
        fn.__code__ = namespace["adapted"].__code__
        fn.__defaults__ = None
        fn.__kwdefaults__ = {}
    return {
        "contracts": len(PLANS),
        "adapted": list(ORIGINALS),
        "kernel_source": str(source),
        "source_sha256": SOURCE_SHA256,
    }


def attempt(op, args, kwargs):
    if os.environ.get("FENGWU_GEMS_TF32", "on") != "on":
        return None
    bias = None
    if op == "addmm_out":
        if len(args) < 3:
            return None
        bias, a, b = args[:3]
        out = kwargs.get("out", args[3] if len(args) > 3 else None)
        alpha, beta = kwargs.get("alpha", 1), kwargs.get("beta", 1)
        if not isinstance(bias, torch.Tensor) or bias.ndim != 1 or alpha != 1 or beta != 1:
            return None
    else:
        if len(args) < 2:
            return None
        a, b = args[:2]
        out = kwargs.get("out", args[2] if len(args) > 2 else None)
        alpha, beta = 1, 0
    if not all(isinstance(t, torch.Tensor) for t in [a, b, out]):
        return None
    kind = "bmm" if op == "bmm_out" else "mm"
    key = (kind, tuple(a.shape), tuple(a.stride()), tuple(b.shape), tuple(b.stride()))
    if key not in PLANS:
        return None
    tensors = [a, b, out] + ([] if bias is None else [bias])
    if not all(
        t.device.type == "cuda"
        and t.device == a.device
        and t.dtype == torch.float32
        and t.storage_offset() == 0
        for t in tensors
    ):
        return None
    if tuple(out.shape) != (*a.shape[:-1], b.shape[-1]) or not out.is_contiguous():
        return None
    if any(torch._C._is_alias_of(out, t) for t in [a, b] + ([] if bias is None else [bias])):
        return None
    HITS[op] += 1
    return KERNEL._run(a, b, bias, alpha, beta, tile=PLANS[key], out=out)
