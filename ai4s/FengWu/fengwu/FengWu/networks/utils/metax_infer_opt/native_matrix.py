"""Guarded process-local native routes. Never credit these kernels to FG."""

import collections
import fcntl
import hashlib
import importlib
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import sysconfig
import types

import torch

MOD = None
HITS = collections.Counter()
PARAMS = {}
PACK_POLICY = set()
PACK_CACHE = {}
PROFILE_ACTIVE = False


def profile_active():
    return PROFILE_ACTIVE or bool(getattr(sys.modules.get("profile_hooks"), "ACTIVE", False))


def load(directory):
    global MOD
    if MOD is not None:
        return
    from torch.utils.cpp_extension import include_paths

    b = pathlib.Path(directory)
    b.mkdir(parents=True, exist_ok=True)
    lib = pathlib.Path(torch.__file__).parent / "lib"
    name = "fengwu_metax_native_matrix_20261016"
    src = pathlib.Path(__file__).with_suffix(".cpp")
    out = b / (name + sysconfig.get_config_var("EXT_SUFFIX"))
    meta = b / "build.json"
    contract = {
        "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "abi": int(torch._C._GLIBCXX_USE_CXX11_ABI),
        "use_maca": True,
    }
    with (b / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (
            not out.exists()
            or not meta.exists()
            or json.loads(meta.read_text()).get("contract") != contract
        ):
            tmp = out.with_name(out.name + ".tmp." + str(os.getpid()))
            cmd = [
                "g++",
                "-O3",
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-DUSE_MACA",
                "-DTORCH_EXTENSION_NAME=" + name,
                "-DTORCH_API_INCLUDE_EXTENSION_H",
                "-D_GLIBCXX_USE_CXX11_ABI=" + str(contract["abi"]),
            ]
            for p in include_paths() + [sysconfig.get_path("include")]:
                cmd += ["-I", p]
            cmd += [
                str(src),
                "-L",
                str(lib),
                "-Wl,-rpath," + str(lib),
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_python",
                "-lc10",
                "-ltorch_cuda",
                "-lc10_cuda",
                "-o",
                str(tmp),
            ]
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            record = {
                "contract": contract,
                "command": cmd,
                "exit": run.returncode,
                "stdout": run.stdout,
                "stderr": run.stderr,
            }
            assert run.returncode == 0, record
            tmp.replace(out)
            meta.write_text(json.dumps(record, indent=2))
    spec = importlib.util.spec_from_file_location(name, out)
    MOD = importlib.util.module_from_spec(spec)
    sys.modules[name] = MOD
    spec.loader.exec_module(MOD)


def install(model, contracts, pack_policy):
    import flag_gems as fg

    PARAMS.update({p.data_ptr(): p for p in model.parameters()})
    PACK_POLICY.update(map(tuple, pack_policy))
    contracts = set(map(tuple, contracts))
    g = importlib.import_module("flag_gems.ops.bmm")
    prior_kernel = g.bmm_kernel

    class SelectedNative:
        def __getitem__(self, grid):
            def call(a, b, out, m, n, k, *strides, **kw):
                contract = (int(a.shape[0]), int(m), int(n), int(k))
                ok = (
                    contract in [(6, 16200, 16200, 192), (6, 16200, 192, 16200)]
                    and all(t.dtype == torch.float32 and t.device == a.device for t in [a, b, out])
                    and a.device.type == "cuda"
                    and not torch.is_grad_enabled()
                    and torch.backends.cuda.matmul.allow_tf32
                    and tuple(out.shape) == (contract[0], m, n)
                    and not any(torch._C._is_alias_of(out, t) for t in [a, b])
                )
                if ok:
                    HITS[str(contract)] += 1
                    if profile_active():
                        with torch.profiler.record_function("NATIVE::bmm"):
                            return MOD.bmm_out(a, b, out)
                    return MOD.bmm_out(a, b, out)
                return prior_kernel[grid](a, b, out, m, n, k, *strides, **kw)

            return call

    g.bmm_kernel = SelectedNative()
    fn = fg.addmm_out
    assert isinstance(fn, types.FunctionType) and not fn.__closure__
    prior = types.FunctionType(
        fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
    )
    prior.__kwdefaults__ = fn.__kwdefaults__

    def attempt(args, kw):
        if len(args) < 3:
            return None
        bias, a, b = args[:3]
        out = kw.get("out", args[3] if len(args) > 3 else None)
        if not all(isinstance(t, torch.Tensor) for t in [bias, a, b, out]):
            return None
        if (
            kw.get("alpha", 1) != 1
            or kw.get("beta", 1) != 1
            or torch.is_grad_enabled()
            or not torch.backends.cuda.matmul.allow_tf32
        ):
            return None
        if (
            a.ndim != 2
            or b.ndim != 2
            or (a.shape[0], b.shape[1], a.shape[1]) not in contracts
            or a.shape[1] != b.shape[0]
            or tuple(bias.shape) != (b.shape[1],)
            or tuple(out.shape) != (a.shape[0], b.shape[1])
            or not out.is_contiguous()
        ):
            return None
        if not all(
            t.device.type == "cuda" and t.device == a.device and t.dtype == torch.float32
            for t in [bias, a, b, out]
        ):
            return None
        if any(torch._C._is_alias_of(out, t) for t in [a, b, bias]):
            return None
        key = (a.shape[0], b.shape[1], a.shape[1])
        ptr = b.data_ptr()
        if key in PACK_POLICY and ptr in PARAMS:
            cache_key = (ptr, tuple(b.shape), tuple(b.stride()), PARAMS[ptr]._version)
            if cache_key not in PACK_CACHE:
                PACK_CACHE[cache_key] = b.contiguous()
            b = PACK_CACHE[cache_key]
        HITS["native_addmm_out"] += 1
        if profile_active():
            with torch.profiler.record_function("NATIVE::addmm"):
                return MOD.addmm_out(bias, a, b, out)
        return MOD.addmm_out(bias, a, b, out)

    fn.__globals__.update(_metax_native_addmm_attempt=attempt, _metax_native_addmm_prior=prior)
    ns = {}
    exec(
        "def route(*args,**kwargs):\n y=_metax_native_addmm_attempt(args,kwargs)\n if y is not None:return y\n return _metax_native_addmm_prior(*args,**kwargs)\n",
        ns,
    )
    fn.__code__ = ns["route"].__code__
    fn.__defaults__ = None
    fn.__kwdefaults__ = {}
