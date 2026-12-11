"""Frozen, measured matrix dispatch; no runtime tuning or experiment dependency."""

import collections
import json
from pathlib import Path

HITS = collections.Counter()


def install(model):
    """Install only measured winning actual-Linear contracts, not all GEMMs."""
    import inspect
    import textwrap
    import types

    import torch
    import utils.Attention as attention

    from . import private_xf32 as native_xf32
    from . import scaled_rne as fastpacked

    root = Path(__file__).parent
    data = json.loads((root / "qualified_shapes.json").read_text())
    rules = {}
    for r in data["selection"]:
        assert r["speedup"] > 1.1 and r["component_rrmse_percent"] < 0.05
        assert r["strategy"] in ("native_xf32", "fast_mul")
        rules[r["M"], r["K"], r["N"], tuple(r["a_stride"]), tuple(r["b_stride"])] = r
    pointers = {p.data_ptr() for p in model.parameters()}
    fastpacked.STATIC_POINTERS.update(pointers)
    native_xf32.STATIC_POINTERS.update(pointers)
    selected = []
    for name, mod in model.named_modules():
        if type(mod) is not torch.nn.Linear or name.startswith("enc.enc_list.0."):
            continue
        if not any(k[1:3] == (mod.in_features, mod.out_features) for k in rules):
            continue
        prior = mod.forward

        def forward(self, x, prior=prior, name=name):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.dtype != torch.float32
                or (x.device.type != "cuda")
                or (not x.is_contiguous())
            ):
                return prior(x)
            a = x.reshape(-1, x.shape[-1])
            b = self.weight.t()
            rule = rules.get(
                (a.shape[0], a.shape[1], b.shape[1], tuple(a.stride()), tuple(b.stride()))
            )
            if rule is None or self.bias is None:
                return prior(x)
            fn = native_xf32.run if rule["strategy"] == "native_xf32" else fastpacked.run_mul
            y = fn(a, b, self.bias, tuple(rule["tile"]))
            if not torch.compiler.is_compiling():
                HITS[rule["strategy"] + "_" + name] += 1
            return y.reshape(*x.shape[:-1], self.out_features)

        mod.forward = types.MethodType(forward, mod)
        selected.append(name)

    def qk(q, k):
        if (
            q.shape == k.shape == (1, 6, 16200, 192)
            and q.dtype == k.dtype == torch.float32
            and (q.device == k.device)
            and (q.device.type == "cuda")
            and (not torch.is_grad_enabled())
        ):
            a = q.reshape(6, 16200, 192)
            b = k.reshape(6, 16200, 192).transpose(-1, -2)
            out = native_xf32.run(a, b, batched=True)
            if not torch.compiler.is_compiling():
                HITS["native_private_XF32_global_QK"] += 1
            return out.reshape(1, 6, 16200, 16200)
        return q @ k.transpose(-1, -2)

    def pv(attn, v):
        if (
            attn.shape == (1, 6, 16200, 16200)
            and v.shape == (1, 6, 16200, 192)
            and (attn.dtype == v.dtype == torch.float32)
            and (attn.device == v.device)
            and (attn.device.type == "cuda")
            and (not torch.is_grad_enabled())
        ):
            out = native_xf32.run(
                attn.reshape(6, 16200, 16200), v.reshape(6, 16200, 192), batched=True
            )
            HITS["qualified_native_strided_global_PV"] += 1
            return out.reshape(1, 6, 16200, 192)
        return attn @ v

    old = attention.SD_attn.forward
    source = textwrap.dedent(inspect.getsource(old))
    token = "attn = q @ k.transpose(-2, -1)"
    assert source.count(token) == 1
    source = source.replace(token, "attn=_selected_qk(q,k)")
    measured = data["bmm"]
    assert any(
        r["a_shape"] == [6, 16200, 16200]
        and r["b_shape"] == [6, 16200, 192]
        and (r["speedup"] > 1.1)
        and (r["rrmse_percent"] < 0.05)
        for r in measured["selection"]
    )
    assert source.count("prod = attn @ v") == 1
    source = source.replace("prod = attn @ v", "prod=_selected_pv(attn,v)")
    closure = inspect.getclosurevars(old)
    namespace = dict(old.__globals__, **closure.nonlocals, _selected_qk=qk, _selected_pv=pv)
    exec(compile(source, str(Path(__file__)) + "::<selected_attention>", "exec"), namespace)
    attention.SD_attn.forward = namespace[old.__name__]
    return {
        "strategy": "Measured per-shape winning Linear contracts plus qualified global QK",
        "contracts": list(data["selection"]),
        "modules": selected,
        "original_surface_branch_retained": True,
        "global_Torch_precision_changed": False,
        "native_vendor_GEMM_is_not_FG": True,
        "selection_source": str(root / "qualified_shapes.json"),
        "opaque_custom_op": False,
        "qualified_strided_global_PV": True,
    }
