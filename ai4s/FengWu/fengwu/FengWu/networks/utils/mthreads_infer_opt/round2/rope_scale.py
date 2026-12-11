"""Preserve every FP32 RoPE operation; fuse the subsequent Q scalar multiply."""

import ast
import collections
import inspect
import sys
import textwrap
import types

import torch
import triton
import triton.language as tl
from utils.mthreads_infer_opt import rope_pair, window_fused

CHECKER = None
HITS = collections.Counter()


@triton.jit
def paired(
    QKV,
    Q,
    K,
    S1,
    C1,
    S2,
    C2,
    SCALE,
    B: tl.constexpr,
    NH: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    TILE: tl.constexpr,
):
    z = tl.program_id(0) * TILE + tl.arange(0, TILE)
    quarter: tl.constexpr = D // 4
    valid = z < B * NH * N * quarter
    c = z % quarter
    t = (z // quarter) % N
    bh = z // (quarter * N)
    b = bh // NH
    head = bh % NH
    src = b * N * 3 * NH * D + t * 3 * NH * D + head * D + c
    dst = bh * N * D + t * D + c
    coeff = t * quarter + c
    s1 = tl.load(S1 + coeff, valid, other=0)
    c1 = tl.load(C1 + coeff, valid, other=0)
    s2 = tl.load(S2 + coeff, valid, other=0)
    c2 = tl.load(C2 + coeff, valid, other=0)
    a = tl.load(QKV + src, valid, other=0)
    b1 = tl.load(QKV + src + quarter, valid, other=0)
    a2 = tl.load(QKV + src + 2 * quarter, valid, other=0)
    b2 = tl.load(QKV + src + 3 * quarter, valid, other=0)
    ka = tl.load(QKV + src + NH * D, valid, other=0)
    kb = tl.load(QKV + src + NH * D + quarter, valid, other=0)
    ka2 = tl.load(QKV + src + NH * D + 2 * quarter, valid, other=0)
    kb2 = tl.load(QKV + src + NH * D + 3 * quarter, valid, other=0)
    scale = tl.load(SCALE)
    tl.store(Q + dst, (a * c1 - a2 * s1) * scale, valid)
    tl.store(Q + dst + quarter, (b1 * c2 - b2 * s2) * scale, valid)
    tl.store(Q + dst + 2 * quarter, (a2 * c1 + a * s1) * scale, valid)
    tl.store(Q + dst + 3 * quarter, (b2 * c2 + b1 * s2) * scale, valid)
    tl.store(K + dst, ka * c1 - ka2 * s1, valid)
    tl.store(K + dst + quarter, kb * c2 - kb2 * s2, valid)
    tl.store(K + dst + 2 * quarter, ka2 * c1 + ka * s1, valid)
    tl.store(K + dst + 3 * quarter, kb2 * c2 + kb * s2, valid)


def candidate(module, qkv, scale):
    three, b, nh, n, d = qkv.shape
    assert three == 3 and d % 4 == 0 and qkv.dtype == torch.float32 and qkv.device.type == "musa"
    assert tuple(qkv.stride()) == (nh * d, n * 3 * nh * d, d, 3 * nh * d, 1)
    assert scale.numel() == 1 and scale.dtype == torch.float32 and scale.device == qkv.device
    assert all(getattr(module, k).device == qkv.device for k in ("sin1", "cos1", "sin2", "cos2"))
    q = torch.empty((b, nh, n, d), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty_like(q)
    paired[(triton.cdiv(b * nh * n * (d // 4), 512),)](
        qkv,
        q,
        k,
        module.sin1,
        module.cos1,
        module.sin2,
        module.cos2,
        scale,
        b,
        nh,
        n,
        d,
        512,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, k


def run(module, qkv, scale):
    if CHECKER is not None:

        def reference():
            q, k = rope_pair.run(module, qkv)
            return q * scale.to(q), k

        CHECKER.check(
            ("rope_scale", tuple(qkv.shape), tuple(qkv.stride())),
            reference,
            lambda: candidate(module, qkv, scale),
            0.0,
        )
    HITS[tuple(qkv.shape)] += 1
    return candidate(module, qkv, scale)


def install(model):
    import utils.Attention as attention
    from utils.mthreads_infer_opt.round2 import (
        surface_layout,  # noqa: F401 - required during vendor initialization
    )

    current = attention.SD_attn.forward
    # Rebuild only the fingerprint-qualified source, retaining its exact closure
    # and original fallback. The surface fallback branch is left untouched.
    tree = ast.parse(textwrap.dedent(inspect.getsource(window_fused.install)))
    node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")

    class Rewrite(ast.NodeTransformer):
        def __init__(self):
            self.calls = 0
            self.multiplies = 0

        def visit_BinOp(self, n):
            n = self.generic_visit(n)
            if isinstance(n.op, ast.MatMult):
                return ast.Call(
                    func=ast.Name(id="_infer_matmul", ctx=ast.Load()),
                    args=[n.left, n.right],
                    keywords=[],
                )
            return n

        def visit_Call(self, n):
            n = self.generic_visit(n)
            if (
                isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "rope_pair"
                and n.func.attr == "run"
            ):
                assert len(n.args) == 2 and not n.keywords
                self.calls += 1
                n.func.value.id = "_rope_scale"
                n.args.append(ast.parse("self.scale", mode="eval").body)
            return n

        def visit_Assign(self, n):
            n = self.generic_visit(n)
            if (
                len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "q"
                and ast.dump(n.value) == ast.dump(ast.parse("q*self.scale.to(q)", mode="eval").body)
            ):
                self.multiplies += 1
                return None
            if (
                len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)
                and n.targets[0].id == "save_attn"
            ):
                assert ast.dump(n.value) == ast.dump(
                    ast.parse("attn.mean(dim=-3)", mode="eval").body
                )
                n.value = ast.parse(
                    'attn.mean(dim=-3) if (getattr(self,"_round2_needs_mean",True) or self._forward_hooks or self._forward_pre_hooks) else None',
                    mode="eval",
                ).body
            return n

    rewrite = Rewrite()
    node = rewrite.visit(node)
    assert rewrite.calls == rewrite.multiplies == 1
    tree = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    namespace = dict(
        current.__globals__,
        _rope_scale=sys.modules[__name__],
        _infer_matmul=__import__("operator").matmul,
    )
    exec(compile(tree, __file__ + "::<class_forward>", "exec"), namespace)
    attention.SD_attn.forward = namespace["forward"]
    changed = []
    for name, m in model.named_modules():
        if type(m).__name__ != "SD_attn" or not hasattr(m, "_surface_prior"):
            continue
        assert not m._forward_hooks and not m._forward_pre_hooks
        prior = m.forward
        tree = ast.parse(textwrap.dedent(inspect.getsource(prior)))
        rewrite = Rewrite()
        tree = ast.fix_missing_locations(rewrite.visit(tree))
        assert rewrite.calls == rewrite.multiplies == 1
        namespace = dict(
            prior.__func__.__globals__, **inspect.getclosurevars(prior.__func__).nonlocals
        )
        namespace.update(
            previous=m._surface_prior,
            _rope_scale=sys.modules[__name__],
            _infer_matmul=__import__("operator").matmul,
        )
        exec(compile(tree, __file__ + "::<surface_forward>", "exec"), namespace)
        m.forward = types.MethodType(namespace["forward"], m)
        changed.append(name)
    assert len(changed) == 5
    return {
        "strategy": "paired FP32 RoPE then Q scale, unchanged arithmetic order and FP32 rounding, fusion disabled; original retained surface fallback",
        "surface": changed,
        "FlagGems_credit": False,
    }
