"""Strict FP32 paired Q/K RoPE and layout fusion; private candidate only."""

import collections
import inspect
import sys
import textwrap

import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CHECKS = []
VERIFY = True


@triton.jit
def value_kernel(
    X, Y, B: tl.constexpr, NH: tl.constexpr, N: tl.constexpr, D: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < B * NH * N * D
    c = i % D
    t = (i // D) % N
    h = (i // (D * N)) % NH
    b = i // (D * N * NH)
    v = tl.load(X + b * N * 3 * NH * D + t * 3 * NH * D + 2 * NH * D + h * D + c, ok, other=0)
    tl.store(Y + i, v, ok)


def pack_value(qkv):
    _, b, nh, n, d = qkv.shape
    v = torch.empty((b, nh, n, d), device=qkv.device, dtype=qkv.dtype)
    value_kernel[(triton.cdiv(v.numel(), 2048),)](qkv, v, b, nh, n, d, 2048, num_warps=4)
    return v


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
    SCALED: tl.constexpr,
    TILE: tl.constexpr,
):
    z = tl.program_id(0) * TILE + tl.arange(0, TILE)
    quarter: tl.constexpr = D // 4
    total = B * NH * N * quarter
    valid = z < total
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
    q0 = a * c1 - a2 * s1
    q1 = b1 * c2 - b2 * s2
    q2 = a2 * c1 + a * s1
    q3 = b2 * c2 + b1 * s2
    if SCALED:
        factor = tl.load(SCALE)
        q0 = q0 * factor
        q1 = q1 * factor
        q2 = q2 * factor
        q3 = q3 * factor
    tl.store(Q + dst, q0, valid)
    tl.store(Q + dst + quarter, q1, valid)
    tl.store(Q + dst + 2 * quarter, q2, valid)
    tl.store(Q + dst + 3 * quarter, q3, valid)
    tl.store(K + dst, ka * c1 - ka2 * s1, valid)
    tl.store(K + dst + quarter, kb * c2 - kb2 * s2, valid)
    tl.store(K + dst + 2 * quarter, ka2 * c1 + ka * s1, valid)
    tl.store(K + dst + 3 * quarter, kb2 * c2 + kb * s2, valid)


def run(module, qkv, scale=None):
    three, b, nh, n, d = qkv.shape
    assert three == 3 and d % 4 == 0 and qkv.dtype == torch.float32 and qkv.device.type == "cuda"
    assert tuple(qkv.stride()) == (nh * d, n * 3 * nh * d, d, 3 * nh * d, 1)
    for name in ["sin1", "cos1", "sin2", "cos2"]:
        v = getattr(module, name)
        if v.device != qkv.device:
            setattr(module, name, v.to(qkv))
    q = torch.empty((b, nh, n, d), device=qkv.device, dtype=qkv.dtype)
    k = torch.empty_like(q)
    if scale is not None:
        assert scale.dtype == qkv.dtype and scale.device == qkv.device and scale.numel() == 1
    paired[(triton.cdiv(b * nh * n * (d // 4), 512),)](
        qkv,
        q,
        k,
        module.sin1,
        module.cos1,
        module.sin2,
        module.cos2,
        q if scale is None else scale,
        b,
        nh,
        n,
        d,
        scale is not None,
        TILE=512,
        num_warps=4,
        enable_fp_fusion=False,
    )
    key = (b, nh, n, d, scale is not None)
    if VERIFY and key not in HITS:
        qq, kk, _ = qkv.unbind(0)
        h, w = module.sin1.shape[:2]
        qr = module(qq.reshape(-1, h, w, d)).reshape(b, nh, n, d)
        kr = module(kk.reshape(-1, h, w, d)).reshape(b, nh, n, d)
        if scale is not None:
            qr = qr * scale
        import numpy as np

        rows = []
        for candidate, reference in [(q, qr), (k, kr)]:
            a = reference.cpu().numpy().astype(np.float64)
            b = candidate.cpu().numpy().astype(np.float64)
            dif = b - a
            rows.append(
                {
                    "bit_equal": bool(np.array_equal(a, b)),
                    "finite": bool(np.isfinite(b).all()),
                    "rrmse": float(np.sqrt(np.square(dif).sum() / max(np.square(a).sum(), 1e-300))),
                    "max_abs": float(abs(dif).max()),
                    "max_abs_normalized": float(abs(dif).max() / max(abs(a).max(), 1e-300)),
                }
            )
        CHECKS.append(
            {"shape": key, "bit_equal": all(z["bit_equal"] for z in rows), "checks": rows}
        )
        assert all(
            z["finite"] and z["rrmse"] <= 2e-7 and z["max_abs_normalized"] <= 2e-6 for z in rows
        ), CHECKS[-1]
    if not torch.compiler.is_compiling():
        HITS[key] += 1
    return q, k


def install(cache):
    import utils.Attention as m

    original = m.SD_attn.forward
    s = textwrap.dedent(inspect.getsource(original))
    lo = s.index("    q = self.position_enc(q.reshape")
    hi = s.index("    q = q * self.scale.to(q)", lo)
    s = s[:lo] + "    q, k = _rope_pair.run(self.position_enc, qkv)\n\n" + s[hi:]
    m.__dict__["_rope_pair"] = sys.modules[__name__]
    p = cache / "rope_attention.py"
    p.write_text(s)
    exec(compile(s, str(p), "exec"), m.__dict__)
    m.SD_attn.forward = m.forward
    return original
