"""Fuse Q/K layout materialization and strict RoPE from original QKV storage."""

import collections
import inspect
import pathlib
import sys
import textwrap

import torch
import triton
import triton.language as tl

# Set by the Ascend session before generating the specialized function.
GENERATED_DIR: pathlib.Path | None = None
ACTIVE = False
HITS = collections.Counter()
CHECKS = []
POLICY = {}


@triton.jit
def qk_kernel(
    X,
    Q,
    K,
    S1,
    C1,
    S2,
    C2,
    B: tl.constexpr,
    NH: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    TI: tl.constexpr,
):
    i = tl.program_id(1) * TI + tl.arange(0, TI)[:, None, None]
    j = tl.program_id(2) * 12 + tl.arange(0, 12)[None, :, None]
    quarter: tl.constexpr = D // 4
    c = tl.arange(0, quarter)[None, None, :]
    valid = (i < H) & (j < W)
    trig = (i * W + j) * quarter + c
    s1 = tl.load(S1 + trig, valid, other=0)
    c1 = tl.load(C1 + trig, valid, other=0)
    s2 = tl.load(S2 + trig, valid, other=0)
    c2 = tl.load(C2 + trig, valid, other=0)
    for n in range(BN):
        bh = tl.program_id(0) * BN + n
        b = bh // NH
        head = bh % NH
        mask = valid & (b < B)
        source = b * H * W * 3 * NH * D + (i * W + j) * 3 * NH * D + head * D + c
        dest = bh * H * W * D + (i * W + j) * D + c
        q11 = tl.load(X + source, mask, other=0)
        q21 = tl.load(X + source + quarter, mask, other=0)
        q12 = tl.load(X + source + 2 * quarter, mask, other=0)
        q22 = tl.load(X + source + 3 * quarter, mask, other=0)
        k11 = tl.load(X + source + NH * D, mask, other=0)
        k21 = tl.load(X + source + NH * D + quarter, mask, other=0)
        k12 = tl.load(X + source + NH * D + 2 * quarter, mask, other=0)
        k22 = tl.load(X + source + NH * D + 3 * quarter, mask, other=0)
        y11 = q11 * c1 - q12 * s1
        y21 = q21 * c2 - q22 * s2
        y12 = q12 * c1 + q11 * s1
        y22 = q22 * c2 + q21 * s2
        z11 = k11 * c1 - k12 * s1
        z21 = k21 * c2 - k22 * s2
        z12 = k12 * c1 + k11 * s1
        z22 = k22 * c2 + k21 * s2
        tl.store(Q + dest, y11, mask)
        tl.store(Q + dest + quarter, y21, mask)
        tl.store(Q + dest + 2 * quarter, y12, mask)
        tl.store(Q + dest + 3 * quarter, y22, mask)
        tl.store(K + dest, z11, mask)
        tl.store(K + dest + quarter, z21, mask)
        tl.store(K + dest + 2 * quarter, z12, mask)
        tl.store(K + dest + 3 * quarter, z22, mask)


def run(module, qkv, bn=None, ti=None):
    # Permuted view[3,B,Heads,N,D] over contiguous linear output[B,N,3,Heads,D].
    three, b, nh, n, d = qkv.shape
    h, w = module.sin1.shape[:2]
    assert three == 3 and h * w == n
    assert tuple(qkv.stride()) == (nh * d, n * 3 * nh * d, d, 3 * nh * d, 1)
    if bn is None:
        bn = 4 if d <= 64 else 1
    if ti is None:
        ti = 3 if d <= 64 else 1
    if (b, nh, n, d) in POLICY:
        bn, ti = POLICY[(b, nh, n, d)]
    q = torch.empty((b, nh, n, d), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty_like(q)
    qk_kernel[(triton.cdiv(b * nh, bn), triton.cdiv(h, ti), triton.cdiv(w, 12))](
        qkv,
        q,
        k,
        module.sin1,
        module.cos1,
        module.sin2,
        module.cos2,
        b,
        nh,
        h,
        w,
        d,
        BN=bn,
        TI=ti,
        enable_fp_fusion=False,
    )
    HITS[(b, nh, n, d)] += 1
    return q, k


def install():
    import utils.Attention as module

    original = module.SD_attn.forward
    source = textwrap.dedent(inspect.getsource(original))
    lo = source.index("    q = self.position_enc(q.reshape")
    hi = source.index("    q = q * self.scale.to(q)", lo)
    old = source[lo:hi]
    replacement = """    if _qk_module.ACTIVE and (B_, self.num_heads, N, C // self.num_heads) in _qk_module.POLICY:
        q, k = _qk_module.run(self.position_enc, qkv)
    else:
""" + textwrap.indent(old, "    ")
    source = source[:lo] + replacement + source[hi:]
    source = source.replace("def shape_selected_forward(", "def qk_selected_forward(", 1).replace(
        "def forward(", "def qk_selected_forward(", 1
    )
    module.__dict__["_qk_module"] = sys.modules[__name__]
    path = pathlib.Path(GENERATED_DIR) / "executed_qk_attention.py"
    path.write_text(source)
    exec(compile(source, str(path), "exec"), module.__dict__)
    module.SD_attn.forward = module.qk_selected_forward
    return original
