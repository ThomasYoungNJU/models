"""UNVALIDATED MUSA training candidate: paired RoPE, Q scale, and V layout.

This is an isolated research tool, not a deployed optimization.  It implements
the first-order VJP; it must pass component_test, checkpoint/recompute, complete
parameter-gradient/update, loss, coverage, and timing checks on the target before
use.  No inference-only empty+Triton output is presented as differentiable.

The original Q/K split formulas are evaluated as separate FP32 multiplies and
adds/subtracts, followed by Q's scalar multiply; fp fusion is disabled.  The VJP
first multiplies dQ by scale, then evaluates the transposed two-dimensional
rotations.  Each source receives exactly two FP32 products and one sum, including
the original subtraction's negation before multiplication.  No coefficient or
scale requires gradients.  This is a VJP arithmetic-order *candidate*, not a
claim of bitwise equality with a vendor's autograd implementation: the supplied
component test requires exact values/gradients by default before acceptance.

Every output and input-gradient destination is written once.  There are no
reductions, atomics, RNG calls, extra parameters, optimizer changes, or changes to
the surrounding activation-checkpoint wrappers.  All Q/K/V gradients are returned.
Only first-order autograd is supported; double backward deliberately raises.
"""

import hashlib
import inspect
import pathlib
import textwrap
import types

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

STATUS = "offline prototype; NOT device-validated or deployment-qualified"
ATTENTION_SHA256 = "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b"
POSITION_SHA256 = "6f202d59d9cfc4690b2e4f77ba890ad2aa381cb72ee4e746e2743fc19852b6db"


@triton.jit
def _forward(
    QKV,
    Q,
    K,
    V,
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
    batch = bh // NH
    head = bh % NH
    src = batch * N * 3 * NH * D + t * 3 * NH * D + head * D + c
    dst = bh * N * D + t * D + c
    coeff = t * quarter + c
    sin1 = tl.load(S1 + coeff, valid, other=0)
    cos1 = tl.load(C1 + coeff, valid, other=0)
    sin2 = tl.load(S2 + coeff, valid, other=0)
    cos2 = tl.load(C2 + coeff, valid, other=0)
    scale = tl.load(SCALE)

    qa = tl.load(QKV + src, valid, other=0)
    qb = tl.load(QKV + src + quarter, valid, other=0)
    qc = tl.load(QKV + src + 2 * quarter, valid, other=0)
    qd = tl.load(QKV + src + 3 * quarter, valid, other=0)
    ka = tl.load(QKV + src + NH * D, valid, other=0)
    kb = tl.load(QKV + src + NH * D + quarter, valid, other=0)
    kc = tl.load(QKV + src + NH * D + 2 * quarter, valid, other=0)
    kd = tl.load(QKV + src + NH * D + 3 * quarter, valid, other=0)

    # Separate multiply/add rounds, then exactly the original Q multiply.
    tl.store(Q + dst, (qa * cos1 - qc * sin1) * scale, valid)
    tl.store(Q + dst + quarter, (qb * cos2 - qd * sin2) * scale, valid)
    tl.store(Q + dst + 2 * quarter, (qc * cos1 + qa * sin1) * scale, valid)
    tl.store(Q + dst + 3 * quarter, (qd * cos2 + qb * sin2) * scale, valid)
    tl.store(K + dst, ka * cos1 - kc * sin1, valid)
    tl.store(K + dst + quarter, kb * cos2 - kd * sin2, valid)
    tl.store(K + dst + 2 * quarter, kc * cos1 + ka * sin1, valid)
    tl.store(K + dst + 3 * quarter, kd * cos2 + kb * sin2, valid)

    # Same V values, packed contiguously; full-model GEMM numerics still need AB.
    vsrc = src + 2 * NH * D
    tl.store(V + dst, tl.load(QKV + vsrc, valid, other=0), valid)
    tl.store(V + dst + quarter, tl.load(QKV + vsrc + quarter, valid, other=0), valid)
    tl.store(V + dst + 2 * quarter, tl.load(QKV + vsrc + 2 * quarter, valid, other=0), valid)
    tl.store(V + dst + 3 * quarter, tl.load(QKV + vsrc + 3 * quarter, valid, other=0), valid)


@triton.jit
def _backward(
    GQ,
    GK,
    GV,
    DX,
    S1,
    C1,
    S2,
    C2,
    SCALE,
    B: tl.constexpr,
    NH: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    HAS_Q: tl.constexpr,
    HAS_K: tl.constexpr,
    HAS_V: tl.constexpr,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    Q2: tl.constexpr,
    Q3: tl.constexpr,
    K0: tl.constexpr,
    K1: tl.constexpr,
    K2: tl.constexpr,
    K3: tl.constexpr,
    V0: tl.constexpr,
    V1: tl.constexpr,
    V2: tl.constexpr,
    V3: tl.constexpr,
    TILE: tl.constexpr,
):
    z = tl.program_id(0) * TILE + tl.arange(0, TILE)
    quarter: tl.constexpr = D // 4
    valid = z < B * NH * N * quarter
    c = z % quarter
    t = (z // quarter) % N
    bh = z // (quarter * N)
    batch = bh // NH
    head = bh % NH
    dst = batch * N * 3 * NH * D + t * 3 * NH * D + head * D + c
    coeff = t * quarter + c
    sin1 = tl.load(S1 + coeff, valid, other=0)
    cos1 = tl.load(C1 + coeff, valid, other=0)
    sin2 = tl.load(S2 + coeff, valid, other=0)
    cos2 = tl.load(C2 + coeff, valid, other=0)

    if HAS_Q:
        qoff = batch * Q0 + head * Q1 + t * Q2 + c * Q3
        scale = tl.load(SCALE)
        ga = (tl.load(GQ + qoff, valid, other=0) * scale).to(tl.float32)
        gb = (tl.load(GQ + qoff + quarter * Q3, valid, other=0) * scale).to(tl.float32)
        gc = (tl.load(GQ + qoff + 2 * quarter * Q3, valid, other=0) * scale).to(tl.float32)
        gd = (tl.load(GQ + qoff + 3 * quarter * Q3, valid, other=0) * scale).to(tl.float32)
        dqa = ga * cos1 + gc * sin1
        dqb = gb * cos2 + gd * sin2
        dqc = gc * cos1 + (-ga) * sin1
        dqd = gd * cos2 + (-gb) * sin2
    else:
        dqa = tl.full((TILE,), 0, tl.float32)
        dqb = tl.full((TILE,), 0, tl.float32)
        dqc = tl.full((TILE,), 0, tl.float32)
        dqd = tl.full((TILE,), 0, tl.float32)
    tl.store(DX + dst, dqa, valid)
    tl.store(DX + dst + quarter, dqb, valid)
    tl.store(DX + dst + 2 * quarter, dqc, valid)
    tl.store(DX + dst + 3 * quarter, dqd, valid)

    if HAS_K:
        koff = batch * K0 + head * K1 + t * K2 + c * K3
        ga = tl.load(GK + koff, valid, other=0)
        gb = tl.load(GK + koff + quarter * K3, valid, other=0)
        gc = tl.load(GK + koff + 2 * quarter * K3, valid, other=0)
        gd = tl.load(GK + koff + 3 * quarter * K3, valid, other=0)
        dka = ga * cos1 + gc * sin1
        dkb = gb * cos2 + gd * sin2
        dkc = gc * cos1 + (-ga) * sin1
        dkd = gd * cos2 + (-gb) * sin2
    else:
        dka = tl.full((TILE,), 0, tl.float32)
        dkb = tl.full((TILE,), 0, tl.float32)
        dkc = tl.full((TILE,), 0, tl.float32)
        dkd = tl.full((TILE,), 0, tl.float32)
    kdst = dst + NH * D
    tl.store(DX + kdst, dka, valid)
    tl.store(DX + kdst + quarter, dkb, valid)
    tl.store(DX + kdst + 2 * quarter, dkc, valid)
    tl.store(DX + kdst + 3 * quarter, dkd, valid)

    vdst = dst + 2 * NH * D
    if HAS_V:
        voff = batch * V0 + head * V1 + t * V2 + c * V3
        va = tl.load(GV + voff, valid, other=0)
        vb = tl.load(GV + voff + quarter * V3, valid, other=0)
        vc = tl.load(GV + voff + 2 * quarter * V3, valid, other=0)
        vd = tl.load(GV + voff + 3 * quarter * V3, valid, other=0)
    else:
        va = tl.full((TILE,), 0, tl.float32)
        vb = tl.full((TILE,), 0, tl.float32)
        vc = tl.full((TILE,), 0, tl.float32)
        vd = tl.full((TILE,), 0, tl.float32)
    tl.store(DX + vdst, va, valid)
    tl.store(DX + vdst + quarter, vb, valid)
    tl.store(DX + vdst + 2 * quarter, vc, valid)
    tl.store(DX + vdst + 3 * quarter, vd, valid)


def _validate(qkv, coefficients, scale):
    assert qkv.ndim == 5 and qkv.shape[0] == 3
    _, batch, heads, tokens, width = qkv.shape
    assert batch > 0 and heads > 0 and tokens > 0 and width % 4 == 0
    assert qkv.dtype == torch.float32 and qkv.device.type == "musa"
    assert tuple(qkv.stride()) == (
        heads * width,
        tokens * 3 * heads * width,
        width,
        3 * heads * width,
        1,
    )
    for tensor in coefficients:
        assert tensor.dtype == torch.float32 and tensor.device == qkv.device
        assert tensor.is_contiguous() and tensor.numel() == tokens * (width // 4)
        assert not tensor.requires_grad
    assert scale.device == qkv.device and scale.dtype == torch.float32
    assert scale.numel() == 1 and scale.is_contiguous() and not scale.requires_grad


class PairedRoPE(torch.autograd.Function):
    """First-order autograd for all Q/K/V, with a single-writer inverse VJP."""

    @staticmethod
    def forward(ctx, qkv, sin1, cos1, sin2, cos2, scale):
        coefficients = (sin1, cos1, sin2, cos2)
        _validate(qkv, coefficients, scale)
        _, batch, heads, tokens, width = qkv.shape
        shape = (batch, heads, tokens, width)
        q = torch.empty(shape, dtype=qkv.dtype, device=qkv.device)
        k = torch.empty_like(q)
        v = torch.empty_like(q)
        _forward[(triton.cdiv(batch * heads * tokens * (width // 4), 512),)](
            qkv,
            q,
            k,
            v,
            sin1,
            cos1,
            sin2,
            cos2,
            scale,
            batch,
            heads,
            tokens,
            width,
            512,
            num_warps=4,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(sin1, cos1, sin2, cos2, scale)
        ctx.dimensions = (batch, heads, tokens, width)
        ctx.set_materialize_grads(False)
        return q, k, v

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_q, grad_k, grad_v):
        sin1, cos1, sin2, cos2, scale = ctx.saved_tensors
        batch, heads, tokens, width = ctx.dimensions
        # Physical [B,N,3,H,D] allocation: the logical returned view has the
        # input strides, avoiding a transpose-then-clone before qkv Linear VJP.
        storage = torch.empty(
            (batch, tokens, 3, heads, width), dtype=sin1.dtype, device=sin1.device
        )
        grad_input = storage.permute(2, 0, 3, 1, 4)
        incoming = (grad_q, grad_k, grad_v)
        for grad in incoming:
            if grad is not None:
                assert grad.shape == (batch, heads, tokens, width)
                assert grad.dtype == torch.float32 and grad.device == sin1.device
                assert all(stride >= 0 for stride in grad.stride())
        pointers = tuple(grad if grad is not None else sin1 for grad in incoming)
        strides = tuple(
            value
            for grad in incoming
            for value in (grad.stride() if grad is not None else (0, 0, 0, 0))
        )
        _backward[(triton.cdiv(batch * heads * tokens * (width // 4), 512),)](
            *pointers,
            storage,
            sin1,
            cos1,
            sin2,
            cos2,
            scale,
            batch,
            heads,
            tokens,
            width,
            *(grad is not None for grad in incoming),
            *strides,
            512,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return grad_input, None, None, None, None, None


def _tensors(attention, qkv):
    position = attention.position_enc
    for name in ("sin1", "cos1", "sin2", "cos2"):
        tensor = getattr(position, name)
        # This is the original rope2.forward's .to(x), not trainable caching.
        setattr(position, name, tensor.to(qkv))
    assert position.dim1_size == position.dim2_size == qkv.shape[-1] // 4
    assert tuple(position.sin1.shape[:2]) == tuple(attention.window_size)
    coefficients = tuple(getattr(position, name) for name in ("sin1", "cos1", "sin2", "cos2"))
    return coefficients, attention.scale.to(qkv)


def run(attention, qkv):
    """Component entry; performs no numerical checks or sync in the fast path."""
    coefficients, scale = _tensors(attention, qkv)
    return PairedRoPE.apply(qkv, *coefficients, scale)


def reference(attention, qkv):
    """Exact source-level Torch expression, retaining its strided V view."""
    _, batch, heads, _, width = qkv.shape
    q, k, v = qkv.unbind(0)
    q = attention.position_enc(q.reshape(-1, *attention.window_size, width)).reshape(
        batch, heads, -1, width
    )
    k = attention.position_enc(k.reshape(-1, *attention.window_size, width)).reshape(
        batch, heads, -1, width
    )
    return q * attention.scale.to(q), k, v


def _identity(model):
    return {
        "parameters": tuple((name, id(param)) for name, param in model.named_parameters()),
        "state_dict_keys": tuple(model.state_dict()),
        "checkpoint_wrappers": tuple(
            (name, id(module), id(module.module))
            for name, module in model.named_modules()
            if type(module).__name__ == "checkpoint_wrapper"
        ),
    }


def install(model):
    """Patch only each fingerprint-qualified attention's RoPE expression.

    Existing block and parent module calls/checkpoint wrappers are untouched.
    The caller must verify optimizer parameter identities against the same model
    after installation and perform an independent actual FG coverage audit.
    """
    modules = [
        (name, module)
        for name, module in model.named_modules()
        if type(module).__name__ == "SD_attn"
    ]
    assert modules, "No FengWu SD_attn modules found"
    before = _identity(model)
    forwards = []
    for name, attention in modules:
        assert not hasattr(attention, "_train_rope_original_forward"), "Already installed"
        assert len(attention.window_size) == 2
        original = attention.forward
        function = original.__func__
        source_path = pathlib.Path(inspect.getsourcefile(function))
        assert hashlib.sha256(source_path.read_bytes()).hexdigest() == ATTENTION_SHA256
        position_path = pathlib.Path(inspect.getsourcefile(type(attention.position_enc)))
        assert hashlib.sha256(position_path.read_bytes()).hexdigest() == POSITION_SHA256
        source = textwrap.dedent(inspect.getsource(function))
        expressions = (
            "q, k, v = qkv.unbind(0)",
            "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "q = q * self.scale.to(q)",
        )
        assert all(source.count(expression) == 1 for expression in expressions)
        source = source.replace(expressions[0], "q, k, v = _train_rope_run(self, qkv)")
        for expression in expressions[1:]:
            source = source.replace(expression, "")
        namespace = dict(function.__globals__, _train_rope_run=run)
        assert not inspect.getclosurevars(function).nonlocals
        exec(compile(source, __file__ + "::<training_attention>", "exec"), namespace)
        forwards.append((name, attention, original, namespace[function.__name__]))
    # Validate every source first, then install as one reversible operation.
    for _, attention, original, candidate in forwards:
        attention._train_rope_original_forward = original
        attention.forward = types.MethodType(candidate, attention)
    assert _identity(model) == before, "Parameters/state_dict/checkpoint identity changed"
    return {
        "status": STATUS,
        "strategy": "first-order paired RoPE/Q-scale/V-layout VJP",
        "modules": [name for name, _, _, _ in forwards],
        "parameter_identity_preserved": True,
        "checkpoint_boundaries_preserved": True,
        "rng_calls_added": 0,
        "FlagGems_credit": False,
        "note": "V packing may alter native GEMM layout selection; full-model AB required",
    }


def uninstall(model):
    changed = []
    for name, attention in model.named_modules():
        if hasattr(attention, "_train_rope_original_forward"):
            attention.forward = attention._train_rope_original_forward
            del attention._train_rope_original_forward
            changed.append(name)
    return changed


def _compare(actual, expected):
    delta = (actual - expected).double()
    reference64 = expected.double()
    denominator = torch.sum(reference64 * reference64).clamp_min(1e-300)
    return {
        "exact": bool(torch.equal(actual, expected)),
        "finite": bool(torch.isfinite(actual).all().item()),
        "max_abs": float(delta.abs().max().item()),
        "rrmse": float(torch.sqrt(torch.sum(delta * delta) / denominator).item()),
    }


def component_test(attention, qkv, grad_outputs=None, require_exact=True, check_partial=True):
    """Test real qkv shape/stride with no RNG; separate from performance runs.

    The default deterministic upstream gradients vary over token/channel and
    branch.  Passing real independent upstreams is encouraged.  Q-only, K-only,
    V-only, and all-output VJPs test None-materialization handling.  This does not
    replace parameter-gradient/update/checkpoint/full-short-training checks.
    """
    coefficients, scale = _tensors(attention, qkv)
    _validate(qkv, coefficients, scale)
    _, batch, heads, tokens, width = qkv.shape
    shape = (batch, heads, tokens, width)
    if grad_outputs is None:
        pattern = (
            torch.arange(tokens * width, device=qkv.device, dtype=torch.int64)
            .remainder(17)
            .to(torch.float32)
            - 8.0
        ) / 16.0
        grad_outputs = tuple(
            (pattern + branch / 32.0).view(1, 1, tokens, width).expand(shape)
            for branch in (1, 2, 3)
        )
    assert len(grad_outputs) == 3
    assert all(
        tuple(grad.shape) == shape and grad.dtype == torch.float32 and grad.device == qkv.device
        for grad in grad_outputs
    )
    selections = ((0, 1, 2), (0,), (1,), (2,)) if check_partial else ((0, 1, 2),)
    reports = []
    physical = qkv.detach().permute(1, 3, 0, 2, 4).contiguous()
    for selection in selections:
        reference_input = physical.detach().clone().requires_grad_(True)
        candidate_input = physical.detach().clone().requires_grad_(True)
        ref = reference(attention, reference_input.permute(2, 0, 3, 1, 4))
        out = run(attention, candidate_input.permute(2, 0, 3, 1, 4))
        upstream = tuple(grad_outputs[index] for index in selection)
        (grad_ref,) = torch.autograd.grad(
            tuple(ref[index] for index in selection), reference_input, upstream
        )
        (grad_out,) = torch.autograd.grad(
            tuple(out[index] for index in selection), candidate_input, upstream
        )
        values = [_compare(actual, expected) for actual, expected in zip(out, ref, strict=False)]
        gradient = _compare(grad_out, grad_ref)
        report = {"selection": list(selection), "outputs": values, "gradient": gradient}
        reports.append(report)
        assert all(item["finite"] for item in values) and gradient["finite"], report
        if require_exact:
            assert all(item["exact"] for item in values) and gradient["exact"], report
    return {
        "status": "component only; full training/device acceptance still pending",
        "qkv_shape": list(qkv.shape),
        "qkv_stride": list(qkv.stride()),
        "reports": reports,
        "rng_calls": 0,
        "require_exact": require_exact,
    }
