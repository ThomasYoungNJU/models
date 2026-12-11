"""Qualified HCU gfx938 paired RN RoPE and original V first-order training math."""

import hashlib
import inspect
import pathlib
import textwrap
import types
import weakref

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice  # noqa: F401 - required during vendor initialization

STATUS = "NEW RN Q/K with original strided V view; no inherited numerical qualification"
_LANGUAGE_SHA256 = {
    "triton.language.core": "9da90767eae37951c346242da80be1f5453537e644127b6712af162dc9082c12",
    "triton.language.extra.libdevice": "9dd5a3c85353b7edbbc93a825f5be3cf6a9d431496e0d9b461203e8967121ef4",
    "triton.language.extra.cuda.libdevice": "5a262e5667ad513f05ef843c6ae42d0e7912414ffeae4c85d1d3a0ba30e1b890",
}
_LANGUAGE_PROOF = None
ATTENTION_SHA256 = "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b"
POSITION_SHA256 = "6f202d59d9cfc4690b2e4f77ba890ad2aa381cb72ee4e746e2743fc19852b6db"


# HCU has no libdevice.mul_rn. Every result is FP32 and kernel launches
# explicitly disable FP fusion. Actual component/VJP equality and emitted IR
# are independent gates; these source expressions alone prove no qualification.
@triton.jit
def _rn_mul(a, b):
    return (a * b).to(tl.float32)


@triton.jit
def _rn_add(a, b):
    return (a + b).to(tl.float32)


@triton.jit
def _rn_sub(a, b):
    return (a - b).to(tl.float32)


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
    tl.store(Q + dst, _rn_mul(_rn_sub(_rn_mul(qa, cos1), _rn_mul(qc, sin1)), scale), valid)
    tl.store(
        Q + dst + quarter, _rn_mul(_rn_sub(_rn_mul(qb, cos2), _rn_mul(qd, sin2)), scale), valid
    )
    tl.store(
        Q + dst + 2 * quarter, _rn_mul(_rn_add(_rn_mul(qc, cos1), _rn_mul(qa, sin1)), scale), valid
    )
    tl.store(
        Q + dst + 3 * quarter, _rn_mul(_rn_add(_rn_mul(qd, cos2), _rn_mul(qb, sin2)), scale), valid
    )
    tl.store(K + dst, _rn_sub(_rn_mul(ka, cos1), _rn_mul(kc, sin1)), valid)
    tl.store(K + dst + quarter, _rn_sub(_rn_mul(kb, cos2), _rn_mul(kd, sin2)), valid)
    tl.store(K + dst + 2 * quarter, _rn_add(_rn_mul(kc, cos1), _rn_mul(ka, sin1)), valid)
    tl.store(K + dst + 3 * quarter, _rn_add(_rn_mul(kd, cos2), _rn_mul(kb, sin2)), valid)

    # V is the exact original qkv[2] view. Do not load/store or repack it:
    # preserving its strides also preserves the downstream native BMM route.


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
        ga = _rn_mul(tl.load(GQ + qoff, valid, other=0), scale).to(tl.float32)
        gb = _rn_mul(tl.load(GQ + qoff + quarter * Q3, valid, other=0), scale).to(tl.float32)
        gc = _rn_mul(tl.load(GQ + qoff + 2 * quarter * Q3, valid, other=0), scale).to(tl.float32)
        gd = _rn_mul(tl.load(GQ + qoff + 3 * quarter * Q3, valid, other=0), scale).to(tl.float32)
        dqa = _rn_add(_rn_mul(ga, cos1), _rn_mul(gc, sin1))
        dqb = _rn_add(_rn_mul(gb, cos2), _rn_mul(gd, sin2))
        dqc = _rn_add(_rn_mul(gc, cos1), _rn_mul(-ga, sin1))
        dqd = _rn_add(_rn_mul(gd, cos2), _rn_mul(-gb, sin2))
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
        dka = _rn_add(_rn_mul(ga, cos1), _rn_mul(gc, sin1))
        dkb = _rn_add(_rn_mul(gb, cos2), _rn_mul(gd, sin2))
        dkc = _rn_add(_rn_mul(gc, cos1), _rn_mul(-ga, sin1))
        dkd = _rn_add(_rn_mul(gd, cos2), _rn_mul(-gb, sin2))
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


_MODEL_SHA256 = "dfeb9809134f92a3d839c470429adf6aaf84987aede84a9a43085b97ba1af2c9"
_RUNTIME_SHA256 = "55b98f81b112c9c32529ad8bbcd3f65746312bc828b98b6956994026fd89aefc"
_TRAIN_UNUSED = frozenset(
    (
        "conv2d",
        "layer_norm_backward",
        "slice_backward",
        "convolution_backward",
        "cat",
        "copy_",
        "mm",
        "stack",
    )
)
_RUNTIME_CACHE = {}
_ATTENTION_CACHE = weakref.WeakKeyDictionary()
_ORIGINAL = "_hcu_train_rope_rn_original_forward"
_INSTALLED = "_hcu_train_rope_rn_installation"
_HOOK_NAMES = ("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks")
_GLOBAL_HOOK_NAMES = (
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
    "_global_backward_hooks",
    "_global_backward_pre_hooks",
)


def _require(condition, message):
    # These admission checks must remain active under python -O as well.
    if not condition:
        raise RuntimeError(message)


def _precision():
    return (
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        torch.get_float32_matmul_precision(),
    )


def _amp_disabled():
    return not torch.is_autocast_enabled("cuda") and not torch.is_autocast_enabled("cpu")


def language_source_proof():
    path = pathlib.Path(__file__)
    return {
        "HCU_FP32_boundaries": {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "enable_fp_fusion": False,
            "fast_math": False,
            "qualification": "Actual exact components/full update and generated IR required",
        }
    }


def _runtime_contract(device):
    from utils import flaggems_runtime
    from utils.accelerator import get_accelerator

    _require(
        device.type == "cuda"
        and torch.cuda.device_count() == 1
        and torch.cuda.current_device() == 0,
        "Exactly one selected HCU required",
    )
    _require(
        str(torch.__version__).split("+")[0] == "2.10.0"
        and str(torch.version.hip) == "6.3.26093"
        and str(triton.__version__) == "3.5.0",
        "Unqualified HCU software",
    )
    _require(
        torch.cuda.get_device_properties(device).gcnArchName.startswith("gfx938"),
        "Actual HCU gfx938 required",
    )
    _require(
        _precision() == (False, True, "highest") and _amp_disabled(),
        "Keep original native precision/FP32/AMP-off",
    )
    runtime = get_accelerator()
    status = dict(flaggems_runtime._STATUS)
    _require(
        runtime.platform == "hcu"
        and status.get("state") == "enabled"
        and status.get("vendor") == "hygon"
        and set(status.get("unused", ())) == _TRAIN_UNUSED,
        "Keep original HCU FG-on training exclusions",
    )
    key = str(device)
    if key not in _RUNTIME_CACHE:
        _require(
            hashlib.sha256(pathlib.Path(flaggems_runtime.__file__).read_bytes()).hexdigest()
            == _RUNTIME_SHA256,
            "Formal FG runtime changed",
        )
        target = triton.runtime.driver.active.get_current_target()
        _require(str(target.arch).startswith("gfx938"), "Actual compiler target changed")
        _RUNTIME_CACHE[key] = {
            "device": key,
            "target": str(target),
            "precision": list(_precision()),
            "RN_sources": language_source_proof(),
            "independent_HCU_qualification_required": True,
        }
    return dict(_RUNTIME_CACHE[key])


def _has_observers(attention):
    registry = torch.nn.modules.module
    return any(bool(getattr(registry, name, {})) for name in _GLOBAL_HOOK_NAMES) or any(
        bool(getattr(module, name, {})) for module in attention.modules() for name in _HOOK_NAMES
    )


def _attention_source(attention):
    original = getattr(attention, _ORIGINAL, attention.forward)
    _require(
        type(attention).__name__ == "SD_attn"
        and type(attention).__module__ == "networks.utils.Attention",
        "Only exact formal SD_attn instances are admitted",
    )
    _require(hasattr(original, "__func__"), "Instance forward was already replaced")
    function = original.__func__
    cached = _ATTENTION_CACHE.get(attention)
    if cached is not None:
        _require(cached["function"] is function, "Attention forward changed after admission")
        return original, function
    _require(
        function is type(attention).forward,
        "Only an unwrapped original attention forward can be ported",
    )
    path = pathlib.Path(inspect.getsourcefile(function)).resolve()
    position_path = pathlib.Path(inspect.getsourcefile(type(attention.position_enc))).resolve()
    _require(
        hashlib.sha256(path.read_bytes()).hexdigest() == ATTENTION_SHA256,
        "Formal training Attention.py fingerprint changed",
    )
    _require(
        hashlib.sha256(position_path.read_bytes()).hexdigest() == POSITION_SHA256,
        "Formal training RoPE fingerprint changed",
    )
    _require(
        type(attention.position_enc).__name__ == "rope2"
        and type(attention.position_enc).__module__ == "networks.utils.positional_encodings",
        "Only the audited original rope2 is admitted",
    )
    _require(len(attention.window_size) == 2, "Only formal 2D RoPE supported")
    _require(
        not inspect.getclosurevars(function).nonlocals,
        "Original attention unexpectedly closes over state",
    )
    _ATTENTION_CACHE[attention] = {"function": function}
    return original, function


def _validate(qkv, coefficients, scale):
    _runtime_contract(qkv.device)
    _require(qkv.ndim == 5 and qkv.shape[0] == 3, "Expected logical QKV[3,B,H,N,D]")
    _, batch, heads, tokens, width = qkv.shape
    _require(
        batch > 0 and heads > 0 and tokens > 0 and width in (32, 64, 192),
        "Only actual width32/64/192 encoder, decoder and LG training geometries are admitted",
    )
    _require(qkv.dtype == torch.float32, "QKV must remain FP32")
    _require(
        tuple(qkv.stride())
        == (heads * width, tokens * 3 * heads * width, width, 3 * heads * width, 1),
        "QKV must have the original Linear/permute physical layout",
    )
    for tensor in coefficients:
        _require(
            tensor.dtype == torch.float32
            and tensor.device == qkv.device
            and tensor.is_contiguous()
            and tensor.numel() == tokens * (width // 4)
            and not tensor.requires_grad,
            "Original FP32 contiguous nontrainable RoPE coefficients required",
        )
    _require(
        scale.device == qkv.device
        and scale.dtype == torch.float32
        and scale.numel() == 1
        and scale.is_contiguous()
        and not scale.requires_grad,
        "Original scalar FP32 nontrainable scale required",
    )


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
        v = qkv[2]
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
        _runtime_contract(sin1.device)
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
                _require(
                    grad.shape == (batch, heads, tokens, width)
                    and grad.dtype == torch.float32
                    and grad.device == sin1.device
                    and all(stride >= 0 for stride in grad.stride()),
                    "Upstream gradients must match the original FP32 geometry",
                )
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
        # Identical original rope2.forward .to(x); never recompute trig values.
        setattr(position, name, tensor.to(qkv))
    _require(
        position.dim1_size == position.dim2_size == qkv.shape[-1] // 4,
        "Original quarter geometry changed",
    )
    _require(
        tuple(position.sin1.shape[:2]) == tuple(attention.window_size),
        "Original position/window geometry changed",
    )
    return (
        tuple(getattr(position, name) for name in ("sin1", "cos1", "sin2", "cos2")),
        attention.scale.to(qkv),
    )


def run(attention, qkv):
    """Independent component API; no numerical test or synchronize in fast path."""
    _attention_source(attention)
    coefficients, scale = _tensors(attention, qkv)
    return PairedRoPE.apply(qkv, *coefficients, scale)


def _identity(model):
    return {
        "parameters": tuple((name, id(param)) for name, param in model.named_parameters()),
        "buffers": tuple((name, id(value)) for name, value in model.named_buffers()),
        "state_dict_keys": tuple(model.state_dict()),
        "checkpoint_wrappers": tuple(
            (name, id(module), id(module.module))
            for name, module in model.named_modules()
            if type(module).__name__ == "checkpoint_wrapper"
        ),
    }


def install(model, keep_original_prefix="enc.enc_list.0."):
    """Reversible per-instance patch; retains the entire real surface branch.

    Original non-reentrant checkpoint owners/calls and dropout calls are retained.
    First FWD and recompute must follow the same route, and the upstream gate must
    verify all saved-tensor checks, gradients, loss and AdamW state. No such result
    is implied by installation. This standalone candidate rejects other wrappers.
    """
    _require(not hasattr(model, _INSTALLED), "Already installed")
    _require(
        keep_original_prefix == "enc.enc_list.0.",
        "The original surface branch must not be reduced for coverage",
    )
    _require(
        type(model).__name__ == "LGUnet_all" and type(model).__module__ == "networks.LGUnet_all",
        "Expected the original formal training LGUnet_all",
    )
    model_path = pathlib.Path(inspect.getfile(type(model))).resolve()
    _require(
        hashlib.sha256(model_path.read_bytes()).hexdigest() == _MODEL_SHA256,
        "Formal LGUnet/checkpoint organization source changed",
    )
    params = list(model.parameters())
    _require(
        bool(params)
        and all(p.dtype == torch.float32 and p.device == params[0].device for p in params),
        "Single-device original FP32 model required",
    )
    _require(model.training, "Install only in original training mode")
    admission = _runtime_contract(params[0].device)
    before = _identity(model)
    _require(bool(before["checkpoint_wrappers"]), "Original activation checkpointing required")
    for name in ("max_logvar", "min_logvar"):
        param = getattr(model, name, None)
        _require(
            isinstance(param, torch.nn.Parameter) and tuple(param.shape) == (1, 69 * 721 * 1440),
            "Original full-size trainable uncertainty Parameters required",
        )
    prepared, retained = [], []
    for name, attention in model.named_modules():
        if type(attention).__name__ != "SD_attn":
            continue
        _require(not hasattr(attention, _ORIGINAL), "Attention already installed")
        original, function = _attention_source(attention)
        if name.startswith(keep_original_prefix):
            retained.append(name)
            continue
        source = textwrap.dedent(inspect.getsource(function))
        expressions = (
            "q, k, v = qkv.unbind(0)",
            "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "q = q * self.scale.to(q)",
        )
        _require(
            all(source.count(expression) == 1 for expression in expressions),
            "Audited source RoPE expressions no longer unique",
        )
        source = source.replace(expressions[0], "q, k, v = _metax_train_rope_run(self, qkv)", 1)
        for expression in expressions[1:]:
            source = source.replace(expression, "", 1)
        namespace = dict(function.__globals__, _metax_train_rope_run=run)
        exec(compile(source, __file__ + "::<training_attention>", "exec"), namespace)
        prepared.append(
            (
                name,
                attention,
                original,
                namespace[function.__name__],
                hashlib.sha256(source.encode()).hexdigest(),
            )
        )
    _require(bool(prepared) and bool(retained), "Real original surface branch must remain")
    changed = []
    try:
        for _name, attention, original, candidate, _ in prepared:

            def forward(self, x, prior=original, specialized=candidate):
                # Hooks observing replaced position_enc must see the full original
                # computation. No hooks are added by this candidate.
                if not self.training or not torch.is_grad_enabled() or _has_observers(self):
                    return prior(x)
                _require(
                    x.dtype == torch.float32 and x.device == params[0].device,
                    "Training attention must remain single-device FP32",
                )
                _runtime_contract(x.device)
                return specialized(self, x)

            setattr(attention, _ORIGINAL, original)
            attention.forward = types.MethodType(forward, attention)
            changed.append(attention)
        _require(_identity(model) == before, "Parameter/buffer/checkpoint identity changed")
    except BaseException:
        for attention in reversed(changed):
            attention.forward = getattr(attention, _ORIGINAL)
            delattr(attention, _ORIGINAL)
        raise
    metadata = {
        "status": STATUS,
        "strategy": "vendor RN paired RoPE/Q-scale with original strided V and original-layout VJP",
        "RN_language_sources": dict(_LANGUAGE_PROOF or {}),
        "not_deployment_qualified": True,
        "changed": [{"name": name, "source_sha256": sha} for name, _, _, _, sha in prepared],
        "retained_original": retained,
        "keep_original_prefix": keep_original_prefix,
        "parameter_buffer_state_checkpoint_identity_preserved": True,
        "checkpoint_recompute_gate": "required; not yet qualified by this tool",
        "rng_calls_added": 0,
        "FlagGems_credit": False,
        "independent_MetaX_component_update_coverage_timing_gates_required": True,
        "admission": admission,
        "note": "Original V strides and alias preserved; full update and short trajectory still require new independent gates",
    }
    setattr(
        model,
        _INSTALLED,
        {
            "identity": before,
            "metadata": metadata,
            "forwards": [(attention, attention.forward) for _, attention, _, _, _ in prepared],
        },
    )
    return metadata


def uninstall(model):
    """Only call once all FWD/BWD have finished; never remove another wrapper."""
    record = getattr(model, _INSTALLED, None)
    if record is None:
        return []
    for attention, installed in record["forwards"]:
        _require(
            attention.forward == installed,
            "Forward changed concurrently; refusing to overwrite another candidate",
        )
    changed = []
    for name, attention in model.named_modules():
        if hasattr(attention, _ORIGINAL):
            attention.forward = getattr(attention, _ORIGINAL)
            delattr(attention, _ORIGINAL)
            changed.append(name)
    delattr(model, _INSTALLED)
    _require(
        _identity(model) == record["identity"], "Model identity changed while candidate installed"
    )
    return changed
