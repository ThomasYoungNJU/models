"""Independent, UNVALIDATED MetaX C550 exact-rounding RoPE RN candidate.

Ported by source audit from train_rope.py; no MUSA result qualifies this file.
All MetaX FP32 forward/VJP components, first-vs-recompute checkpoint behavior,
138-channel output/loss, every actual parameter gradient, complete AdamW update,
actual FG execution coverage, and independent stable timing must pass anew.

The arithmetic kernels use supported vendor RN intrinsics for each original
FP32 boundary. V is packed contiguously, which can change a downstream BMM's
algorithm/numerics even when these components are bitwise exact. This is not a
kernel-performance or full-training correctness claim.

Installation leaves enc.enc_list.0. wholly original real model work, preserving
the real surface FG path. Private kernels are not native FG; any supplementary
coverage credit needs independent semantic/actual-launch auditing. No Parameter,
optimizer, scheduler, checkpoint boundary, dropout, RNG, precision switch, formal
file, or installed package is modified. Only first-order VJP is supported.
"""

import hashlib
import inspect
import pathlib
import sys
import textwrap
import types
import weakref

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

STATUS = "NEW RN Q/K with original strided V view; no inherited numerical qualification"
_LANGUAGE_SHA256 = {
    "triton.language.core": "9da90767eae37951c346242da80be1f5453537e644127b6712af162dc9082c12",
    "triton.language.extra.libdevice": "9dd5a3c85353b7edbbc93a825f5be3cf6a9d431496e0d9b461203e8967121ef4",
    "triton.language.extra.cuda.libdevice": "5a262e5667ad513f05ef843c6ae42d0e7912414ffeae4c85d1d3a0ba30e1b890",
}
_LANGUAGE_PROOF = None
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
    tl.store(
        Q + dst,
        libdevice.mul_rn(
            libdevice.sub_rn(libdevice.mul_rn(qa, cos1), libdevice.mul_rn(qc, sin1)), scale
        ),
        valid,
    )
    tl.store(
        Q + dst + quarter,
        libdevice.mul_rn(
            libdevice.sub_rn(libdevice.mul_rn(qb, cos2), libdevice.mul_rn(qd, sin2)), scale
        ),
        valid,
    )
    tl.store(
        Q + dst + 2 * quarter,
        libdevice.mul_rn(
            libdevice.add_rn(libdevice.mul_rn(qc, cos1), libdevice.mul_rn(qa, sin1)), scale
        ),
        valid,
    )
    tl.store(
        Q + dst + 3 * quarter,
        libdevice.mul_rn(
            libdevice.add_rn(libdevice.mul_rn(qd, cos2), libdevice.mul_rn(qb, sin2)), scale
        ),
        valid,
    )
    tl.store(
        K + dst, libdevice.sub_rn(libdevice.mul_rn(ka, cos1), libdevice.mul_rn(kc, sin1)), valid
    )
    tl.store(
        K + dst + quarter,
        libdevice.sub_rn(libdevice.mul_rn(kb, cos2), libdevice.mul_rn(kd, sin2)),
        valid,
    )
    tl.store(
        K + dst + 2 * quarter,
        libdevice.add_rn(libdevice.mul_rn(kc, cos1), libdevice.mul_rn(ka, sin1)),
        valid,
    )
    tl.store(
        K + dst + 3 * quarter,
        libdevice.add_rn(libdevice.mul_rn(kd, cos2), libdevice.mul_rn(kb, sin2)),
        valid,
    )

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
        ga = libdevice.mul_rn(tl.load(GQ + qoff, valid, other=0), scale).to(tl.float32)
        gb = libdevice.mul_rn(tl.load(GQ + qoff + quarter * Q3, valid, other=0), scale).to(
            tl.float32
        )
        gc = libdevice.mul_rn(tl.load(GQ + qoff + 2 * quarter * Q3, valid, other=0), scale).to(
            tl.float32
        )
        gd = libdevice.mul_rn(tl.load(GQ + qoff + 3 * quarter * Q3, valid, other=0), scale).to(
            tl.float32
        )
        dqa = libdevice.add_rn(libdevice.mul_rn(ga, cos1), libdevice.mul_rn(gc, sin1))
        dqb = libdevice.add_rn(libdevice.mul_rn(gb, cos2), libdevice.mul_rn(gd, sin2))
        dqc = libdevice.add_rn(libdevice.mul_rn(gc, cos1), libdevice.mul_rn(-ga, sin1))
        dqd = libdevice.add_rn(libdevice.mul_rn(gd, cos2), libdevice.mul_rn(-gb, sin2))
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
        dka = libdevice.add_rn(libdevice.mul_rn(ga, cos1), libdevice.mul_rn(gc, sin1))
        dkb = libdevice.add_rn(libdevice.mul_rn(gb, cos2), libdevice.mul_rn(gd, sin2))
        dkc = libdevice.add_rn(libdevice.mul_rn(gc, cos1), libdevice.mul_rn(-ga, sin1))
        dkd = libdevice.add_rn(libdevice.mul_rn(gd, cos2), libdevice.mul_rn(-gb, sin2))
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
        "bmm",
    )
)
_RUNTIME_CACHE = {}
_ATTENTION_CACHE = weakref.WeakKeyDictionary()
_ORIGINAL = "_metax_train_rope_rn_original_forward"
_INSTALLED = "_metax_train_rope_rn_installation"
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
    """Actual installed vendor API identity; placeholders/names alone never pass."""
    global _LANGUAGE_PROOF
    proof = {}
    for name, expected in _LANGUAGE_SHA256.items():
        module = sys.modules.get(name)
        _require(
            module is not None and getattr(module, "__file__", None),
            "Actual vendor language module absent: " + name,
        )
        path = pathlib.Path(module.__file__).resolve()
        _require(
            path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            "Actual vendor RN language source changed: " + name,
        )
        proof[name] = {"path": str(path), "sha256": expected}
    _require(
        all(callable(getattr(libdevice, name, None)) for name in ("mul_rn", "add_rn", "sub_rn")),
        "Actual vendor RN intrinsic missing",
    )
    _LANGUAGE_PROOF = proof
    return dict(proof)


def _runtime_contract(device):
    """Verify actual MACA/FG training, without setting precision or a device."""
    from utils import flaggems_runtime
    from utils.accelerator import get_accelerator

    _require(device.type == "cuda", "MetaX CUDA-compatible Tensor required")
    _require(
        torch.__version__ == "2.8.0+metax3.3.0.2",
        "Unqualified MetaX Torch version: independent gates required",
    )
    _require(
        torch.version.cuda == "11.6" and torch.version.hip is None,
        "Expected the audited MACA CUDA-compatible Torch build, not HIP",
    )
    _require(triton.__version__ == "3.1.0", "Unqualified MACA Triton version")
    _require(
        _precision() == (True, True, "high"),
        "Formal existing TF32 True/True/high must remain unchanged",
    )
    _require(_amp_disabled(), "FP32 training requires CUDA and CPU AMP off")
    runtime = get_accelerator()
    _require(
        runtime.platform == "metax" and runtime.device_type == "cuda",
        "Actual accelerator must be MetaX, not a generic CUDA runtime",
    )
    status = dict(flaggems_runtime._STATUS)
    _require(
        status.get("state") == "enabled"
        and status.get("platform") == "metax"
        and status.get("vendor") == "metax"
        and set(status.get("unused", ())) == _TRAIN_UNUSED,
        "Actual FG-on training seven-exclusion policy must remain unchanged",
    )
    fg = sys.modules.get("flag_gems")
    _require(
        fg is not None and getattr(fg, "__version__", None) == "5.0.2",
        "Requires actual imported MetaX FlagGems 5.0.2",
    )
    key = str(device)
    if key not in _RUNTIME_CACHE:
        language_source_proof()
        runtime_path = pathlib.Path(flaggems_runtime.__file__).resolve()
        _require(
            hashlib.sha256(runtime_path.read_bytes()).hexdigest() == _RUNTIME_SHA256,
            "Formal training FG-runtime source changed",
        )
        _require("C550" in torch.cuda.get_device_name(device), "Only actual MetaX C550 is admitted")
        _require(
            torch.cuda.current_device() == device.index,
            "Input device must be the current admitted device",
        )
        driver = triton.runtime.driver.active
        # Triton may expose active through LazyProxy. The resolved bound method
        # identifies the real vendor driver rather than the proxy's own class.
        target_method = driver.get_current_target
        driver_module = type(getattr(target_method, "__self__", driver)).__module__
        target = target_method()
        backend = str(getattr(target, "backend", ""))
        owner = getattr(target_method, "__self__", None)
        actual_driver_path = pathlib.Path(inspect.getsourcefile(target_method)).resolve()
        _require(
            str(actual_driver_path).endswith("/triton/backends/metax/driver.py")
            and hashlib.sha256(actual_driver_path.read_bytes()).hexdigest()
            == "6396ca5adf359a2be776e732be82d12678f426c8e8c3f55333a60d2156308789",
            "Actual pinned MACA driver method/file fingerprint changed",
        )
        from triton.backends import backends

        entry = backends["metax"]
        compiler_path = pathlib.Path(
            inspect.getsourcefile(entry.compiler.supports_target)
        ).resolve()
        _require(
            isinstance(owner, entry.driver)
            and type(owner).__qualname__ == "MacaDriver"
            and str(compiler_path).endswith("/triton/backends/metax/compiler.py")
            and hashlib.sha256(compiler_path.read_bytes()).hexdigest()
            == "13f0cc46314dcc2c3ceffcfbd5e0cb7c531ed41ddec2b234a38ba63a055cbe43"
            and bool(entry.compiler.supports_target(target)),
            "Actual MACA registry driver/compiler binding is not the independently observed vendor source",
        )
        _require(
            backend == "maca"
            and str(getattr(target, "arch", "")) == "80"
            and int(getattr(target, "warp_size", 0)) == 64,
            "Unqualified actual MACA C550 target; generic CUDA is not admitted",
        )
        _RUNTIME_CACHE[key] = {
            "device": key,
            "device_name": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "torch_hip": torch.version.hip,
            "triton": triton.__version__,
            "driver_module": driver_module,
            "target": str(target),
            "driver_source_sha256": hashlib.sha256(actual_driver_path.read_bytes()).hexdigest(),
            "compiler_source_sha256": hashlib.sha256(compiler_path.read_bytes()).hexdigest(),
            "dynamic_vendor_loader_class_module": driver_module,
            "target_backend": backend,
            "flag_gems": fg.__version__,
            "training_unused": sorted(_TRAIN_UNUSED),
            "precision": list(_precision()),
            "AMP": False,
            "runtime_source_sha256": _RUNTIME_SHA256,
            "source_port_only_not_cross_platform_qualification": True,
        }
    _require(
        torch.cuda.current_device() == device.index,
        "Current device changed after candidate admission",
    )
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


def reference(attention, qkv):
    """Original actual FP32 expression, including its original strided V view."""
    _attention_source(attention)
    _runtime_contract(qkv.device)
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


def _compare(actual, expected):
    delta = (actual - expected).double()
    reference64 = expected.double()
    denominator = torch.sum(reference64 * reference64).clamp_min(1e-300)
    return {
        "exact": bool(torch.equal(actual, expected)),
        "finite": bool(torch.isfinite(actual).all().item()),
        "reference_finite": bool(torch.isfinite(expected).all().item()),
        "max_abs": float(delta.abs().max().item()),
        "rrmse": float(torch.sqrt(torch.sum(delta * delta) / denominator).item()),
    }


def component_test(attention, qkv, grad_outputs=None, require_exact=True, check_partial=True):
    """Real-shape A/A noise vs A/B exact FWD/VJP gate; never a timing process.

    Use each actual captured qkv shape/stride and real VJP upstream if available.
    All/Q-only/K-only/V-only routes test None-gradient behavior. The API rejects
    a request to relax exactness; a vendor A/A mismatch is an independent failure.
    No RNG API is used. The four original plain coefficient attributes are
    restored even on failure. No Parameter, gradient slot or optimizer is changed.
    This does NOT perform the separate complete-model one-update/checkpoint gate.
    """
    _require(require_exact is True, "No tolerance relaxation is allowed by this gate")
    _attention_source(attention)
    position = attention.position_enc
    saved_coefficients = {
        name: getattr(position, name) for name in ("sin1", "cos1", "sin2", "cos2")
    }
    try:
        coefficients, scale = _tensors(attention, qkv)
        admission = _runtime_contract(qkv.device)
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
        _require(
            len(grad_outputs) == 3
            and all(
                tuple(grad.shape) == shape
                and grad.dtype == torch.float32
                and grad.device == qkv.device
                for grad in grad_outputs
            ),
            "Each real upstream must match the FP32 Q/K/V geometry",
        )
        selections = ((0, 1, 2), (0,), (1,), (2,)) if check_partial else ((0, 1, 2),)
        reports = []
        physical = qkv.detach().permute(1, 3, 0, 2, 4).contiguous()
        for selection in selections:
            inputs = [physical.detach().clone().requires_grad_(True) for _ in range(3)]
            outputs = [
                reference(attention, inputs[index].permute(2, 0, 3, 1, 4)) for index in (0, 1)
            ]
            outputs.append(run(attention, inputs[2].permute(2, 0, 3, 1, 4)))
            _require(
                outputs[2][2].stride() == outputs[0][2].stride(),
                "V must keep original downstream BMM strides",
            )
            _require(
                outputs[2][2].data_ptr() == inputs[2].permute(2, 0, 3, 1, 4)[2].data_ptr(),
                "V must alias original QKV view",
            )
            upstream = tuple(grad_outputs[index] for index in selection)
            gradients = [
                torch.autograd.grad(tuple(out[index] for index in selection), inp, upstream)[0]
                for out, inp in zip(outputs, inputs, strict=False)
            ]
            aa = {
                "outputs": [
                    _compare(actual, expected)
                    for actual, expected in zip(outputs[1], outputs[0], strict=False)
                ],
                "gradient": _compare(gradients[1], gradients[0]),
            }
            ab = {
                "outputs": [
                    _compare(actual, expected)
                    for actual, expected in zip(outputs[2], outputs[0], strict=False)
                ],
                "gradient": _compare(gradients[2], gradients[0]),
            }
            report = {"selection": list(selection), "AA_noise": aa, "AB_candidate": ab}
            reports.append(report)
            for label, comparison in (("AA_noise", aa), ("AB_candidate", ab)):
                checks = comparison["outputs"] + [comparison["gradient"]]
                _require(
                    all(
                        item["finite"] and item["reference_finite"] and item["exact"]
                        for item in checks
                    ),
                    f"{label} failed exact FP32 gate: {report}",
                )
        return {
            "status": "MetaX component only; full-model/update/checkpoint acceptance pending",
            "qkv_shape": list(qkv.shape),
            "qkv_stride": list(qkv.stride()),
            "V_original_stride_and_alias_verified": True,
            "reports": reports,
            "rng_calls_added": 0,
            "require_exact": True,
            "independent_MetaX_validation": True,
            "admission": admission,
        }
    finally:
        for name, value in saved_coefficients.items():
            setattr(position, name, value)
