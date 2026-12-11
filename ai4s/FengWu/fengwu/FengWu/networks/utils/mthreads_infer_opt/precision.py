"""MTT inference-only precision selection at native multiply boundaries.

Only TF32 multiplication operands are rounded. Residual tensors, model input,
FP32 arithmetic between multiplication boundaries, and FP64 denormalization are
not quantized. Tensor views inherit operand provenance through their base.
"""

import hashlib
import pathlib
import types
import weakref

import torch
import triton
from flag_gems import fengwu_inference_precision as operators

SOURCE_SHA256 = hashlib.sha256(pathlib.Path(operators.__file__).read_bytes()).hexdigest()
PRODUCER_KERNELS = {
    "utils.mthreads_infer_opt.window_fused:pack_kernel": "window_fused_pack_kernel_rne",
    "utils.mthreads_infer_opt.window_fused:unpack_kernel": "window_fused_unpack_kernel_rne",
    "utils.mthreads_infer_opt.rope_pair:value_kernel": "rope_pair_value_kernel_rne",
    "utils.mthreads_infer_opt.round2.rope_scale:paired": "round2_rope_scale_paired_rne",
    "utils.mthreads_infer_opt.round2.selected_norm:kernel": "round2_selected_norm_kernel_rne",
    "utils.mthreads_infer_opt.masked_softmax:kernel": "masked_softmax_kernel_rne",
}
SOURCES = []
STORAGE_OWNERS = {}


def storage_key(x):
    return x.device.type, x.device.index, x.untyped_storage()._cdata


def marked(x):
    original = x
    while isinstance(x, torch.Tensor):
        if getattr(x, "_fengwu_rne_operand", False):
            return True
        x = x._base
    owner = STORAGE_OWNERS.get(storage_key(original))
    return owner is not None and owner() is not None


def mark(x):
    x._fengwu_rne_operand = True
    key = storage_key(x)

    def expired(owner):
        if STORAGE_OWNERS.get(key) is owner:
            STORAGE_OWNERS.pop(key, None)

    STORAGE_OWNERS[key] = weakref.ref(x, expired)
    return x


def operand(x):
    if marked(x):
        return x
    return mark(operators.round_tensor(x))


def fuse_stores(module, name, pointers):
    key = module.__name__ + ":" + name
    setattr(module, name, getattr(operators, PRODUCER_KERNELS[key]))
    SOURCES.append(
        {
            "module": module.__name__,
            "kernel": name,
            "source": operators.__file__,
            "sha256": SOURCE_SHA256,
        }
    )


def mark_result(module, name, positions=None):
    prior = getattr(module, name)

    def forward(*args, **kwargs):
        result = prior(*args, **kwargs)
        if positions is None:
            return mark(result)
        for index in positions:
            mark(result[index])
        return result

    setattr(module, name, forward)


def install(model):
    convolution_mode = "ieee"
    assert not model.training and not torch.is_autocast_enabled("musa")
    assert not getattr(model, "_fengwu_precision_installed", False)
    assert not any(getattr(item, "save_attn", False) for item in model.modules()), (
        "Observed attention maps are not qualified"
    )
    parameters_before = tuple(
        (name, id(value), value.data_ptr()) for name, value in model.named_parameters()
    )
    state_keys_before = tuple(model.state_dict())
    from utils.mthreads_infer_opt import masked_softmax, rope_pair, window_fused
    from utils.mthreads_infer_opt.round2 import rope_scale, selected_norm

    for module, name, pointers in (
        (window_fused, "pack_kernel", {"Y"}),
        (window_fused, "unpack_kernel", {"Y"}),
        (rope_pair, "value_kernel", {"Y"}),
        (rope_scale, "paired", {"Q", "K"}),
        (selected_norm, "kernel", {"Y"}),
        (masked_softmax, "kernel", {"Y"}),
    ):
        fuse_stores(module, name, pointers)
    mark_result(window_fused, "pack")
    mark_result(window_fused, "unpack")
    mark_result(rope_pair, "pack_value")
    mark_result(rope_scale, "candidate", (0, 1))
    mark_result(selected_norm, "run", (1,))
    mark_result(masked_softmax, "run")
    from utils import Attention

    # The qualified attention installer creates one function with copied globals.
    # Redirect its two existing producer bindings, not the algorithm or callers.
    attention_globals = Attention.SD_attn.forward.__globals__
    for name in ("pack", "unpack"):
        assert name in Attention.SD_attn.forward.__code__.co_names
        attention_globals[name] = getattr(window_fused, name)
    # Preserve native FG GELU and Softmax calls in one real block each. Other
    # calls use project FG-supplement kernels, with unchanged semantic kinds.
    retained_gelu = None
    retained_softmax = None
    gelus = []
    softmaxes = []
    linears = []
    convolutions = []
    for name, module in model.named_modules():
        if type(module) is torch.nn.GELU:
            if retained_gelu is None:
                retained_gelu = name
                continue
            assert module.approximate == "none"

            def forward(self, x):
                assert (
                    x.is_contiguous() and x.dtype == torch.float32 and not torch.is_grad_enabled()
                )
                out = torch.empty_like(x)
                operators.gelu_rne[(triton.cdiv(x.numel(), 2048),)](
                    x, out, x.numel(), 2048, num_warps=4
                )
                return mark(out)

            module.forward = types.MethodType(forward, module)
            gelus.append(name)
        elif type(module) is torch.nn.Softmax:
            if retained_softmax is None:
                retained_softmax = name
                continue
            prior = module.forward

            def forward(self, x, prior=prior):
                if (
                    self.dim != -1
                    or not x.is_contiguous()
                    or x.dtype != torch.float32
                    or torch.is_grad_enabled()
                ):
                    return prior(x)
                n = x.shape[-1]
                br = 16 if n <= 128 else 1
                bc = triton.next_power_of_2(n)
                out = torch.empty_like(x)
                operators.softmax_rne[(triton.cdiv(x.numel() // n, br),)](
                    x, out, x.numel() // n, n, br, bc, num_warps=4
                )
                return mark(out)

            module.forward = types.MethodType(forward, module)
            softmaxes.append(name)
        elif type(module) is torch.nn.Linear:
            # Packed operands are non-persistent buffers. The logical Parameter,
            # state_dict values/keys, and optimizer parameter identity stay intact.
            with torch.no_grad():
                packed = operators.round_tensor(module.weight.detach())
            module.register_buffer("_fengwu_rne_weight", packed, persistent=False)
            module._fengwu_weight_version = module.weight._version

            def forward(self, x):
                assert not self.training and not torch.is_grad_enabled()
                assert self.weight._version == self._fengwu_weight_version, (
                    "Weight changed after inference packing"
                )
                return torch.nn.functional.linear(operand(x), self._fengwu_rne_weight, self.bias)

            module.forward = types.MethodType(forward, module)
            linears.append(name)
        elif convolution_mode and type(module) is torch.nn.ConvTranspose2d:
            prior = module.forward

            def forward(self, x, *args, prior=prior, **kwargs):
                assert not self.training and not torch.is_grad_enabled()
                previous = torch.backends.mudnn.allow_tf32
                try:
                    torch.backends.mudnn.allow_tf32 = False
                    return prior(x, *args, **kwargs)
                finally:
                    torch.backends.mudnn.allow_tf32 = previous

            module.forward = types.MethodType(forward, module)
            convolutions.append(name)

    def matmul(a, b):
        return torch.matmul(operand(a), operand(b))

    # Scoped generated attention bindings: never monkey-patch torch.Tensor.
    namespaces = [Attention.__dict__, Attention.SD_attn.forward.__globals__]
    for item in model.modules():
        if type(item).__name__ == "SD_attn":
            namespaces.append(item.forward.__func__.__globals__)
    changed = 0
    for namespace in namespaces:
        if "_infer_matmul" in namespace:
            namespace["_infer_matmul"] = matmul
            changed += 1
    assert changed > 0, "Qualified attention binding missing"
    assert parameters_before == tuple(
        (name, id(value), value.data_ptr()) for name, value in model.named_parameters()
    )
    assert state_keys_before == tuple(model.state_dict())
    model._fengwu_precision_installed = True
    return {
        "kind": "FP32_RNE_operands_and_IEEE_transpose_convolution",
        "kernels": SOURCES,
        "gelu": gelus,
        "softmax": softmaxes,
        "linears": len(linears),
        "convolution_mode": convolution_mode,
        "convolutions": convolutions,
        "retained_vendor_gelu": retained_gelu,
        "retained_vendor_softmax": retained_softmax,
        "storage_dtype": "float32",
        "logical_parameters_unchanged": True,
        "packed_weights_persistent": False,
        "multiply_policy": "native TF32 RNE operands / FP32 accumulation; original FP32 Conv2d; local IEEE FP32 ConvTranspose2d",
        "AMP": False,
        "qualification": "external acceptance ledger required; code activation alone is not evidence",
    }
