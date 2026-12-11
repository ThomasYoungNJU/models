"""Process-local, autograd-preserving static-work candidate for FengWu training.

This is an unvalidated research candidate, not a deployment module.  Importing
this file imports only the standard library.  ``install`` requires an already
constructed, FP32, single-NPU LGUnet_all and the exact audited training sources.
No inference Triton kernel, compiler, optimizer, checkpoint, or RNG API is used.

Validation interface:
    handle = install(model, preload_constants=True, cache_masks=True,
                     omit_unconsumed_means=True)
    metadata = handle.metadata()       # JSON-serializable, no device operations
    handle.uninstall()                 # only when no forward/backward is live

Use separate same-seed reference/candidate processes for component output/input
and parameter gradients, one AdamW update including state, and the complete
short trainer.  Cold preparation, stable timing and profiling stay separate.
The installation checks parameter identities and state_dict keys, but it does
not claim numerical, checkpoint, coverage, or performance validation.
"""

from __future__ import annotations

import collections
import contextvars
import functools
import hashlib
import inspect
import pathlib
import textwrap
import threading
import types

_CONTRACT = {
    "Attention.py": "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b",
    "Blocks.py": "ea07d645af4f8701c8f230479fba8fade97cb086218858ad977a54c09ac6e8ae",
    "positional_encodings.py": "6f202d59d9cfc4690b2e4f77ba890ad2aa381cb72ee4e746e2743fc19852b6db",
    "checkpoint_wrapper.py": "6af600d8d82af89dc2ebcd667d4f83e85ae9312c1b367fbdb69cba8e4c669967",
}
_BLOCK = contextvars.ContextVar("fengwu_ascend_static_block", default=None)
_ATTENTION = contextvars.ContextVar("fengwu_ascend_static_attention", default=None)
_SENTINEL = object()
_HOOK_NAMES = (
    "_forward_hooks",
    "_forward_pre_hooks",
    "_backward_hooks",
    "_backward_pre_hooks",
)
_GLOBAL_HOOK_NAMES = (
    "_global_forward_hooks",
    "_global_forward_pre_hooks",
    "_global_backward_hooks",
    "_global_backward_pre_hooks",
)


def _has_observers(module, torch):
    """A new observing hook makes the affected call use the original path."""
    registry = torch.nn.modules.module
    if any(bool(getattr(registry, name, {})) for name in _GLOBAL_HOOK_NAMES):
        return True
    return any(bool(getattr(child, name, {})) for child in module.modules() for name in _HOOK_NAMES)


def _source_variant(function, old, new, label):
    """Preserve the audited body except for one literal static-work edit."""
    source = textwrap.dedent(inspect.getsource(function))
    if source.count(old) != 1:
        raise RuntimeError(f"{label}: expected source marker is not unique")
    source = source.replace(old, new, 1)
    namespace = dict(function.__globals__)
    code = compile(source, f"<ascend_static:{label}>", "exec")
    exec(code, namespace)
    return namespace[function.__name__], hashlib.sha256(source.encode()).hexdigest()


class _Handle:
    def __init__(self, model, torch, options, source_sha):
        self.model = model
        self.torch = torch
        self.options = dict(options)
        self.source_sha = source_sha
        self.original_attributes = []
        self.hits = collections.Counter()
        self.cache = {}
        self.shared_masks = {}
        self.cached_mask_bytes = 0
        self.lock = threading.RLock()
        self.rows = []
        self.active = True
        self.generated_sha = {}

    def _set(self, module, name, value):
        self.original_attributes.append((module, name, module.__dict__.get(name, _SENTINEL)))
        setattr(module, name, value)

    def metadata(self):
        return {
            "candidate": "ascend_static_v1",
            "state": "installed_device_unvalidated" if self.active else "uninstalled",
            "options": dict(self.options),
            "source_sha256": dict(self.source_sha),
            "generated_source_sha256": dict(self.generated_sha),
            "modules": list(self.rows),
            "hits": dict(self.hits),
            "cached_mask_count": len(self.shared_masks),
            "cached_mask_bytes": self.cached_mask_bytes,
            "scope": {
                "FP32_only": True,
                "new_custom_autograd_or_device_kernel": False,
                "parameter_objects_and_state_dict_keys_preserved": True,
                "checkpoint_wrappers_and_options_unchanged": True,
                "rng_apis_or_random_work_added": False,
                "optimizer_and_scheduler_unchanged": True,
                "all_138_prediction_channels_preserved": True,
                "original_attention_return_preserved_for_direct_or_observed_calls": True,
                "retained_real_mean_module": next(
                    (row["name"] for row in self.rows if row.get("retain_mean")), None
                ),
                "retained_real_mask_module": next(
                    (row["name"] for row in self.rows if row.get("retain_mask")), None
                ),
            },
            "checkpoint_contract": (
                "Constants are moved before any forward. Cached masks are requires_grad=False, "
                "depend only on audited static geometry/device/dtype, are never modified by this "
                "helper, and original native attention/MLP/autograd operations remain. The same "
                "parent-context decision is made on ordinary forward and checkpoint recompute. "
                "Numerical gradients, saved-tensor/checkpoint consistency, actual FG coverage "
                "and complete short-trainer equivalence still require device validation. "
                "Do not add/remove hooks or change geometry/options between forward/backward."
            ),
            "validation_required": [
                "component forward, input gradients and every parameter gradient",
                "checkpoint enabled forward/backward including recompute and saved-tensor checks",
                "one unchanged AdamW update: parameter values, step and exp_avg/exp_avg_sq",
                "full independent short training and validation with same seed/data/order",
                "ordinary stable timing, peak memory and independent actual FG path audit",
            ],
        }

    def uninstall(self):
        """Call only after all model work and autograd graphs have finished."""
        if not self.active:
            return
        for module, name, original in reversed(self.original_attributes):
            if original is _SENTINEL:
                delattr(module, name)
            else:
                setattr(module, name, original)
        self.cache.clear()
        self.shared_masks.clear()
        self.cached_mask_bytes = 0
        self.active = False


def install(
    model,
    *,
    preload_constants=True,
    cache_masks=True,
    omit_unconsumed_means=True,
    retain_mean_name=None,
    retain_mask_name=None,
    max_masks_per_module=4,
    max_mask_cache_bytes=512 * 1024 * 1024,
):
    """Install only on this model's exact known modules, never on global classes.

    One original real mean and one original shifted-mask construction path are
    retained by default.  They are normal model work, not synthetic coverage
    calls; they do not themselves prove any amount of FlagGems coverage.
    Passing optional names selects the retained modules; invalid names fail.
    No cache eviction/shape proliferation occurs: after the per-module cap,
    an unseen geometry uses the original construction path.
    """
    import torch

    if not isinstance(max_masks_per_module, int) or max_masks_per_module < 1:
        raise ValueError("max_masks_per_module must be a positive integer")
    if not isinstance(max_mask_cache_bytes, int) or max_mask_cache_bytes < 0:
        raise ValueError("max_mask_cache_bytes must be a nonnegative integer")
    modules = list(model.named_modules(remove_duplicate=False))
    parameters = list(model.parameters())
    if not parameters:
        raise RuntimeError("An already-created model with NPU parameters is required")
    device = parameters[0].device
    if device.type != "npu" or any(
        p.device != device or (p.is_floating_point() and p.dtype != torch.float32)
        for p in parameters
    ):
        raise RuntimeError("Candidate requires same single NPU and FP32 model parameters")
    if torch.is_autocast_enabled("npu"):
        raise RuntimeError("The audited candidate requires NPU autocast disabled")
    if any("_ascend_static_handle" in module.__dict__ for _, module in modules):
        raise RuntimeError("This model already has an ascend_static installation")

    attentions = [
        (name, module)
        for name, module in modules
        if type(module).__name__ == "SD_attn"
        and type(module).__module__.endswith("networks.utils.Attention")
    ]
    if not attentions:
        raise RuntimeError("No audited training SD_attn modules found")
    types_found = {type(module) for _, module in attentions}
    if len(types_found) != 1:
        raise RuntimeError("Mixed attention classes are outside the source contract")
    attention_type = next(iter(types_found))
    source_root = pathlib.Path(inspect.getfile(attention_type)).resolve().parent
    source_sha = {
        name: hashlib.sha256((source_root / name).read_bytes()).hexdigest() for name in _CONTRACT
    }
    if source_sha != _CONTRACT:
        raise RuntimeError(f"Training source contract differs: {source_sha}")
    if (
        pathlib.Path(attention_type.forward.__code__.co_filename).resolve()
        != source_root / "Attention.py"
    ):
        raise RuntimeError("Attention class forward was replaced by another process-local helper")

    occurrence_count = collections.Counter(id(module) for _, module in modules)
    parents = {}
    for _, parent in modules:
        for child in parent._modules.values():
            if child is not None:
                parents.setdefault(id(child), []).append(parent)
    eligible = []
    for name, attention in attentions:
        owners = parents.get(id(attention), [])
        if occurrence_count[id(attention)] != 1 or len(owners) != 1:
            continue
        block = owners[0]
        if (
            type(block).__name__ != "Windowattn_block"
            or not type(block).__module__.endswith("networks.utils.Blocks")
            or block._modules.get("attn") is not attention
            or getattr(block, "attn_type", None) != "windowattn"
            or "forward" in block.__dict__
            or "forward" in attention.__dict__
            or "create_mask" in attention.__dict__
            or pathlib.Path(type(block).forward.__code__.co_filename).resolve()
            != source_root / "Blocks.py"
        ):
            continue
        eligible.append((name, attention, block))
    if not eligible:
        raise RuntimeError("No unique, unchanged attention-parent contracts found")
    names = {name for name, _, _ in eligible}
    if retain_mean_name is None:
        retain_mean_name = eligible[0][0]
    if retain_mean_name not in names:
        raise ValueError("retain_mean_name must name an eligible real attention module")
    shifted = [
        name
        for name, attention, _ in eligible
        if len(attention.window_size) == 2 and attention.shift_size[-1] > 0
    ]
    if retain_mask_name is None and shifted:
        retain_mask_name = shifted[0]
    if retain_mask_name is not None and retain_mask_name not in shifted:
        raise ValueError("retain_mask_name must name an eligible shifted attention module")

    original_forward = attention_type.forward
    no_mean_forward, no_mean_sha = _source_variant(
        original_forward,
        "    save_attn = attn.mean(dim=-3)",
        "    save_attn = None  # Audited parent does not return/consume this value.",
        "unconsumed_mean_only",
    )
    options = {
        "preload_constants": bool(preload_constants),
        "cache_masks": bool(cache_masks),
        "omit_unconsumed_means": bool(omit_unconsumed_means),
        "max_masks_per_module": max_masks_per_module,
        "max_mask_cache_bytes": max_mask_cache_bytes,
        "retain_mean_name": retain_mean_name,
        "retain_mask_name": retain_mask_name,
    }
    handle = _Handle(model, torch, options, source_sha)
    handle.generated_sha["unconsumed_mean_forward"] = no_mean_sha
    before_parameters = tuple(id(p) for p in parameters)
    before_keys = tuple(model.state_dict().keys())

    def block_wrapper(original, attention_id):
        @functools.wraps(original)
        def forward(block, *args, **kwargs):
            valid = handle.active and not bool(block.save_attn) and not _has_observers(block, torch)
            token = _BLOCK.set((id(block), attention_id) if valid else None)
            try:
                return original(*args, **kwargs)
            finally:
                _BLOCK.reset(token)

        return forward

    def attention_wrapper(original, owner_id, name):
        @functools.wraps(original)
        def forward(attention, x):
            valid = (
                handle.active
                and _BLOCK.get() == (owner_id, id(attention))
                and x.device == device
                and x.dtype == torch.float32
                and not torch.is_autocast_enabled("npu")
                and not _has_observers(attention, torch)
            )
            token = _ATTENTION.set(id(attention) if valid else None)
            try:
                if valid and omit_unconsumed_means and name != retain_mean_name:
                    handle.hits["unconsumed_mean_omitted"] += 1
                    return no_mean_forward(attention, x)
                handle.hits["original_attention_mean_path"] += 1
                return original(x)
            finally:
                _ATTENTION.reset(token)

        return forward

    def mask_wrapper(original, name):
        @functools.wraps(original)
        def create_mask(attention, x):
            valid = (
                handle.active
                and cache_masks
                and name != retain_mask_name
                and _ATTENTION.get() == id(attention)
                and x.device == device
                and x.dtype == torch.float32
                and len(attention.window_size) == 2
            )
            if not valid:
                handle.hits["original_mask_construction"] += 1
                return original(x)
            key = (
                tuple(x.shape[1:3]),
                str(x.device),
                str(x.dtype),
                tuple(attention.window_size),
                tuple(attention.total_window_size),
                tuple(attention.shift_size),
                tuple(attention.dilated_size),
            )
            with handle.lock:
                cache = handle.cache[id(attention)]
                if key in cache:
                    handle.hits["mask_cache_hit"] += 1
                    return cache[key]
                if len(cache) >= max_masks_per_module:
                    handle.hits["mask_cache_capacity_fallback"] += 1
                    return original(x)
                # The audited constructor has no module-specific learned data.
                # Identical geometry shares one read-only tensor across blocks,
                # rather than persistently retaining repeated large 72x72 masks.
                if key in handle.shared_masks:
                    cache[key] = handle.shared_masks[key]
                    handle.hits["mask_geometry_shared_hit"] += 1
                    return cache[key]
                # The audited constructor uses x only for shape/device, never its
                # values.  It is already non-differentiable; make that explicit.
                with torch.no_grad():
                    mask = original(x)
                if mask.requires_grad or mask.device != device or mask.dtype != torch.float32:
                    raise RuntimeError("Audited static-mask contract no longer holds")
                size = mask.numel() * mask.element_size()
                if handle.cached_mask_bytes + size > max_mask_cache_bytes:
                    handle.hits["mask_cache_byte_limit_original_fallback"] += 1
                    return mask
                cache[key] = mask
                handle.shared_masks[key] = mask
                handle.cached_mask_bytes += size
                handle.hits["mask_cache_miss_original_construction"] += 1
                return mask

        return create_mask

    try:
        for name, attention, block in eligible:
            handle.cache[id(attention)] = {}
            if preload_constants:
                rope = attention.position_enc
                if type(rope).__name__ != "rope2" or "forward" in rope.__dict__:
                    raise RuntimeError("Unexpected or already-wrapped position encoder")
                # Do not preload the unused rope_quad module or generate new trig
                # values.  Move exactly the stored constants consumed by forward.
                with torch.no_grad():
                    for attribute in ("sin1", "cos1", "sin2", "cos2"):
                        value = getattr(rope, attribute)
                        if (
                            not torch.is_tensor(value)
                            or value.requires_grad
                            or value.dtype != torch.float32
                        ):
                            raise RuntimeError("Expected immutable FP32 RoPE constants")
                        handle._set(rope, attribute, value.to(device=device))
                    scale = attention.scale
                    if (
                        not torch.is_tensor(scale)
                        or scale.requires_grad
                        or scale.dtype != torch.float32
                    ):
                        raise RuntimeError("Expected immutable FP32 attention scale")
                    handle._set(attention, "scale", scale.to(device=device))
            handle._set(
                block,
                "forward",
                types.MethodType(block_wrapper(block.forward, id(attention)), block),
            )
            handle._set(
                attention,
                "forward",
                types.MethodType(attention_wrapper(attention.forward, id(block), name), attention),
            )
            handle._set(
                attention,
                "create_mask",
                types.MethodType(mask_wrapper(attention.create_mask, name), attention),
            )
            handle.rows.append(
                {
                    "name": name,
                    "retain_mean": name == retain_mean_name,
                    "retain_mask": name == retain_mask_name,
                    "window": list(attention.window_size),
                    "shift": list(attention.shift_size),
                    "head_dim": attention.dim // attention.num_heads,
                    "observed_call_fallback": "original full attention and original mask",
                    "direct_attention_call_fallback": "original full attention and original mask",
                }
            )
        handle._set(model, "_ascend_static_handle", handle)
        if tuple(id(p) for p in model.parameters()) != before_parameters:
            raise RuntimeError("Parameter identity changed unexpectedly")
        if tuple(model.state_dict().keys()) != before_keys:
            raise RuntimeError("state_dict keys changed unexpectedly")
    except BaseException:
        handle.uninstall()
        raise
    return handle
