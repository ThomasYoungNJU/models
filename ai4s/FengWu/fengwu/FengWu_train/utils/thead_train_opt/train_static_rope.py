"""NEW PPU CUDA port, NOT qualified by prior MUSA results."""

"""NEW UNVALIDATED exact static-mask composition with the OLD qualified RoPE.

Adds source-qualified raw-mask caching and omits only means unconsumed by the
unchanged parent block. A real original shifted block remains. Observer/save
guards restore the previous mean-producing path; all state is process-local.
Fresh component and complete A1/A2/B gates are mandatory on MUSA.

Only the constant mask operand's storage layout changes. The actual original
``scores + mask`` ATen add, native autograd, Softmax, GEMMs, FP32 arithmetic,
parameters and activation-checkpoint owners remain. No private arithmetic
kernel is introduced and this module itself earns NO FlagGems credit. Actual
registered-implementation / successful-launch proof is still a separate gate.

The original create_mask runs unchanged on cache misses. A bounded raw-mask
cache retains only detached geometry constants; a second bounded cache
materializes their head broadcasts. No activation, parameter or gradient is
cached; checkpoint model/parameter recomputation remains required and tested.
Cold materialization must be reported separately, not hidden in performance.
Device component, checkpoint/full-update, coverage and ordinary timing gates
have NOT been run for this prototype. Install only inside an isolated test.
"""

import collections
import hashlib
import inspect
import pathlib
import pickle
import random
import textwrap
import types

import torch

STATUS = "offline prototype; NOT device-qualified"
ATTENTION_SHA = "150f6386eca76f3e55dad89b7bc6302fe683c5b49ca814272bf7ec1aa30aba1b"
UTILS_SHA = "146ea85bfc19e484c61b7fc160c7ae46bcd5a64aa96e407a4a448bba5581ba0c"
ROPE_SHA = "531bc96b43a5efd91d413db10b776e699b72683c3b1408d0be7abea499b61204"
WINDOW_SHA = "3480e8434ce8c219e4551f8ac379dbfcfe8a91ec2b166bea360d201472b073f9"
CHECKPOINT_SHA = "6af600d8d82af89dc2ebcd667d4f83e85ae9312c1b367fbdb69cba8e4c669967"
DEFAULT_LIMIT_BYTES = 512 * 1024 * 1024
_MASK_EXPRESSION = (
    "attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)"
)


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _identity(model):
    return (
        tuple((name, id(value)) for name, value in model.named_parameters()),
        tuple((name, id(value)) for name, value in model.named_buffers()),
        tuple(model.state_dict()),
        tuple(
            (name, id(module), id(module.module))
            for name, module in model.named_modules()
            if type(module).__name__ == "checkpoint_wrapper"
        ),
    )


def _code_signature(function):
    """Ignore filename/line positions, not the actual executed Python code."""
    code = function.__code__
    assert not code.co_freevars and not code.co_cellvars
    return (
        code.co_code,
        code.co_consts,
        code.co_names,
        code.co_varnames,
        code.co_argcount,
        code.co_kwonlyargcount,
        code.co_posonlyargcount,
        code.co_flags,
    )


def _rewrite_existing(source, rope, window):
    """Reconstruct only frozen rope/window fragments before verifying bytecode."""
    if rope:
        tokens = (
            "q, k, v = qkv.unbind(0)",
            "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "q = q * self.scale.to(q)",
        )
        assert all(source.count(token) == 1 for token in tokens)
        source = source.replace(tokens[0], "q, k, v = _train_rope_run(self, qkv)")
        for token in tokens[1:]:
            source = source.replace(token, "")
    if window:
        start = source.index("    if self.shift_size[-1] > 0:")
        marker = "    B_, N, C = x_windows.shape"
        end = source.index(marker, start) + len(marker)
        source = (
            source[:start]
            + (
                "    x_windows = _train_window_pack(x, self)\n"
                "    B = x_windows.shape[0] // (self.dilated_size[0] * self.dilated_size[1])\n"
                "    B_, N, C = x_windows.shape"
            )
            + source[end:]
        )
        start = source.index("    attn_windows = (attn @ v).transpose(1, 2).reshape(B_, N, C)")
        end = source.index("    x = self.proj(x)", start)
        source = (
            source[:start]
            + ("    product = attn @ v\n    x = _train_window_unpack(product, x, self)\n\n")
            + source[end:]
        )
    return source


def _forward_source(attention):
    current = attention.forward
    assert isinstance(current, types.MethodType)
    window_prior = getattr(attention, "_train_window_original_forward", None)
    rope_prior = getattr(attention, "_train_rope_original_forward", None)
    original = rope_prior or window_prior or current
    path = pathlib.Path(inspect.getsourcefile(original.__func__))
    assert _sha(path) == ATTENTION_SHA and _sha(path.parent / "utils.py") == UTILS_SHA
    assert "create_mask" not in attention.__dict__, "Unknown instance mask override"
    assert _sha(inspect.getsourcefile(type(attention).create_mask)) == ATTENTION_SHA
    source = textwrap.dedent(inspect.getsource(original.__func__))
    namespace = dict(original.__func__.__globals__)
    geometry_guard = None
    if window_prior is not None:
        wrapper = current.__func__
        assert _sha(inspect.getsourcefile(wrapper)) == WINDOW_SHA
        defaults = wrapper.__defaults__
        assert defaults and len(defaults) == 2 and defaults[0] is window_prior
        actual = defaults[1]
        assert isinstance(actual, types.FunctionType)
        for name in ("pack", "unpack", "geometry"):
            assert _sha(inspect.getsourcefile(wrapper.__globals__[name])) == WINDOW_SHA
        geometry_guard = wrapper.__globals__["geometry"]
        for name, original_name in (
            ("_train_window_pack", "pack"),
            ("_train_window_unpack", "unpack"),
        ):
            value = wrapper.__globals__[original_name]
            assert actual.__globals__.get(name) is value
            namespace[name] = value
    else:
        actual = current.__func__
    if rope_prior is not None:
        run = actual.__globals__.get("_train_rope_run")
        assert run is not None and _sha(inspect.getsourcefile(run)) == ROPE_SHA
        namespace["_train_rope_run"] = run
    source = _rewrite_existing(source, rope_prior is not None, window_prior is not None)
    check_namespace = dict(namespace)
    exec(compile(source, __file__ + "::<existing_forward_check>", "exec"), check_namespace)
    expected = check_namespace[original.__func__.__name__]
    if rope_prior is None and window_prior is None:
        # CPython 3.12 class-scope compilation changes LOAD_GLOBAL/LOAD_ATTR
        # NULL-call placement versus standalone exec (same AST/math). The full
        # source SHA above plus exact original class-method identity is stronger
        # than recompiling a dedented copy in a different compiler context.
        assert actual is type(attention).forward, "Unknown original forward replacement"
    else:
        assert _code_signature(expected) == _code_signature(actual), (
            "Unknown forward transformation"
        )
    for name in expected.__code__.co_names:
        if name in namespace:
            assert actual.__globals__.get(name) is namespace[name], "Unknown global rebinding"
    assert source.count(_MASK_EXPRESSION) == 1
    return current, source, namespace, original.__func__.__name__, geometry_guard


def _geometry_key(attention, height, width):
    window = tuple(attention.window_size)
    dilation = tuple(attention.dilated_size)
    shift = tuple(attention.shift_size)
    total = tuple(attention.total_window_size)
    assert len(window) == len(dilation) == len(total) == 2
    assert len(shift) == 2, "Only the observed shifted 2-D masks are audited"
    assert all(
        type(value) is int and value > 0
        for value in (height, width, attention.num_heads, *window, *dilation, *total)
    )
    assert total == tuple(a * b for a, b in zip(window, dilation, strict=False))
    assert height % total[0] == width % total[1] == 0
    assert 0 < shift[0] < height and 0 < shift[1] < width
    assert total[-1] != width, "The original global-window path does not use a mask"
    return (height, width, window, dilation, shift, total, attention.num_heads)


class DenseMaskCache:
    """Single-training-thread LRU; never a buffer, parameter, or graph tensor.

    A hit is restricted to the same MUSA stream as its original materialization.
    A different stream falls back to the unchanged broadcast expression; no
    hidden cross-stream wait or unrecorded event is introduced. The memory cap
    controls retained cache bytes, not Torch's allocator reservation.
    """

    def __init__(self, max_bytes=DEFAULT_LIMIT_BYTES, add_layout="dense5d"):
        assert type(max_bytes) is int and 0 < max_bytes <= DEFAULT_LIMIT_BYTES
        assert add_layout in ("dense5d", "flat1d")
        self.max_bytes = max_bytes
        self.add_layout = add_layout
        self.entries = collections.OrderedDict()
        self.bytes = 0
        self.hits = self.builds = self.fallbacks = self.evictions = 0

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def report(self):
        return {
            "retained_bytes": self.bytes,
            "max_bytes": self.max_bytes,
            "add_layout": self.add_layout,
            "entries": len(self.entries),
            "hits": self.hits,
            "cold_materializations": self.builds,
            "fallbacks": self.fallbacks,
            "evictions": self.evictions,
            "cache_contains_only_detached_constant_masks": True,
            "cold_materialization_cost_is_not_a_steady_state_speedup": True,
        }

    def operand(self, attention, scores, mask, height, width):
        # Fail closed to the actual original expression for unsupported inputs.
        if (
            scores.ndim != 5
            or mask.ndim != 3
            or scores.shape[0] != 1
            or scores.dtype != torch.float32
            or mask.dtype != torch.float32
            or scores.device.type != "cuda"
            or mask.device != scores.device
            or mask.requires_grad
            or not scores.is_contiguous()
            or not mask.is_contiguous()
        ):
            self.fallbacks += 1
            return mask.unsqueeze(1).unsqueeze(0)
        geometry = _geometry_key(attention, height, width)
        tokens = geometry[2][0] * geometry[2][1]
        windows = height * width // tokens
        assert tuple(scores.shape) == (1, windows, attention.num_heads, tokens, tokens)
        assert tuple(mask.shape) == (windows, tokens, tokens)
        required = scores.numel() * scores.element_size()
        if required > self.max_bytes:
            self.fallbacks += 1
            return mask.unsqueeze(1).unsqueeze(0)
        stream_query = getattr(torch.cuda, "current_stream", None)
        if not callable(stream_query):
            self.fallbacks += 1
            return mask.unsqueeze(1).unsqueeze(0)
        stream = stream_query(scores.device)
        key = (
            geometry,
            scores.device.type,
            scores.device.index,
            str(scores.dtype),
            tuple(scores.shape),
            tuple(scores.stride()),
            tuple(mask.shape),
            tuple(mask.stride()),
        )
        if key in self.entries:
            value, origin_stream, _ = self.entries[key]
            if stream != origin_stream:
                self.fallbacks += 1
                return mask.unsqueeze(1).unsqueeze(0)
            self.entries.move_to_end(key)
            self.hits += 1
            return value
        while self.bytes + required > self.max_bytes:
            _, (_, _, amount) = self.entries.popitem(last=False)
            self.bytes -= amount
            self.evictions += 1
        with torch.no_grad():
            value = mask.unsqueeze(1).unsqueeze(0).expand(tuple(scores.shape)).contiguous().detach()
        assert tuple(value.shape) == tuple(scores.shape) and value.is_contiguous()
        assert value.dtype == scores.dtype and not value.requires_grad and value.grad_fn is None
        self.entries[key] = (value, stream, required)
        self.bytes += required
        self.builds += 1
        return value

    def add(self, attention, scores, mask, height, width):
        # Both original registered FG/native routing and Torch autograd remain.
        operand = self.operand(attention, scores, mask, height, width)
        if (
            self.add_layout == "flat1d"
            and tuple(operand.shape) == tuple(scores.shape)
            and scores.is_contiguous()
            and operand.is_contiguous()
        ):
            # Strict views, NOT reshape/copies: same indexwise arithmetic and
            # native view VJP. The actual rank-1 FG routing needs fresh proof.
            return (scores.view(-1) + operand.view(-1)).view(tuple(scores.shape))
        return scores + operand


class RawMaskCache:
    """Exact constant masks; no input values, activations, Parameters or buffers."""

    def __init__(self, limit=128 * 1024**2):
        self.limit = limit
        self.entries = collections.OrderedDict()
        self.bytes = 0
        self.hits = self.builds = self.fallbacks = 0

    def get(self, attention, x, original):
        if x.device.type != "cuda" or x.dtype != torch.float32 or x.ndim != 4 or x.shape[0] != 1:
            self.fallbacks += 1
            return original(x)
        height, width = x.shape[1:3]
        key = (
            height,
            width,
            tuple(attention.window_size),
            tuple(attention.dilated_size),
            tuple(attention.shift_size),
            str(x.device),
            str(x.dtype),
        )
        stream = torch.cuda.current_stream(x.device)
        if key in self.entries:
            mask, origin, size = self.entries[key]
            if stream == origin:
                self.hits += 1
                self.entries.move_to_end(key)
                return mask
            self.fallbacks += 1
            return original(x)
        mask = original(x)
        assert mask.dtype == torch.float32 and not mask.requires_grad and mask.grad_fn is None
        size = mask.numel() * mask.element_size()
        if size > self.limit:
            self.fallbacks += 1
            return mask
        while self.bytes + size > self.limit:
            _, (_, _, removed) = self.entries.popitem(last=False)
            self.bytes -= removed
        self.entries[key] = (mask, stream, size)
        self.bytes += size
        self.builds += 1
        return mask

    def report(self):
        return {
            "bytes": self.bytes,
            "hits": self.hits,
            "builds": self.builds,
            "fallbacks": self.fallbacks,
            "max_bytes": self.limit,
            "constant_only": True,
        }

    def clear(self):
        self.entries.clear()
        self.bytes = 0


def _observed(attention, parent):
    api = torch.nn.modules.module
    return (
        parent is None
        or parent.save_attn
        or any(
            getattr(owner, key, {})
            for owner in (attention, parent)
            for key in (
                "_forward_hooks",
                "_forward_pre_hooks",
                "_backward_hooks",
                "_backward_pre_hooks",
            )
        )
        or any(
            bool(getattr(api, name, {}))
            for name in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
                "_global_backward_pre_hooks",
            )
        )
    )


def _prepare(attention, cache, parent, raw_cache, counters, rope_run=None, rope_observed=None):
    prior, source, namespace, function_name, geometry_guard = _forward_source(attention)
    replacement = (
        "attn = _train_mask_layout_add(self, "
        "attn.view(B_ // nW, nW, self.num_heads, N, N), mask, H, W)"
    )
    source = source.replace(_MASK_EXPRESSION, replacement)
    namespace["_train_mask_layout_add"] = cache.add
    assert source.count("save_attn = attn.mean(dim=-3)") == 1
    source = source.replace("save_attn = attn.mean(dim=-3)", "save_attn = None")
    if rope_run is not None:
        expressions = (
            "q, k, v = qkv.unbind(0)",
            "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
            "q = q * self.scale.to(q)",
        )
        assert all(source.count(t) == 1 for t in expressions)
        source = source.replace(expressions[0], "q, k, v = _thead_composite_rope(self, qkv)")
        for t in expressions[1:]:
            source = source.replace(t, "")
        namespace["_thead_composite_rope"] = rope_run
    exec(compile(source, __file__ + "::<dense_mask_attention>", "exec"), namespace)
    candidate = namespace[function_name]

    def forward(self, x):
        if (
            x.device.type != "cuda"
            or x.dtype != torch.float32
            or x.ndim != 4
            or x.shape[0] != 1
            or _observed(self, parent)
            or (
                rope_run is not None
                and (not self.training or not torch.is_grad_enabled() or rope_observed(self))
            )
        ):
            counters["guard_fallbacks"] += 1
            return prior(x)
        if geometry_guard is not None:
            geometry_guard(self, *x.shape[1:3])
        counters["unconsumed_mean_omitted_calls"] += 1
        return candidate(self, x)

    return prior, forward, hashlib.sha256(source.encode()).hexdigest()


def install(
    model,
    max_bytes=DEFAULT_LIMIT_BYTES,
    keep_original_prefix="enc.enc_list.0.",
    retain_original_rope_name=None,
    add_layout="dense5d",
    rope_run=None,
    rope_observed=None,
):
    """Add after frozen rope/window; uninstall FIRST, with no live graph.

    Only exact known SD_attn sources and known wrappers are accepted. The
    unmodified surface window encoder is kept as real work; no calls are added
    merely to manufacture a coverage kind. A FINAL composite may additionally
    request one exact ``retain_original_rope_name`` to restore its genuine
    original RoPE (and genuine unbind-VJP stack). This is original model work,
    not a synthetic coverage call. The isolated component API need not own a
    whole encoder, so retention is explicit rather than silently invented.
    """
    assert not hasattr(model, "_train_mask_layout_state"), "Already installed"
    before = _identity(model)
    parameters = list(model.parameters())
    assert parameters and all(
        p.dtype == torch.float32 and p.device.type == "cuda" for p in parameters
    )
    assert torch.backends.cudnn.allow_tf32 is True
    cache = DenseMaskCache(max_bytes, add_layout=add_layout)
    raw_cache = RawMaskCache()
    raw_methods = []
    counters = {"unconsumed_mean_omitted_calls": 0, "guard_fallbacks": 0}
    parents = {
        id(module.attn): module
        for module in model.modules()
        if type(module).__name__ == "Windowattn_block" and type(module.attn).__name__ == "SD_attn"
    }
    retained_rope = None
    if retain_original_rope_name is not None:
        assert isinstance(retain_original_rope_name, str) and retain_original_rope_name
        matches = [
            (name, module)
            for name, module in model.named_modules()
            if name == retain_original_rope_name
        ]
        assert len(matches) == 1, "Exact retained attention name must resolve once"
        name, attention = matches[0]
        assert type(attention).__name__ == "SD_attn" and attention.shift_size[-1] == 0
        assert not hasattr(attention, "_train_window_original_forward"), (
            "Retain a real surface branch already left untouched by window optimization"
        )
        original_rope = getattr(attention, "_train_rope_original_forward", None)
        assert original_rope is not None, "No known paired-RoPE patch to restore"
        _forward_source(attention)  # Verify current frozen RoPE, not an unknown wrapper.
        assert attention.forward.__func__ is not original_rope.__func__
        retained_rope = (name, attention, attention.forward, original_rope)
    prepared, retained = [], []
    for name, attention in model.named_modules():
        if type(attention).__name__ != "SD_attn":
            continue
        if keep_original_prefix and name.startswith(keep_original_prefix):
            retained.append(name)
            continue
        parent = parents.get(id(attention))
        assert parent is not None and not parent.save_attn
        prior, forward, sha = _prepare(
            attention, cache, parent, raw_cache, counters, rope_run, rope_observed
        )
        prepared.append((name, attention, prior, forward, sha))
    assert prepared, "No exact known shifted attention was prepared"
    for _, attention, _, forward, _ in prepared:
        attention.forward = types.MethodType(forward, attention)
        original_mask = attention.create_mask

        def create(owner, x, original=original_mask):
            return raw_cache.get(owner, x, original)

        attention.create_mask = types.MethodType(create, attention)
        raw_methods.append((attention, original_mask))
    if retained_rope is not None:
        _, attention, _, original_rope = retained_rope
        attention.forward = original_rope
    model._train_mask_layout_state = {
        "cache": cache,
        "prepared": prepared,
        "retained_rope": retained_rope,
        "raw_cache": raw_cache,
        "raw_methods": raw_methods,
        "counters": counters,
    }
    assert _identity(model) == before, "Parameter/buffer/state_dict/checkpoint identity changed"
    return {
        "status": STATUS,
        "strategy": "constant head-mask dense operand; original add/autograd",
        "changed": [{"name": name, "source_sha256": sha} for name, _, _, _, sha in prepared],
        "retained_original_surface": retained,
        "cache": cache.report(),
        "retained_real_original_rope": None if retained_rope is None else retained_rope[0],
        "original_unbind_VJP_stack_expected_but_independent_audit_required": retained_rope
        is not None,
        "FlagGems_credit": False,
        "actual_original_add_FG_launch_audit_required": True,
        "new_fp_arithmetic_rng_or_custom_backward": False,
        "source_mask_creation_softmax_checkpoint_and_parameters_unchanged": True,
        "full_update_coverage_ordinary_timing_and_cold_cost_pending": True,
    }


def cache_report(model):
    state = model._train_mask_layout_state
    return dict(dense=state["cache"].report(), raw=state["raw_cache"].report(), **state["counters"])


def uninstall(model):
    state = getattr(model, "_train_mask_layout_state", None)
    if state is None:
        return []
    changed = []
    for name, attention, prior, forward, _ in state["prepared"]:
        assert attention.forward.__func__ is forward, "Uninstall dependent patches in reverse order"
        attention.forward = prior
        changed.append(name)
    if state["retained_rope"] is not None:
        name, attention, prior, original_rope = state["retained_rope"]
        assert attention.forward.__func__ is original_rope.__func__, "Unknown dependent RoPE patch"
        attention.forward = prior
        changed.append(name + " (restore paired-RoPE research wrapper)")
    state["cache"].clear()
    state["raw_cache"].clear()
    for attention, original in state["raw_methods"]:
        del attention.create_mask
        assert attention.create_mask.__func__ is original.__func__
    del model._train_mask_layout_state
    return changed


def _equal(a, b, finite_required):
    assert a.shape == b.shape and a.dtype == b.dtype
    result = {
        "exact": bool(torch.equal(a, b)),
        "same_finite_pattern": bool(torch.equal(torch.isfinite(a), torch.isfinite(b))),
        "no_nan": bool(not torch.isnan(a).any().item() and not torch.isnan(b).any().item()),
    }
    if finite_required:
        result["finite"] = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    assert result["exact"] and result["same_finite_pattern"] and result["no_nan"], result
    if finite_required:
        assert result["finite"], result
    return result


def component_test(attention, scores, mask, height, width, grad_output=None, cache=None):
    """Diagnostic ONLY: actual FP32 geometry, masked -inf FWD and input VJP.

    Call with actual captured inputs and both contiguous/strided upstreams.
    Scores may contain -inf after the reference mask add by design; matching
    infinities are required and NaNs forbidden, not falsely called nonfinite
    model output. A cache hit and separate cache-miss cost must both be tested.
    This does not time a model or certify its numerical/FlagGems coverage.
    """
    _geometry_key(attention, height, width)
    assert scores.dtype == mask.dtype == torch.float32 and scores.device.type == "cuda"
    assert scores.device == mask.device and not mask.requires_grad
    assert torch.isfinite(scores).all().item(), "Supply real finite pre-mask attention scores"
    cache = cache if cache is not None else DenseMaskCache()
    if grad_output is None:
        # Deterministic diagnostic input, no RNG and no model-performance work.
        row = torch.arange(scores.shape[-1], dtype=torch.int32, device=scores.device)
        grad_output = (
            (row.remainder(29).to(torch.float32) - 14.0).view(1, 1, 1, 1, -1).expand_as(scores)
        )
    assert grad_output.shape == scores.shape and grad_output.dtype == scores.dtype
    leaf = scores.detach().requires_grad_(True)
    reference = leaf + mask.unsqueeze(1).unsqueeze(0)
    (original_vjp,) = torch.autograd.grad(reference, leaf, grad_output)
    before = cache.report()
    proposed = cache.add(attention, leaf, mask, height, width)
    (proposed_vjp,) = torch.autograd.grad(proposed, leaf, grad_output)
    report = {
        "status": "component only; complete training qualification pending",
        "score_shape": list(scores.shape),
        "score_stride": list(scores.stride()),
        "mask_shape": list(mask.shape),
        "mask_stride": list(mask.stride()),
        "upstream_stride": list(grad_output.stride()),
        "dtype": str(scores.dtype),
        "forward": _equal(proposed, reference, finite_required=False),
        "input_vjp": _equal(proposed_vjp, original_vjp, finite_required=True),
        "cache_before": before,
        "cache_after": cache.report(),
        "private_kernel_or_custom_autograd_added": False,
        "actual_FG_registration_and_completed_launch_not_proven_by_this_function": True,
    }
    assert cache.builds > 0, "Unsupported fallback is not candidate device qualification"
    return report


def _rng_snapshot():
    import numpy as np

    return {
        "cpu": torch.get_rng_state().clone(),
        "cuda": torch.cuda.get_rng_state(0).cpu().clone(),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }


def _rng_restore(state):
    import numpy as np

    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], 0)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])


def _rng_hash(state):
    return {
        name: hashlib.sha256(
            bytes(value.tolist()) if torch.is_tensor(value) else pickle.dumps(value, protocol=4)
        ).hexdigest()
        for name, value in state.items()
    }


def checkpoint_component_test(owner, x, grad_output=None):
    """Diagnostic A/A/B on an ACTUAL original checkpointed Windowattn_block.

    The caller supplies the real source-derived owner and real-size input;
    there is no synthetic save/recompute anchor and no replacement checkpoint.
    Only the shifted attention inside this owner is patched. All trainable
    parameter VJPs plus the input VJP are checked, then the patch/RNG/CPU-thread
    setting are restored. A full-model optimizer update and ordinary timing of
    the COMPLETE new composite (including any retained original RoPE) still
    remain mandatory. This exact component screen is not a scientific bound.
    """
    assert type(owner).__name__ == "checkpoint_wrapper"
    assert _sha(inspect.getsourcefile(type(owner))) == CHECKPOINT_SHA
    assert type(owner.module).__name__ == "Windowattn_block"
    assert not owner.module.save_attn, "Use the actual source's tensor-output owner"
    assert x.device.type == "cuda" and x.dtype == torch.float32 and x.ndim == 4
    assert x.shape[0] == 1 and owner.training
    assert owner.module.attn.shift_size[-1] > 0, "A real shifted block is required"
    for module in owner.modules():
        if isinstance(module, torch.nn.Dropout):
            assert module.p == 0, "The observed source contract has zero dropout"
    original_identity = _identity(owner)
    parameters = [
        (name, parameter) for name, parameter in owner.named_parameters() if parameter.requires_grad
    ]
    assert parameters
    if grad_output is None:
        row = torch.arange(x.shape[-1], dtype=torch.int32, device=x.device)
        grad_output = (row.remainder(23).to(torch.float32) - 11.0).view(1, 1, 1, -1).expand_as(x)
    assert grad_output.shape == x.shape and grad_output.dtype == x.dtype
    rng = _rng_snapshot()
    threads = torch.get_num_threads()
    calls = [0]
    handle = owner.module.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
    installed = False

    def execute():
        calls[0] = 0
        leaf = x.detach().requires_grad_(True)
        output = owner(leaf)
        assert torch.is_tensor(output)
        gradients = torch.autograd.grad(
            output,
            (leaf,) + tuple(p for _, p in parameters),
            grad_outputs=grad_output,
            allow_unused=True,
        )
        assert calls[0] >= 2, "The actual non-reentrant checkpoint did not recompute"
        # Diagnostic CPU copies are outside ANY ordinary performance process.
        return (
            output.detach().cpu(),
            tuple(None if g is None else g.detach().cpu() for g in gradients),
            calls[0],
        )

    def compare(left, right):
        output = _equal(left[0], right[0], finite_required=True)
        gradients = []
        for name, a, b in zip(
            ("<input>",) + tuple(n for n, _ in parameters), left[1], right[1], strict=False
        ):
            assert (a is None) == (b is None), "Unused gradient pattern changed: " + name
            gradients.append(
                {
                    "name": name,
                    "both_unused": a is None,
                    "comparison": None if a is None else _equal(a, b, finite_required=True),
                }
            )
        return {"forward": output, "input_and_all_parameter_vjps": gradients}

    try:
        torch.set_num_threads(4)  # Only this diagnostic; never normal timing.
        reference1 = execute()
        assert _rng_hash(_rng_snapshot()) == _rng_hash(rng)
        reference2 = execute()
        assert _rng_hash(_rng_snapshot()) == _rng_hash(rng)
        installation = install(owner.module, keep_original_prefix=None)
        installed = True
        candidate = execute()
        assert _rng_hash(_rng_snapshot()) == _rng_hash(rng)
        report = {
            "status": "passed_exact_checkpoint_component_only",
            "checkpoint_source_sha256": CHECKPOINT_SHA,
            "input_shape": list(x.shape),
            "input_stride": list(x.stride()),
            "upstream_stride": list(grad_output.stride()),
            "actual_owner_forward_entries_A1_A2_B": [reference1[2], reference2[2], candidate[2]],
            "AA": compare(reference1, reference2),
            "AB": compare(reference1, candidate),
            "installation": installation,
            "cache_after": cache_report(owner.module),
            "rng_before": _rng_hash(rng),
            "rng_after": _rng_hash(_rng_snapshot()),
            "complete_composite_update_FG_and_performance_still_pending": True,
            "qualified_for_deployment": False,
        }
        assert report["cache_after"]["cold_materializations"] > 0
        return report
    finally:
        if installed:
            uninstall(owner.module)
        handle.remove()
        _rng_restore(rng)
        torch.set_num_threads(threads)
        assert _identity(owner) == original_identity
