"""Training-only static work elimination, reversible and parent-context guarded.

The original surface encoder remains intact. A directly called or observed
attention retains the original complete return, including its attention mean.
No optimizer, checkpoint wrapper, RNG, installed package or precision changes.
"""

import collections
import contextvars
import hashlib
import inspect
import textwrap
import types
from pathlib import Path

CONTEXT = contextvars.ContextVar("hcu_training_static_parent", default=None)
BLOCK_SHA = "ea07d645af4f8701c8f230479fba8fade97cb086218858ad977a54c09ac6e8ae"


def flat_add(a, b):
    """Same FP32 FG add and ordinary view VJP; unsupported layout falls back."""
    if a.shape != b.shape or not a.is_contiguous() or not b.is_contiguous():
        return a + b
    return (a.view(-1) + b.view(-1)).view_as(a)


def install(
    trainer,
    validate_masks=False,
    window_layout=False,
    dense_mask=False,
    flatten_residual=False,
    blas=False,
):
    import torch

    from . import rope as rope

    model = trainer.model["lgunet_all"]
    before = rope._identity(model)
    parents = {id(child): parent for parent in model.modules() for child in parent.children()}
    originals = []
    cache = {}
    shared = {}
    hits = collections.Counter()
    moved = []
    metadata = {
        "candidate": "HCU_training_parent_context_unused_mean_static_mask_v1",
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "hits": hits,
        "changed": [],
        "retain_original_prefix": "enc.enc_list.0.",
        "validation_only_mask_recomputation": validate_masks,
        "immutable_mask_bytes": 0,
        "window_layout": window_layout,
        "dense_mask": dense_mask,
        "flatten_residual": flatten_residual,
        "private_F32_blas": blas,
        "eval_unchanged": True,
        "RNG_calls_added": 0,
        "FP32": True,
        "AMP": False,
        "checkpoint_unchanged": True,
    }

    def set_attr(module, name, value):
        originals.append((module, name, module.__dict__.get(name), name in module.__dict__))
        setattr(module, name, value)

    def valid(attention, block, x):
        return (
            CONTEXT.get() == (id(block), id(attention))
            and attention.training
            and torch.is_grad_enabled()
            and not block.save_attn
            and x.device == next(model.parameters()).device
            and x.dtype == torch.float32
            and not rope._has_observers(block)
        )

    def mean(attention, value):
        # Reached only in the guarded original parent, which returns x alone.
        hits["unused_mean_omitted"] += 1
        return None

    if dense_mask:
        from . import mask

        dense = mask.DenseMaskCache(add_layout="flat1d")

        def mask_add(attention, scores, mask, height, width):
            value = dense.add(attention, scores, mask, height, width)
            metadata["dense_mask_report"] = dense.report()
            return value

    def block_wrapper(prior, block, attention):
        if flatten_residual:
            source = textwrap.dedent(inspect.getsource(type(block).forward))
            changes = (
                (
                    "x = shortcut + self.drop_path(x)",
                    "x = _hcu_residual(self, shortcut, self.drop_path(x))",
                ),
                (
                    "x = x + self.drop_path(self.mlp(self.norm2(x)))",
                    "x = _hcu_residual(self, x, self.drop_path(self.mlp(self.norm2(x))))",
                ),
            )
            for old, new in changes:
                assert source.count(old) == 1
                source = source.replace(old, new, 1)

            def residual(owner, a, b):
                if not owner.training or not torch.is_grad_enabled() or rope._has_observers(owner):
                    return a + b
                hits["flat_residual_add"] += 1
                return flat_add(a, b)

            namespace = dict(type(block).forward.__globals__, _hcu_residual=residual)
            exec(compile(source, __file__ + "::<residual_views>", "exec"), namespace)
            prior = types.MethodType(namespace["forward"], block)

        def forward(self, *a, **kw):
            token = CONTEXT.set((id(block), id(attention)))
            try:
                return prior(*a, **kw)
            finally:
                CONTEXT.reset(token)

        return types.MethodType(forward, block)

    def attention_wrapper(prior, original, core, attention, block):
        def forward(self, x):
            if not valid(attention, block, x):
                hits["original_or_existing_fused_fallback"] += 1
                return original(x) if rope._has_observers(block) else prior(x)
            rope._runtime_contract(x.device)
            return core(self, x)

        return types.MethodType(forward, attention)

    def mask_wrapper(prior, attention, block, name):
        def create_mask(self, x):
            if not valid(attention, block, x):
                return prior(x)
            key = (
                tuple(x.shape[1:3]),
                str(x.device),
                str(x.dtype),
                tuple(self.window_size),
                tuple(self.total_window_size),
                tuple(self.shift_size),
                tuple(self.dilated_size),
            )
            local = cache[id(self)]
            if key not in local:
                if len(local) >= 4:
                    return prior(x)
                if key in shared:
                    value = shared[key]
                else:
                    with torch.no_grad():
                        value = prior(x)
                    assert (
                        not value.requires_grad
                        and value.dtype == torch.float32
                        and value.device == x.device
                    )
                    size = value.numel() * value.element_size()
                    if metadata["immutable_mask_bytes"] + size > 512 * 1024 * 1024:
                        return value
                    shared[key] = value
                    metadata["immutable_mask_bytes"] += size
                local[key] = value
                hits["mask_cache_miss"] += 1
            else:
                hits["mask_cache_hit"] += 1
            if validate_masks:
                with torch.no_grad():
                    fresh = prior(x)
                assert torch.equal(local[key], fresh), (
                    "Static mask differs from original constructor"
                )
                hits["mask_component_exact_checks"] += 1
            return local[key]

        return types.MethodType(create_mask, attention)

    try:
        for name, attention in model.named_modules():
            if type(attention).__name__ != "SD_attn" or name.startswith("enc.enc_list.0."):
                continue
            block = parents[id(attention)]
            assert type(block).__name__ == "Windowattn_block" and block.attn is attention
            path = Path(inspect.getfile(type(block)))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == BLOCK_SHA
            assert not block.save_attn and hasattr(attention, rope._ORIGINAL)
            original = getattr(attention, rope._ORIGINAL)
            source = textwrap.dedent(inspect.getsource(original.__func__))
            expressions = (
                "q, k, v = qkv.unbind(0)",
                "q = self.position_enc(q.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
                "k = self.position_enc(k.reshape(-1, *self.window_size, C // self.num_heads)).reshape(B_, self.num_heads, -1, C // self.num_heads)",
                "q = q * self.scale.to(q)",
            )
            assert all(source.count(e) == 1 for e in expressions)
            source = source.replace(expressions[0], "q, k, v = _hcu_rope(self, qkv)", 1)
            for expression in expressions[1:]:
                source = source.replace(expression, "", 1)
            assert source.count("save_attn = attn.mean(dim=-3)") == 1
            source = source.replace(
                "save_attn = attn.mean(dim=-3)", "save_attn = _hcu_unused_mean(self, attn)", 1
            )
            namespace = dict(
                original.__func__.__globals__, _hcu_rope=rope.run, _hcu_unused_mean=mean
            )
            if dense_mask:
                expression = "attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)"
                assert source.count(expression) == 1
                source = source.replace(
                    expression,
                    "attn = _hcu_mask_add(self, attn.view(B_ // nW, nW, self.num_heads, N, N), mask, H, W)",
                    1,
                )
                namespace["_hcu_mask_add"] = mask_add
            if window_layout:
                from . import window

                start = source.index("    if self.shift_size[-1] > 0:")
                marker = "    B_, N, C = x_windows.shape"
                end = source.index(marker, start) + len(marker)
                source = (
                    source[:start]
                    + (
                        "    x_windows = _hcu_window_pack(x, self)\n"
                        "    B = x_windows.shape[0] // (self.dilated_size[0] * self.dilated_size[1])\n"
                        "    B_, N, C = x_windows.shape"
                    )
                    + source[end:]
                )
                start = source.index(
                    "    attn_windows = (attn @ v).transpose(1, 2).reshape(B_, N, C)"
                )
                end = source.index("    x = self.proj(x)", start)
                source = (
                    source[:start]
                    + ("    product = attn @ v\n    x = _hcu_window_unpack(product, x, self)\n\n")
                    + source[end:]
                )
                namespace.update(_hcu_window_pack=window.pack, _hcu_window_unpack=window.unpack)
            if blas:
                from . import fp32_bmm

                expression = "attn = (q @ k.transpose(-2, -1))"
                assert source.count(expression) == 1
                source = source.replace(expression, "attn = _hcu_bmm(q, k.transpose(-2, -1))", 1)
                expression = "product = attn @ v"
                assert source.count(expression) == 1
                source = source.replace(expression, "product = _hcu_bmm(attn, v)", 1)
                namespace["_hcu_bmm"] = fp32_bmm.attention_matmul
            exec(compile(source, __file__ + "::<training_attention>", "exec"), namespace)
            core = namespace[original.__name__]
            cache[id(attention)] = {}
            prior = attention.forward
            set_attr(block, "forward", block_wrapper(block.forward, block, attention))
            set_attr(
                attention, "forward", attention_wrapper(prior, original, core, attention, block)
            )
            set_attr(
                attention,
                "create_mask",
                mask_wrapper(attention.create_mask, attention, block, name),
            )
            for attribute in ("sin1", "cos1", "sin2", "cos2"):
                owner = attention.position_enc
                value = getattr(owner, attribute)
                assert value.dtype == torch.float32 and not value.requires_grad
                moved.append((owner, attribute, value))
                setattr(owner, attribute, value.to(device=next(model.parameters()).device))
            value = attention.scale
            moved.append((attention, "scale", value))
            attention.scale = value.to(device=next(model.parameters()).device)
            metadata["changed"].append(
                {"name": name, "generated_sha256": hashlib.sha256(source.encode()).hexdigest()}
            )
        assert metadata["changed"] and rope._identity(model) == before
    except BaseException:
        for owner, name, old in reversed(moved):
            setattr(owner, name, old)
        for owner, name, old, existed in reversed(originals):
            if existed:
                setattr(owner, name, old)
            else:
                delattr(owner, name)
        raise

    def restore():
        if dense_mask:
            dense.clear()
        for owner, name, old in reversed(moved):
            setattr(owner, name, old)
        for owner, name, old, existed in reversed(originals):
            if existed:
                setattr(owner, name, old)
            else:
                delattr(owner, name)
        assert rope._identity(model) == before

    return metadata, restore
