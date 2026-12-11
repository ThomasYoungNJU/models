"""Experimental shape-selective FP32 vendor attention, honest native attribution."""

import collections
import inspect
import pathlib
import sys
import textwrap

# Set by the Ascend session before generating the specialized function.
GENERATED_DIR: pathlib.Path | None = None
HITS = collections.Counter()
LOCAL32 = False
LOCAL_DIMS = {32}
CACHE_MASK = False
MASK_HITS = collections.Counter()


def mask_for(module, x):
    eligible = LOCAL32 and module.dim // module.num_heads in LOCAL_DIMS
    if not CACHE_MASK or not eligible:
        return module.create_mask(x).to(x)
    key = (tuple(x.shape), str(x.device), str(x.dtype))
    if not hasattr(module, "_inference_bool_masks"):
        module._inference_bool_masks = {}
    if key not in module._inference_bool_masks:
        module._inference_bool_masks[key] = module.create_mask(x).ne(0)
    MASK_HITS[key] += 1
    return module._inference_bool_masks[key]


def install(model):
    import torch_npu
    import utils.Attention as module
    from utils.Blocks import Windowattn_block

    for _name, m in model.named_modules():
        if isinstance(m, Windowattn_block):
            assert not m.save_attn, "Cannot omit an observed attention-map output"
    original = module.SD_attn.forward
    source = textwrap.dedent(inspect.getsource(original))
    lo = source.index("    attn = (q @ k.transpose(-2, -1))")
    end = "    attn_windows = (attn @ v).transpose(1, 2).reshape(B_, N, C)"
    hi = source.index(end, lo) + len(end)
    old = source[lo:hi]
    replacement = """    if N > 4096 or (_fa_module.LOCAL32 and C // self.num_heads in _fa_module.LOCAL_DIMS):
        assert not self.training and q.dtype == k.dtype == v.dtype == torch.float32
        assert not torch.is_autocast_enabled('npu')
        _mask = None if mask is None else (mask if mask.dtype == torch.bool else mask.ne(0)).unsqueeze(1)
        _result = _fa_torch_npu.npu_fusion_attention(q, k, v, head_num=self.num_heads, input_layout='BNSD', atten_mask=_mask, scale=1.0, keep_prob=1.0, sparse_mode=0)[0]
        assert _result.dtype == torch.float32
        attn_windows = _result.transpose(1, 2).reshape(B_, N, C)
        # Every parent save_attn is False; skip only this unobserved reduction.
        save_attn = None
        _fa_module.HITS[(B_,self.num_heads,N,C//self.num_heads,mask is not None)] += 1
    else:
""" + textwrap.indent(old, "    ")
    source = source[:lo] + replacement + source[hi:]
    source = source.replace(
        "mask = self.create_mask(x).to(x)", "mask = _fa_module.mask_for(self,x)"
    )
    source = source.replace("def forward(", "def shape_selected_forward(", 1)
    module.__dict__.update(_fa_torch_npu=torch_npu, _fa_module=sys.modules[__name__])
    path = pathlib.Path(GENERATED_DIR) / "executed_attention.py"
    path.write_text(source)
    exec(compile(source, str(path), "exec"), module.__dict__)
    module.SD_attn.forward = module.shape_selected_forward
    return {
        "scope": "native vendor FP32 FA: global first, optionally head_dim32 local; remaining real FG softmax/mean path retained",
        "original": original,
    }
