"""Static shape-only masks, except a useful original FG representative layer."""

import collections

HITS = collections.Counter()


def install(model):
    import torch
    import utils.Attention as m

    prior = m.SD_attn.create_mask
    for name, mod in model.named_modules():
        if type(mod).__name__ == "SD_attn":
            mod._keep_fg_mask = name.startswith("enc.enc_list.0.layers.0.")

    def create(self, x):
        if self.training or torch.is_grad_enabled() or getattr(self, "_keep_fg_mask", False):
            return prior(self, x)
        key = (
            tuple(x.shape[:3]),
            x.dtype,
            x.device,
            tuple(self.window_size),
            tuple(self.shift_size),
            tuple(self.dilated_size),
        )
        if getattr(self, "_metax_mask_key", None) != key:
            self._metax_mask = prior(self, x).to(x)
            self._metax_mask_key = key
            HITS["created"] += 1
        if not torch.compiler.is_compiling():
            HITS["reuse"] += 1
        return self._metax_mask

    m.SD_attn.create_mask = create
