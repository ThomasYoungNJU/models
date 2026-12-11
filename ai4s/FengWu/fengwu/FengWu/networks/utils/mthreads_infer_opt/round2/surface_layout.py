"""Exact indexing for five surface blocks, original arithmetic/strided V."""

import collections
import types

import torch
import triton
import triton.language as tl

HITS = collections.Counter()


@triton.jit
def mask_add_kernel(
    A,
    M,
    Y,
    SIZE: tl.constexpr,
    N: tl.constexpr,
    HEADS: tl.constexpr,
    NW: tl.constexpr,
    T: tl.constexpr,
):
    i = tl.program_id(0) * T + tl.arange(0, T)
    valid = i < SIZE
    mi = (i // (HEADS * N * N) % NW) * N * N + i % (N * N)
    a = tl.load(A + i, valid, other=0)
    m = tl.load(M + mi, valid, other=0)
    tl.store(Y + i, a + m, valid)


def mask_add(a, mask):
    assert a.is_contiguous() and mask.is_contiguous() and a.dtype == mask.dtype == torch.float32
    b, h, n, k = a.shape
    assert n == k == 72 and b % mask.shape[0] == 0 and tuple(mask.shape[1:]) == (n, n)
    y = torch.empty_like(a)
    mask_add_kernel[(triton.cdiv(a.numel(), 2048),)](
        a, mask, y, a.numel(), n, h, mask.shape[0], 2048, num_warps=4, enable_fp_fusion=False
    )
    HITS["mask_add"] += 1
    return y


def install(model):
    from utils.mthreads_infer_opt import rope_pair, window_fused

    changed = []
    retained = []
    for name, m in model.named_modules():
        if type(m).__name__ != "SD_attn" or not name.startswith("enc.enc_list.0."):
            continue
        # Preserve a real shifted block, mask generation, roll, FG mean and Softmax.
        keep = name.endswith("layers.2.blocks.1.attn")
        m._keep_fg_mask = keep
        if keep:
            retained.append(name)
            continue
        previous = m.forward

        def forward(self, x, prior=previous):
            if (
                self.training
                or torch.is_grad_enabled()
                or x.device.type != "musa"
                or x.dtype != torch.float32
                or x.shape[0] != 1
                or self._forward_hooks
                or self._forward_pre_hooks
            ):
                return prior(x)
            mask = (
                None
                if self.shift_size[-1] == 0 or self.total_window_size[-1] == x.shape[2]
                else self.create_mask(x).to(x)
            )
            windows = window_fused.pack(x, self)
            b, n, c = windows.shape
            qkv = (
                self.qkv(windows)
                .reshape(b, n, 3, self.num_heads, c // self.num_heads)
                .permute(2, 0, 3, 1, 4)
            )
            q, k = rope_pair.run(self.position_enc, qkv)
            v = qkv[2]
            q = q * self.scale.to(q)
            attn = q @ k.transpose(-2, -1)
            if mask is not None:
                attn = mask_add(attn, mask)
            attn = self.attn_drop(self.softmax(attn))
            mean = attn.mean(dim=-3)
            prod = attn @ v
            # Same strided V and native matmul as reference; only the final permutation
            # is combined, with no arithmetic in the private unpack kernel.
            out = window_fused.unpack(prod, x, self)
            out = self.proj_drop(self.proj(out))
            HITS["surface"] += 1
            return out, mean

        m._surface_prior = previous
        m.forward = types.MethodType(forward, m)
        changed.append(name)
    assert len(changed) == 5 and len(retained) == 1
    return {
        "strategy": "exact surface window pack/unpack + exact broadcast mask add; original Softmax, mean, strided V and native matmul",
        "modules": changed,
        "retained_original": retained,
        "FlagGems_credit": False,
    }
