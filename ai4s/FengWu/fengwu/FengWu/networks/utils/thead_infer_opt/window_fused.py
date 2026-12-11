"""Private exact indexing kernels: combine rolls and both window permutations."""

import collections

import torch
import triton
import triton.language as tl

HITS = collections.Counter()
CHECKS = []
MASK_FUSION = False
PACK_VALUE = False
SKIP_UNUSED_MEAN = False
FUSE_SCALE = False


@triton.jit
def pack_kernel(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    c = i % C
    t = (i // C) % (WH * WW)
    b = i // (C * WH * WW)
    dy = (b % (DH * DW)) // DW
    dx = b % DW
    tile = b // (DH * DW)
    h = ((tile // (W // (WW * DW))) * WH * DH + (t // WW) * DH + dy + SH) % H
    w = ((tile % (W // (WW * DW))) * WW * DW + (t % WW) * DW + dx + SW) % W
    v = tl.load(X + h * S0 + w * S1 + c * S2, ok, other=0)
    tl.store(Y + i, v, ok)


@triton.jit
def unpack_kernel(
    X,
    Y,
    H: tl.constexpr,
    W: tl.constexpr,
    C: tl.constexpr,
    WH: tl.constexpr,
    WW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    NH: tl.constexpr,
    SRC_N: tl.constexpr,
    SRC_D: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    c = i % C
    h = ((i // (C * W)) + H - SH) % H
    w = ((i // C) % W + W - SW) % W
    th = h // (WH * DH)
    tw = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    b = (th * (W // (WW * DW)) + tw) * DH * DW + (rh % DH) * DW + rw % DW
    t = (rh // DH) * WW + rw // DW
    d: tl.constexpr = C // NH
    src = ((b * NH + c // d) * SRC_N + t) * SRC_D + c % d
    v = tl.load(X + src, ok, other=0)
    tl.store(Y + i, v, ok)


def pack(x, mod):
    _, h, w, c = x.shape
    wh, ww = mod.window_size
    dh, dw = mod.dilated_size
    sh, sw = mod.shift_size[:2]
    y = torch.empty((h * w // (wh * ww), wh * ww, c), device=x.device, dtype=x.dtype)
    pack_kernel[(triton.cdiv(x.numel(), 1024),)](
        x, y, h, w, c, wh, ww, dh, dw, sh, sw, *x.stride()[1:], 1024, num_warps=4
    )
    return y


def unpack(prod, x, mod):
    _, h, w, c = x.shape
    wh, ww = mod.window_size
    dh, dw = mod.dilated_size
    sh, sw = mod.shift_size[:2]
    assert prod.is_contiguous()
    y = torch.empty((1, h, w, c), device=x.device, dtype=x.dtype)
    unpack_kernel[(triton.cdiv(y.numel(), 1024),)](
        prod,
        y,
        h,
        w,
        c,
        wh,
        ww,
        dh,
        dw,
        sh,
        sw,
        mod.num_heads,
        prod.shape[2],
        prod.shape[3],
        1024,
        num_warps=4,
    )
    return y


def install(model):
    import utils.Attention as m

    from . import rope_pair

    prior = m.SD_attn.forward
    for name, mod in model.named_modules():
        if type(mod).__name__ == "SD_attn":
            mod._keep_original_window = name.startswith("enc.enc_list.0.")

    def forward(self, x):
        if (
            self.training
            or torch.is_grad_enabled()
            or self._keep_original_window
            or len(self.window_size) != 2
            or x.shape[0] != 1
        ):
            return prior(self, x)
        mask = (
            None
            if self.shift_size[-1] == 0 or self.total_window_size[-1] == x.shape[2]
            else self.create_mask(x).to(x)
        )
        windows = pack(x, self)
        b, n, c = windows.shape
        qkv = (
            self.qkv(windows)
            .reshape(b, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k = rope_pair.run(self.position_enc, qkv, self.scale.to(qkv) if FUSE_SCALE else None)
        v = rope_pair.pack_value(qkv) if PACK_VALUE else qkv[2]
        if not FUSE_SCALE:
            q = q * self.scale.to(q)
        attn = q @ k.transpose(-2, -1)
        if MASK_FUSION and mask is not None and n == 72:
            from . import masked_softmax

            attn = masked_softmax.run(attn, mask)
        elif mask is not None:
            nw = mask.shape[0]
            attn = (
                attn.view(b // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            ).view(-1, self.num_heads, n, n)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        save_attn = None if SKIP_UNUSED_MEAN else attn.mean(dim=-3)
        prod = attn @ v
        out = unpack(prod, x, self)
        out = self.proj_drop(self.proj(out))
        key = (tuple(x.shape), tuple(self.dilated_size), tuple(self.shift_size))
        if not torch.compiler.is_compiling() and key not in HITS:
            with torch.inference_mode():
                ref, rm = prior(self, x)
            a = ref.cpu().numpy().astype("float64")
            b1 = out.cpu().numpy().astype("float64")
            import numpy as np

            rr = float(np.sqrt(np.square(a - b1).sum() / max(np.square(a).sum(), 1e-300)))
            CHECKS.append(
                dict(key=key, bit_equal=bool(np.array_equal(a, b1)), rrmse=rr)  # noqa: C408
            )
            assert rr < (1e-4 if MASK_FUSION else 1e-6), CHECKS[-1]
        if not torch.compiler.is_compiling():
            HITS[key] += 1
        return out, save_attn

    m.SD_attn.forward = forward
