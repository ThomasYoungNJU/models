"""Single exact gather for all decoder mean/std outputs, no FP arithmetic."""

import collections
import types

import torch
import triton
import triton.language as tl

CHECKER = None
HITS = collections.Counter()


@triton.jit
def gather(A, B, C, D, E, F, Y, HW: tl.constexpr, SIZE: tl.constexpr, T: tl.constexpr):
    i = tl.program_id(0) * T + tl.arange(0, T)
    ok = i < SIZE
    channel = i // HW
    pixel = i % HW
    half = channel // 69
    c = channel % 69
    a = c < 4
    b = (c >= 4) & (c < 17)
    cc = (c >= 17) & (c < 30)
    d = (c >= 30) & (c < 43)
    e = (c >= 43) & (c < 56)
    f = c >= 56
    av = tl.load(A + (c + half * 4) * HW + pixel, ok & a, other=0)
    bv = tl.load(B + (c - 4 + half * 13) * HW + pixel, ok & b, other=0)
    cv = tl.load(C + (c - 17 + half * 13) * HW + pixel, ok & cc, other=0)
    dv = tl.load(D + (c - 30 + half * 13) * HW + pixel, ok & d, other=0)
    ev = tl.load(E + (c - 43 + half * 13) * HW + pixel, ok & e, other=0)
    fv = tl.load(F + (c - 56 + half * 13) * HW + pixel, ok & f, other=0)
    value = tl.where(a, av, tl.where(b, bv, tl.where(cc, cv, tl.where(d, dv, tl.where(e, ev, fv)))))
    tl.store(Y + i, value, ok)


def run(parts):
    assert len(parts) == 6
    h, w = parts[0].shape[-2:]
    assert all(
        tuple(x.shape) == (1, c, h, w)
        and x.is_contiguous()
        and x.dtype == torch.float32
        and x.device.type == "musa"
        for x, c in zip(parts, (8, 26, 26, 26, 26, 26), strict=False)
    )
    out = torch.empty((1, 138, h, w), device=parts[0].device, dtype=parts[0].dtype)
    gather[(triton.cdiv(out.numel(), 2048),)](*parts, out, h * w, out.numel(), 2048, num_warps=4)
    HITS["gather"] += 1
    return out


def install(model):
    m = model.dec
    assert type(m).__name__ == "Dec_net" and tuple(m.outchans_list) == (8, 26, 26, 26, 26, 26)
    assert not m._forward_hooks and not m._forward_pre_hooks
    prior = m.forward

    def forward(self, x, downsample_list):
        if (
            self.training
            or torch.is_grad_enabled()
            or x.device.type != "musa"
            or x.dtype != torch.float32
            or x.shape[0] != 1
            or self._forward_hooks
            or self._forward_pre_hooks
        ):
            return prior(x, downsample_list)
        data_proj = self.proj(x)
        parts = torch.split(data_proj, self.embed_dim * 2 ** (len(self.depths) - 1), dim=-1)
        outputs = []
        for i in range(len(self.outchans_list)):
            y = self.dec_list[i](parts[i], downsample_list[i]).permute(0, 3, 1, 2)
            outputs.append(self.final_proj_list[i](y))
        if CHECKER is not None:

            def reference():
                means = torch.cat([y[:, : y.shape[1] // 2] for y in outputs], dim=1)
                stds = torch.cat([y[:, y.shape[1] // 2 :] for y in outputs], dim=1)
                return torch.cat((means, stds), dim=1)

            CHECKER.check(
                ("head_gather", tuple(outputs[0].shape)), reference, lambda: run(outputs), 0.0
            )
        return run(outputs)

    m.forward = types.MethodType(forward, m)
    return {
        "strategy": "exact six-convolution outputs gather directly into original138-channel mean/std order; original convs and all outputs retained",
        "FlagGems_credit": False,
    }
