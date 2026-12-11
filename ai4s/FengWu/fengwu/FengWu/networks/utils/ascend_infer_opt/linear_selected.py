"""Honest selective native paths; never called FlagGems coverage themselves."""

import collections

import torch
import torch_npu

HITS = collections.Counter()
CONTRACTS = {
    (259200, 288, 96),
    (259200, 384, 96),
    (259200, 96, 384),
    (16200, 1152, 384),
    (16200, 1536, 384),
    (16200, 4608, 1152),
    (16200, 1152, 4608),
}


def install():
    original = torch.nn.Linear.forward

    def forward(self, x):
        key = (x.numel() // self.in_features, self.out_features, self.in_features)
        if (
            self.training
            or x.requires_grad
            or x.device.type != "npu"
            or x.dtype != torch.float32
            or key not in CONTRACTS
        ):
            return original(self, x)
        assert self.weight.dtype == torch.float32
        out = torch_npu.npu_linear(x.reshape(-1, self.in_features), self.weight, self.bias)
        HITS[key] += 1
        return out.reshape(*x.shape[:-1], self.out_features)

    torch.nn.Linear.forward = forward
    return original
