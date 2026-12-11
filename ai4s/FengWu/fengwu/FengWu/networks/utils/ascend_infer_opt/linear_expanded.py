"""Data-driven native subset, transparent attribution; other real GEMMs remain FG."""

import collections

import torch
import torch_npu

HITS = collections.Counter()
ACTIVE = False
EXTRA = set()


def install():
    original = torch.nn.Linear.forward

    def forward(self, x):
        key = (x.numel() // self.in_features, self.out_features, self.in_features)
        if (
            not ACTIVE
            or self.training
            or x.requires_grad
            or x.device.type != "npu"
            or x.dtype != torch.float32
            or self.bias is None
            or key not in EXTRA
        ):
            return original(self, x)
        out = torch_npu.npu_linear(x.reshape(-1, self.in_features), self.weight, self.bias)
        HITS[key] += 1
        return out.reshape(*x.shape[:-1], self.out_features)

    torch.nn.Linear.forward = forward
    return original
