"""Qualified HCU constant-mask layout: same original FG add and view VJP."""

import collections

import torch

DEFAULT_LIMIT_BYTES = 512 * 1024 * 1024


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
