"""Two-worker inference-only scheduling of mathematically independent heads.

This changes scheduling, not branch order in concatenated outputs or any
arithmetic. Every dependency and allocator lifetime is explicitly connected
to the caller stream. No training, graph capture, or global thread setting.
"""

import concurrent.futures
import threading
import types

import torch

POOL = None
LOCAL = threading.local()
CALLS = {"encoder": 0, "decoder": 0}


def record(value, stream):
    if isinstance(value, torch.Tensor):
        value.record_stream(stream)
    elif isinstance(value, list | tuple):
        for item in value:
            record(item, stream)


def execute(fn, inputs, caller):
    torch.cuda.set_device(0)
    if not hasattr(LOCAL, "stream"):
        LOCAL.stream = torch.cuda.Stream(device=0)
    stream = LOCAL.stream
    with torch.inference_mode(), torch.cuda.stream(stream):
        stream.wait_stream(caller)
        record(inputs, stream)
        result = fn(*inputs)
    return result, stream


def join(futures, caller):
    values = []
    for future in futures:
        value, stream = future.result()
        caller.wait_stream(stream)
        record(value, caller)
        values.append(value)
    return values


def close():
    global POOL
    if POOL is not None:
        POOL.shutdown(wait=True, cancel_futures=True)
        POOL = None


def install(model, workers=2):
    global POOL
    assert POOL is None and not model.training and workers in (2, 3)
    enc, dec = model.enc, model.dec
    assert type(enc).__name__ == "Enc_net" and type(dec).__name__ == "Dec_net"
    assert enc.inp_length == 2 and len(enc.enc_list) == len(dec.dec_list) == 6
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in (enc, dec))
    POOL = concurrent.futures.ThreadPoolExecutor(
        max_workers=workers, thread_name_prefix="hcu-owned-branch"
    )
    old_enc = enc.forward
    old_dec = dec.forward

    def encoder(self, x):
        if self.training or torch.is_grad_enabled() or x.shape[0] != 1:
            return old_enc(x)
        caller = torch.cuda.current_stream()
        parts = torch.split(x, self.inchans_list, dim=1)

        def branch(i, a, b):
            return self.enc_list[i](torch.cat((a, b), dim=1))

        futures = [
            POOL.submit(
                execute,
                lambda a, b, i=i: branch(i, a, b),
                (parts[i], parts[len(self.inchans_list) // 2 + i]),
                caller,
            )
            for i in range(6)
        ]
        values = join(futures, caller)
        CALLS["encoder"] += 1
        return self.proj(torch.cat([value[0] for value in values], dim=-1)), [
            value[1] for value in values
        ]

    def decoder(self, x, downsample_list):
        if self.training or torch.is_grad_enabled() or x.shape[0] != 1:
            return old_dec(x, downsample_list)
        projected = self.proj(x)
        parts = torch.split(projected, self.embed_dim * 2 ** (len(self.depths) - 1), dim=-1)
        caller = torch.cuda.current_stream()

        def branch(i, part, skip):
            return self.final_proj_list[i](self.dec_list[i](part, skip).permute(0, 3, 1, 2))

        futures = [
            POOL.submit(
                execute,
                lambda part, skip, i=i: branch(i, part, skip),
                (parts[i], downsample_list[i]),
                caller,
            )
            for i in range(6)
        ]
        values = join(futures, caller)
        CALLS["decoder"] += 1
        means = torch.cat([value[:, : value.shape[1] // 2] for value in values], dim=1)
        stds = torch.cat([value[:, value.shape[1] // 2 :] for value in values], dim=1)
        return torch.cat((means, stds), dim=1)

    enc.forward = types.MethodType(encoder, enc)
    dec.forward = types.MethodType(decoder, dec)
    return {
        "workers": workers,
        "streams_per_worker": 1,
        "scope": "Only independent six encoder/six decoder heads; unchanged math/FP32/branch order",
        "explicit_stream_dependencies": True,
        "allocator_lifetimes_recorded": True,
        "ordinary_complete_step_timing": True,
    }


# Also close on an exceptional Python exit; normal lifecycle closes explicitly.
import atexit

atexit.register(close)
