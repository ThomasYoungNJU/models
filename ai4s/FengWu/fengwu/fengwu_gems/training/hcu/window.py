"""Qualified HCU training exact-index windows and inverse first-order VJPs."""
import hashlib

import inspect

import pathlib

import pickle

import random

import textwrap

import types

import torch

from torch.autograd.function import once_differentiable

import triton

import triton.language as tl

CHECKPOINT_SHA = "fedde22c5fba7f461314920a7a880b5bd33767d240e61fe35a7daca3fbc6f309"

@triton.jit
def _pack(X, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
          WH: tl.constexpr, WW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
          SH: tl.constexpr, SW: tl.constexpr,
          S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    channel = i % C
    token = (i // C) % (WH * WW)
    window = i // (C * WH * WW)
    dy = (window % (DH * DW)) // DW
    dx = window % DW
    tile = window // (DH * DW)
    h = ((tile // (W // (WW * DW))) * WH * DH + (token // WW) * DH + dy + SH) % H
    w = ((tile % (W // (WW * DW))) * WW * DW + (token % WW) * DW + dx + SW) % W
    value = tl.load(X + h * S0 + w * S1 + channel * S2, ok, other=0)
    tl.store(Y + i, value, ok)

@triton.jit
def _pack_vjp(G, DX, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
              WH: tl.constexpr, WW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
              SH: tl.constexpr, SW: tl.constexpr,
              S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    channel = i % C
    h = ((i // (C * W)) + H - SH) % H
    w = ((i // C) % W + W - SW) % W
    tile_h = h // (WH * DH)
    tile_w = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    window = (tile_h * (W // (WW * DW)) + tile_w) * DH * DW + (rh % DH) * DW + rw % DW
    token = (rh // DH) * WW + rw // DW
    value = tl.load(G + window * S0 + token * S1 + channel * S2, ok, other=0)
    tl.store(DX + i, value, ok)

@triton.jit
def _unpack(X, Y, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
            WH: tl.constexpr, WW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
            SH: tl.constexpr, SW: tl.constexpr, NH: tl.constexpr,
            S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
            S3: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    channel = i % C
    h = ((i // (C * W)) + H - SH) % H
    w = ((i // C) % W + W - SW) % W
    tile_h = h // (WH * DH)
    tile_w = w // (WW * DW)
    rh = h % (WH * DH)
    rw = w % (WW * DW)
    window = (tile_h * (W // (WW * DW)) + tile_w) * DH * DW + (rh % DH) * DW + rw % DW
    token = (rh // DH) * WW + rw // DW
    width: tl.constexpr = C // NH
    source = window * S0 + (channel // width) * S1 + token * S2 + (channel % width) * S3
    tl.store(Y + i, tl.load(X + source, ok, other=0), ok)

@triton.jit
def _unpack_vjp(G, DX, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
                WH: tl.constexpr, WW: tl.constexpr, DH: tl.constexpr, DW: tl.constexpr,
                SH: tl.constexpr, SW: tl.constexpr, NH: tl.constexpr,
                S0: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr,
                TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ok = i < H * W * C
    width: tl.constexpr = C // NH
    token = (i // width) % (WH * WW)
    head = (i // (width * WH * WW)) % NH
    window = i // (C * WH * WW)
    channel = head * width + i % width
    dy = (window % (DH * DW)) // DW
    dx = window % DW
    tile = window // (DH * DW)
    h = ((tile // (W // (WW * DW))) * WH * DH + (token // WW) * DH + dy + SH) % H
    w = ((tile % (W // (WW * DW))) * WW * DW + (token % WW) * DW + dx + SW) % W
    value = tl.load(G + h * S0 + w * S1 + channel * S2, ok, other=0)
    tl.store(DX + i, value, ok)

def geometry(module, height, width):
    assert len(module.window_size) == len(module.dilated_size) == 2
    wh, ww = tuple(module.window_size)
    dh, dw = tuple(module.dilated_size)
    assert len(module.shift_size) == 2 or (len(module.shift_size) == 3 and not any(module.shift_size)), \
        "Only the original two-dimensional shift or all-zero default is audited"
    sh, sw = tuple(module.shift_size[-2:])
    assert all(type(value) is int and value > 0 for value in (height, width, wh, ww, dh, dw))
    assert height % (wh * dh) == width % (ww * dw) == 0
    assert 0 <= sh < height and 0 <= sw < width
    assert (sh == 0) == (sw == 0), "Audited forward/reverse shift predicates differ otherwise"
    return height, width, wh, ww, dh, dw, sh, sw

def _tensor(tensor, rank):
    assert tensor.ndim == rank and tensor.dtype == torch.float32 and tensor.device.type == "cuda"
    assert all(stride >= 0 for stride in tensor.stride())

class PackWindows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, spec):
        _tensor(x, 4)
        assert x.shape[0] == 1
        h, w, wh, ww, dh, dw, sh, sw = spec
        assert tuple(x.shape[1:3]) == (h, w)
        c = x.shape[-1]
        out = torch.empty((h * w // (wh * ww), wh * ww, c), device=x.device, dtype=x.dtype)
        _pack[(triton.cdiv(x.numel(), 1024),)](
            x, out, h, w, c, wh, ww, dh, dw, sh, sw, *x.stride()[1:], 1024, num_warps=4)
        ctx.spec, ctx.channels, ctx.device = spec, c, x.device
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if grad is None:
            return None, None
        _tensor(grad, 3)
        h, w, wh, ww, dh, dw, sh, sw = ctx.spec
        c = ctx.channels
        assert tuple(grad.shape) == (h * w // (wh * ww), wh * ww, c)
        assert grad.device == ctx.device
        out = torch.empty((1, h, w, c), device=grad.device, dtype=grad.dtype)
        _pack_vjp[(triton.cdiv(out.numel(), 1024),)](
            grad, out, h, w, c, wh, ww, dh, dw, sh, sw, *grad.stride(), 1024, num_warps=4)
        return out, None

class UnpackWindows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, product, spec):
        _tensor(product, 4)
        h, w, wh, ww, dh, dw, sh, sw = spec
        windows, heads, tokens, width = product.shape
        assert windows == h * w // (wh * ww) and tokens == wh * ww
        c = heads * width
        out = torch.empty((1, h, w, c), device=product.device, dtype=product.dtype)
        _unpack[(triton.cdiv(out.numel(), 1024),)](
            product, out, h, w, c, wh, ww, dh, dw, sh, sw, heads,
            *product.stride(), 1024, num_warps=4)
        ctx.spec, ctx.heads, ctx.device, ctx.channels = spec, heads, product.device, c
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if grad is None:
            return None, None
        _tensor(grad, 4)
        h, w, wh, ww, dh, dw, sh, sw = ctx.spec
        heads, c = ctx.heads, ctx.channels
        assert tuple(grad.shape) == (1, h, w, c) and grad.device == ctx.device
        out = torch.empty((h * w // (wh * ww), heads, wh * ww, c // heads),
                          device=grad.device, dtype=grad.dtype)
        _unpack_vjp[(triton.cdiv(out.numel(), 1024),)](
            grad, out, h, w, c, wh, ww, dh, dw, sh, sw, heads,
            *grad.stride()[1:], 1024, num_warps=4)
        return out, None

def pack(x, module):
    return PackWindows.apply(x, geometry(module, *x.shape[1:3]))

def unpack(product, x, module):
    return UnpackWindows.apply(product, geometry(module, *x.shape[1:3]))









