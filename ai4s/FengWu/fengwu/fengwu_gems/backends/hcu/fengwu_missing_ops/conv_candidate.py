"""Correctness-first model geometry: stride2 3x2, batch1, FP32 only.
No Torch numerical compute; bounded split-spatial partials (under 8MB).
L2-friendly load reuse, explicit launch tuning, fp32 accumulation only.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _weight(
    A,
    B,
    P,
    C: tl.constexpr,
    J: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    AC: tl.constexpr,
    AH: tl.constexpr,
    AW: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
    PARTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    total = C * J * 6 * PARTS
    for bid in range(tl.program_id(0), total, tl.num_programs(0)):
        wi = bid // PARTS
        part = bid % PARTS
        c = wi // (J * 6)
        j = (wi // 6) % J
        kh = (wi // 2) % 3
        kw = wi % 2
        s = part * BLOCK + tl.arange(0, BLOCK)
        h = s // W
        w = s % W
        m = s < H * W
        # A (c,h,w) tile is live across the 6 (kh,kw) programs of the same (c,part)
        a = tl.load(A + c * AC + h * AH + w * AW, mask=m, other=0.0, eviction_policy="evict_last")
        b = tl.load(
            B + j * BC + (2 * h + kh) * BH + (2 * w + kw) * BW,
            mask=m,
            other=0.0,
            eviction_policy="evict_last",
        )
        tl.store(P + wi * PARTS + part, tl.sum(a * b, 0))


@triton.jit
def _finish(P, O, ROWS: tl.constexpr, PARTS: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, R)
    v = tl.load(P + row * PARTS + i, mask=i < PARTS, other=0.0)
    tl.store(O + row, tl.sum(v, 0))


@triton.jit
def _input(
    G,
    K,
    O,
    C: tl.constexpr,
    J: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    GC: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    KC: tl.constexpr,
    KJ: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    total = C * tl.cdiv(H * W, B)
    for bid in range(tl.program_id(0), total, tl.num_programs(0)):
        c = bid // tl.cdiv(H * W, B)
        part = bid % tl.cdiv(H * W, B)
        s = part * B + tl.arange(0, B)
        h = s // W
        w = s % W
        j = tl.arange(0, R)
        sm = s < H * W
        jm = j < J
        acc = tl.full((B,), 0.0, tl.float32)
        for kh in range(3):
            for kw in range(2):
                # grad tile is streamed once per program -> evict_first
                g = tl.load(
                    G + j[:, None] * GC + (2 * h[None, :] + kh) * GH + (2 * w[None, :] + kw) * GW,
                    mask=jm[:, None] & sm[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                # weight row is tiny and re-read by every c -> keep resident
                k = tl.load(
                    K + c * KC + j * KJ + kh * KH + kw * KW,
                    mask=jm,
                    other=0.0,
                    eviction_policy="evict_last",
                )
                acc += tl.sum(g * k[:, None], 0)
        tl.store(O + c * H * W + s, acc, mask=sm)


@triton.jit
def _bias(
    G,
    P,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    GC: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    PARTS: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    c = row // PARTS
    p = row % PARTS
    s = p * B + tl.arange(0, B)
    g = tl.load(
        G + c * GC + (s // W) * GH + (s % W) * GW,
        mask=s < H * W,
        other=0.0,
        eviction_policy="evict_first",
    )
    tl.store(P + row, tl.sum(g, 0))


def run(
    grad_output,
    input,
    weight,
    bias_sizes,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    assert tuple(stride) == (2, 2) and tuple(padding) == (0, 0) and tuple(dilation) == (1, 1)
    assert tuple(output_padding) == (0, 0) and groups == 1
    assert input.shape[0] == grad_output.shape[0] == 1 and tuple(weight.shape[2:]) == (3, 2)
    assert all(
        t.dtype == torch.float32 and t.device == input.device and t.device.type != "cpu"
        for t in (grad_output, input, weight)
    )
    C, J = weight.shape[:2]
    assert C == 96 and J in (8, 26)
    A, B = (input, grad_output) if transposed else (grad_output, input)
    H, W = A.shape[2:]
    assert (H, W) == (360, 720) and tuple(B.shape[2:]) == (721, 1440)
    di = dw = db = None
    if output_mask[0]:
        assert transposed, "ordinary grad-input not called by this model contract"
        di = torch.empty(tuple(input.shape), dtype=input.dtype, device=input.device)
        block = 128
        total = C * triton.cdiv(H * W, block)
        _input[(min(65535, total),)](
            grad_output,
            weight,
            di,
            C,
            J,
            H,
            W,
            *grad_output.stride()[1:],
            *weight.stride(),
            B=block,
            R=triton.next_power_of_2(J),
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
    if output_mask[1]:
        parts = triton.cdiv(H * W, 2048)
        temp = torch.empty((C * J * 6, parts), dtype=input.dtype, device=input.device)
        dw = torch.empty(tuple(weight.shape), dtype=weight.dtype, device=weight.device)
        _weight[(min(65535, C * J * 6 * parts),)](
            A,
            B,
            temp,
            C,
            J,
            H,
            W,
            *A.stride()[1:],
            *B.stride()[1:],
            PARTS=parts,
            BLOCK=2048,
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
        _finish[(C * J * 6,)](
            temp, dw, C * J * 6, parts, triton.next_power_of_2(parts), num_warps=4
        )
    if output_mask[2]:
        bc, bh, bw = grad_output.shape[1:]
        parts = triton.cdiv(bh * bw, 2048)
        temp = torch.empty((bc, parts), dtype=input.dtype, device=input.device)
        db = torch.empty((bc,), dtype=input.dtype, device=input.device)
        _bias[(bc * parts,)](
            grad_output, temp, bc, bh, bw, *grad_output.stride()[1:], parts, 2048, num_warps=8
        )
        _finish[(bc,)](temp, db, bc, parts, triton.next_power_of_2(parts), num_warps=4)
    return di, dw, db


def run_overrideable(
    grad_output,
    input,
    weight,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    return run(
        grad_output,
        input,
        weight,
        None,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )
