"""One CUDA lane per relative position (physical address minus emission time).

Field boundaries kill the wrapping state. A new jump can enter any legal
position. The reverse sweep is the transpose of the same conditional filter.
"""

import triton
import triton.language as tl
import torch


@triton.jit
def _read(
    X, Y, Jump, Drawn, Gate, Weights, Records, Totals, Steps, Pitch, BLOCK: tl.constexpr
):
    b = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    post = tl.full((BLOCK,), 0, tl.float32)
    for t in range(0, Steps):
        j = (lane + t) & (BLOCK - 1)
        cell = b * Steps + t
        index = cell * Pitch + j
        letter = tl.load(X + b * Pitch + j, mask=j < Pitch, other=0)
        target = tl.load(Y + cell)
        enabled = letter > 0
        base = tl.load(Jump + index, mask=j < Pitch, other=0.0)
        fresh = tl.load(Drawn + cell)
        gate = tl.load(Gate + cell)
        before = tl.where(enabled & (j > 0), post, 0.0)
        gap = 1.0 - gate * tl.sum(before, axis=0)
        copied = tl.where(enabled & (letter == target), gate * before + gap * base, 0.0)
        total = gap * fresh + tl.sum(copied, axis=0)
        post = copied / total
        tl.store(Weights + index, post, mask=j < Pitch)
        tl.store(Records + cell, gap)
        tl.store(Totals + cell, total)


@triton.jit
def _reverse(
    X,
    Y,
    Jump,
    Drawn,
    Gate,
    Weights,
    Records,
    Totals,
    Upstream,
    DJ,
    DD,
    DG,
    Steps,
    Pitch,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    adj = tl.full((BLOCK,), 0.0, tl.float32)
    for t in range(Steps - 1, -1, -1):
        j = (lane + t) & (BLOCK - 1)
        cell = b * Steps + t
        index = cell * Pitch + j
        token = tl.load(X + b * Pitch + j, mask=j < Pitch, other=0)
        target = tl.load(Y + cell)
        live = (token > 0) & (j > 0)
        prev = tl.load(Weights + index - Pitch - 1, mask=live & (t > 0), other=0.0)
        after = tl.load(Weights + index, mask=j < Pitch, other=0.0)
        base = tl.load(Jump + index, mask=j < Pitch, other=0.0)
        gap = tl.load(Records + cell)
        total = tl.load(Totals + cell)
        gamma = tl.load(Upstream + cell)
        gate = tl.load(Gate + cell)
        fresh = tl.load(Drawn + cell)
        shared = gamma - tl.sum(adj * after, axis=0)
        dc = tl.where((token == target) & (token > 0), (shared + adj) / total, 0.0)
        dd = shared / total
        dr = tl.sum(dc * base, axis=0) + dd * fresh
        adjust = tl.where(live, dc - dr, 0.0)
        tl.store(DJ + index, dc * gap, mask=j < Pitch)
        tl.store(DD + cell, dd * gap)
        tl.store(DG + cell, tl.sum(adjust * prev, axis=0))
        adj = gate * adjust


class _Forward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, jump, drawn, gate):
        assert x.is_cuda and all(v.device == x.device for v in (y, jump, drawn, gate))
        assert all(v.dtype == torch.float32 for v in (jump, drawn, gate))
        post = torch.empty_like(jump)
        gaps = torch.empty_like(gate)
        totals = torch.empty_like(gate)
        n, steps, pitch = jump.shape
        b = max(32, triton.next_power_of_2(pitch))
        ctx.save_for_backward(x, y, jump, drawn, gate, post, gaps, totals)
        _read[(n,)](x, y, jump, drawn, gate, post, gaps, totals, steps, pitch, b)
        return totals.log()

    @staticmethod
    def backward(ctx, gradient):
        x, y, jump, drawn, gate, post, gaps, totals = ctx.saved_tensors
        grad = [torch.empty_like(j) for j in (jump, drawn, gate)]
        n, steps, pitch = jump.shape
        b = max(32, triton.next_power_of_2(pitch))
        _reverse[(n,)](
            x,
            y,
            jump,
            drawn,
            gate,
            post,
            gaps,
            totals,
            gradient.contiguous(),
            *grad,
            steps,
            pitch,
            b,
        )
        return None, None, *grad


def parallel(x, y, jump, drawn, gate):
    return _Forward.apply(*(v.contiguous() for v in (x, y, jump, drawn, gate)))
