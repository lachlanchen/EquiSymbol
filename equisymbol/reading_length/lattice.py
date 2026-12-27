"""One warp per answer. Circular alpha and beta buffers never store segment paths."""

import triton
import triton.language as tl
import torch


@triton.jit
def _forward(LogP, Lengths, Alpha, End, Padded, D: tl.constexpr):
    b = tl.program_id(0)
    offset = b * Padded
    last = tl.load(Lengths + b)
    lane = tl.arange(0, D)
    carry = tl.full((D,), -float("inf"), tl.float32)
    value = 0.0
    for t in range(last):
        tl.store(Alpha + offset + t, value)
        carry = tl.where(lane == (t & (D - 1)), value, carry)
        delay = (t - lane) & (D - 1)
        edge = tl.load(
            LogP + (offset + t - delay) * D + delay,
            mask=t >= delay,
            other=-float("inf"),
        )
        joins = carry + edge
        best = tl.max(joins, axis=0)
        value = best + tl.log(tl.sum(tl.exp(joins - best), axis=0))
    tl.store(End + b, value)


@triton.jit
def _backward(LogP, Lengths, Alpha, End, Gradient, Delta, Padded, D: tl.constexpr):
    b = tl.program_id(0)
    offset = b * Padded
    last = tl.load(Lengths + b)
    total = tl.load(End + b)
    multiplier = tl.load(Gradient + b)
    lane = tl.arange(0, D)
    carry = tl.full((D,), -float("inf"), tl.float32)
    value = 0.0
    for t in range(last - 1, -1, -1):
        carry = tl.where(lane == ((t + 1) & (D - 1)), value, carry)
        delay = (lane - t - 1) & (D - 1)
        slot = (offset + t) * D + delay
        edge = tl.load(LogP + slot, mask=t + delay < last, other=-float("inf"))
        back = carry + edge
        before = tl.load(Alpha + offset + t)
        tl.store(Delta + slot, multiplier * tl.exp((before - total) + back))
        top = tl.max(back, axis=0)
        value = top + tl.log(tl.sum(tl.exp(back - top), axis=0))


class Lattice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, n):
        b, steps, d = scores.shape
        assert scores.dtype == torch.float32 and d == 32 and n.shape == (b,)
        alpha = scores.new_empty((b, steps))
        total = scores.new_empty((b,))
        _forward[(b,)](scores, n, alpha, total, steps, d, num_warps=1)
        ctx.save_for_backward(scores, n, alpha, total)
        return total

    @staticmethod
    def backward(ctx, grad):
        scores, n, alpha, total = ctx.saved_tensors
        b, steps, d = scores.shape
        delta = torch.zeros_like(scores)
        _backward[(b,)](
            scores, n, alpha, total, grad.contiguous(), delta, steps, d, num_warps=1
        )
        return delta, None


def execute(scores, n):
    return Lattice.apply(scores.contiguous(), n.contiguous())
