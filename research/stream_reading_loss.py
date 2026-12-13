"""A full-softmax learning rule for the shared and unshared character rows.

Compute the corrections and the frozen prior together. Reuse the private
logit scratch for gradients. The original observations cannot receive a
gradient through the fixed cosine term. The contextual network remains live.
"""

import torch
from torch.nn import functional as F
import triton
import triton.language as tl

from radial.stream_reading_layer import MEASURE, HIDDEN, CENTRAL


@triton.jit
def _legal(x, y, loss, hits, denom, W: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0)
    j = tl.load(y + i)
    off = i * W
    use = (j >= 0) & (j < W)
    target = tl.load(x + off + j, use, 0.0).to(tl.float32)
    k = tl.arange(0, B)
    top = tl.full((B,), -float("inf"), tl.float32)
    for start in tl.static_range(0, W, B):
        scores = tl.load(x + off + start + k, start + k < W, -float("inf")).to(tl.float32)
        top = tl.maximum(top, scores)
    maximum = tl.max(top, 0)
    parts = tl.full((B,), 0.0, tl.float32)
    win = tl.full((B,), W, tl.int32)
    for start in tl.static_range(0, W, B):
        idx = start + k
        scores = tl.load(x + off + idx, idx < W, -float("inf")).to(tl.float32)
        parts += tl.exp(scores - maximum)
        win = tl.minimum(win, tl.where(scores == maximum, idx, W))
    z = tl.sum(parts, 0)
    den = tl.load(denom).to(tl.float32)
    total = maximum - target + tl.log(z)
    tl.store(loss + i, tl.where(j == -100, 0.0, tl.where(use, total, float("nan"))))
    tl.store(hits + i, tl.where(use & (j == tl.min(win, 0)), 1, 0))
    for start in tl.static_range(0, W, B):
        idx = start + k
        scores = tl.load(x + off + idx, idx < W, -float("inf")).to(tl.float32)
        g = (tl.exp(scores - maximum) / z - tl.where(idx == j, 1.0, 0.0)) / den
        tl.store(x + off + idx, tl.where(use, g, 0.0), idx < W)


class _Projected(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k, bias, y, denom):
        logits = F.linear(x, k, bias)
        width = k.shape[0]
        if (
            len(x) != len(y)
            or y.ndim != 1
            or logits.numel() >= 2**31
            or width > 193**2
            or not logits.is_contiguous()
            or not x.is_cuda
        ):
            raise ValueError("Problem size outside fused contract")
        loss = torch.empty(len(x), device=x.device, dtype=torch.float32)
        hits = torch.empty_like(loss, dtype=torch.int32)
        _legal[(len(x),)](logits, y.contiguous(), loss, hits, denom, width, 4096, num_warps=8)
        ctx.save_for_backward(x, k, logits)
        accuracy = hits.sum()
        ctx.mark_non_differentiable(accuracy)
        return loss.sum() / denom, accuracy

    @staticmethod
    def backward(ctx, d, _hits):
        x, k, gradient = ctx.saved_tensors
        # Only the leftmost HIDDEN columns are learned.
        dx = gradient @ k[:, :HIDDEN]
        dw = gradient.T @ x[:, :HIDDEN]
        db = gradient.sum(0, dtype=torch.float32)
        return (
            F.pad(dx.mul_(d), (0, CENTRAL)),
            F.pad(dw.mul_(d), (0, CENTRAL)),
            (db * d).to(k.dtype),
            None,
            None,
        )


def objective(layer, h, central, keys, gold, mentor=None, *, fused=True):
    if (
        central.requires_grad
        or keys.requires_grad
        or h.ndim != 2
        or h.size(1) != HIDDEN
        or gold.ndim != 1
    ):
        raise ValueError("Only contextual features and the learned corrections are trainable")
    count = gold.ne(-100).sum().clamp_min(1)
    if fused and h.is_cuda:
        w, b = layer.head.expand()
        x = torch.cat((h, central * MEASURE), dim=1).bfloat16()
        k = torch.cat((w, keys), dim=1).bfloat16()
        loss, hit = _Projected.apply(x, k, b.bfloat16(), gold, count)
    else:
        y = layer.head(h, central, keys)
        loss = F.cross_entropy(y.float(), gold, ignore_index=-100, reduction="sum") / count
        hit = y.argmax(1).eq(gold).sum()
    aux = loss.new_zeros(())
    if layer.aux is not None:
        if mentor is None or mentor.requires_grad:
            raise ValueError("Fixed visual targets required")
        out = F.normalize(layer.aux(h).float(), dim=-1)
        target = mentor[gold.clamp_min(0)].float()
        aux = ((1.0 - (out * F.normalize(target, dim=-1)).sum(-1)) * gold.ne(-100)).sum() / count
    elif mentor is not None:
        raise ValueError("Cannot supply teacher to a control")
    return loss + 0.2 * aux, torch.stack((loss.detach() * count, aux.detach() * count, hit, count))


def probe(device):
    """A real GPU gradient fixture across the 32,768 boundary, including exact ties."""
    from radial.stream_reading_layer import Layer

    gen = torch.Generator(device=device).manual_seed(1402)
    n = 34840
    layer = Layer(n, "field").to(device)
    x = torch.randn((57, HIDDEN), device=device, generator=gen)
    x[0].zero_()
    x.requires_grad_()
    q = F.normalize(torch.randn((len(x), CENTRAL), device=device, generator=gen), dim=-1)
    q[0].zero_()
    k = F.normalize(torch.randn((n, CENTRAL), device=device, generator=gen), dim=-1)
    gold = torch.randint(n, (len(x),), device=device, generator=gen)
    gold[:6] = torch.tensor([0, -100, 4096, 32768, 34839, 2], device=device)

    def run(flag):
        with torch.autocast("cuda", torch.bfloat16):
            loss, summary = objective(layer, x, q, k, gold, fused=flag)
        g = torch.autograd.grad(loss, (x, layer.head.weight, layer.head.bias))
        return g, summary

    actual, vals = run(True)
    other, comparison = run(False)
    delta = float((vals[0] - comparison[0]).abs() / comparison[-1])
    assert delta < 1e-4 and torch.equal(vals[1:], comparison[1:])
    relative = [
        float((a - b).norm() / b.norm().clamp_min(1e-9)) for a, b in zip(actual, other, strict=True)
    ]
    assert max(relative) < 0.015 and all(torch.isfinite(t).all() for t in actual)
    return dict(
        labels=n,
        observations=len(x),
        discard=1,
        tie_index=0,
        loss_error=delta,
        gradient_relative=relative,
    )
