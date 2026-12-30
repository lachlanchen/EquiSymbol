"""Relative layout of ink runs without enumerating any pairs of marks.

Keep the original content logits and add a horizontal or vertical Fourier
correlation.  The absolute control has identical tensor shapes and training
code.  WordDisplacement.lean gives the real-arithmetic identity.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .page_memory import PageReader, geometry, reduce_runs, LAYOUT, HEADS


CONDITIONS = ("difference", "sum")
BANDS = 4
EXTRA = BANDS * 2


def summarize(places, owner, valid, count):
    """Compute two axes of four complex moments per run.

    places contains layout fields, sines, then cosines. All-zero raw fields
    denote no recorded location. They must contribute neither a cosine of
    one nor a count. Such a run with no locations has zero moments.
    """
    live = valid & (places[..., :5] != 0).any(-1)
    zeros = places[..., 5:].masked_fill(~live[..., None], 0)
    joint = torch.cat((zeros, live[..., None].to(zeros)), -1)
    sums = reduce_runs(joint, owner, count)
    means = sums[..., :-1] / sums[..., -1:].clamp_min(1)
    both = means.reshape(*means.shape[:-1], 2, 2, BANDS)
    # [batch,axis,runs,cosine/sine,bands]
    return both.flip(-3).transpose(-2, -3).transpose(1, 2)


def channels(moments, weights, condition):
    """Map each axis to alternating heads. Dot products equal the added bias."""
    if condition not in CONDITIONS:
        raise ValueError("Unknown displacement comparison")
    n, axes, steps, two, bands = moments.shape
    heads = len(weights)
    if (
        heads % 2
        or not heads
        or (axes, two, bands) != (2, 2, BANDS)
        or weights.shape != (heads, 2, BANDS)
    ):
        raise ValueError(
            "Expected a pair of four-band moments per axis and paired heads"
        )
    c, s = moments.unbind(-2)
    a, b = weights.view(1, heads // 2, 2, 1, 2, BANDS).unbind(-2)
    u = c[:, None]
    v = s[:, None] if condition == "difference" else -s[:, None]
    left = torch.cat((a * u - b * v, a * v + b * u), -1).reshape(n, heads, steps, EXTRA)
    right = moments.reshape(n, 1, 2, steps, EXTRA).expand(-1, heads // 2, -1, -1, -1)
    return left, right.reshape(n, heads, steps, EXTRA)


def attend(q, k, v, keep, moments, weights, condition):
    """Use the original content scale, including when the head width changes."""
    d = q.size(-1)
    scale = 1 / math.sqrt(d)
    left, right = channels(moments, weights, condition)
    q = torch.cat((q, (left / scale).to(q.dtype)), -1)
    k = torch.cat((k, right.to(k.dtype)), -1)
    v = F.pad(v, (0, EXTRA))
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=keep, scale=scale)
    return out[..., :d]


def layer(adapt, block, x, xy, keep, moments, weights, condition):
    # Mirror Page's map outside of the single attention kernel.
    b, p, d = x.shape
    x = x + adapt.position(xy)
    combined = block.qkv(x) + adapt.query(x)
    q, k, v = combined.view(b, p, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4).unbind()
    y = attend(q, k, v, keep, moments, weights, condition)
    y = y.transpose(1, 2).reshape(b, p, d)
    z = block.norm(x + block.out(y) + adapt.dropout(adapt.output(y)))
    hidden = F.gelu(block.up(z) + adapt.expand(z))
    return block.norm2(z + block.down(hidden) + adapt.dropout(adapt.restore(hidden)))


class RelativePage(PageReader):
    """Same shared body and document adapters. Extend their pre-softmax scores."""

    def __init__(self, base, condition):
        if condition not in CONDITIONS:
            raise ValueError("Use difference or sum")
        super().__init__(base, "page")
        self.condition = condition
        self.layout_weights = nn.Parameter(
            torch.zeros(len(base.layers), HEADS, 2, BANDS)
        )

    def forward(self, scan):
        f, coords, base_weight, requests, count = scan
        w = f.words.long()
        b, p = w.shape
        if (
            coords.shape != (*f.marks.shape, 5)
            or base_weight.shape != f.marks.shape
            or b != len(coords)
            or not 1 <= count <= b
            or requests.shape != (b,)
        ):
            raise ValueError("Inconsistent windows")
        net = self.base
        owner, valid, cells = net.features(f)
        xy = geometry(coords.float(), self.omega).masked_fill(~valid[..., None], 0)
        moments = summarize(xy, owner, valid, p)
        cells = cells + self.ink(xy).to(cells.dtype)
        total = reduce_runs(cells.float(), owner, p)
        sums = reduce_runs(
            torch.cat((xy, valid.float()[..., None], base_weight[..., None]), -1),
            owner,
            p,
        )
        places = sums[..., :LAYOUT] / sums[..., LAYOUT : LAYOUT + 1].clamp_min(1.0)
        mass = sums[..., -1]
        torch._assert_async((mass.sum(1) > 0).all(), "Empty field")
        time = torch.arange(p, device=w.device).clamp_max(511)
        x = net.start(net.book(w) + net.sequence[time] + net.fuse(total))
        keep = (w != 1)[:, None, None, :]
        for i, (block, adapt) in enumerate(zip(net.layers, self.steps, strict=True)):
            x = layer(
                adapt,
                block,
                x,
                places,
                keep,
                moments,
                self.layout_weights[i],
                self.condition,
            )
            if i in (1, 3):
                x = self.memory[i // 2](x, places, mass, requests, count)
        x = x + self.final(torch.cat((x, places), -1))
        return net.pick(f, x, cells, owner, valid)
