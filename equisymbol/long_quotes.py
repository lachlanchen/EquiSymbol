"""One probability law over every nonempty interval on the observed page.

The first 96 diagonals keep the fitted endpoint interactions. Across the
remaining columns the crossing cost factors into two endpoint terms.
No decoded words or oracle addresses are needed to score or copy an answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import FACTOR, INTERVAL, LOCAL, distribute, joint


class Picks(NamedTuple):
    start: torch.Tensor
    stop: torch.Tensor
    log_mass: torch.Tensor


@dataclass
class Intervals:
    # half-open address [start, stop), width w = band.size(2)
    # u[i] + v[k] applies iff stop = k+w+1, 0 <= i <= k
    band: torch.Tensor
    u: torch.Tensor
    v: torch.Tensor

    def log_total(self, *, limited=False):
        local = self.band.flatten(1).logsumexp(1)
        if limited or self.v.size(1) == 0:
            return local
        prefix = torch.logcumsumexp(self.u, dim=1)
        # Avoid differentiating logsumexp on rows of pure padding.
        return torch.cat((local[:, None], prefix + self.v), dim=1).logsumexp(1)

    def loss(self, addresses):
        """Negative log probability of a set of distinct accepted intervals.

        Only the training loader supplies addresses. -1,-1 pads a label set.
        """
        left, right = addresses.unbind(-1)
        width = self.band.size(-1)
        t = left.clamp_min(0)
        extra = right - t - 1
        short = self.band.flatten(1).gather(1, t * width + extra.clamp(0, width - 1))
        if self.v.size(1):
            long = self.u.gather(1, t.clamp_max(self.u.size(1) - 1))
            long = long + self.v.gather(1, (right - width - 1).clamp_min(0))
            values = torch.where(extra < width, short, long)
        else:
            values = short
        return self.log_total() - values.masked_fill(left < 0, -torch.inf).logsumexp(1)

    def best(self, *, limited=False):
        """MAP. Prefer short on ties, then flat order within the short band.
        In the tail take the earliest winning end and the first tied start.
        """
        width = self.band.size(-1)
        score, cell = self.band.flatten(1).max(1)
        start = cell // width
        stop = start + cell % width + 1
        if not limited and self.v.size(1):
            running = self.u.cummax(1).values
            value, k = (running + self.v).max(1)
            j = torch.arange(self.u.size(1), device=self.u.device)
            i = self.u.masked_fill(j > k[:, None], -torch.inf).argmax(1)
            take = value > score
            start = torch.where(take, i, start)
            stop = torch.where(take, k + width + 1, stop)
            score = torch.where(take, value, score)
        return Picks(start, stop, score - self.log_total(limited=limited))


def across(band, first, last, gate, rate, lengths):
    """Score every long span in linear space and time in the page length.

    For last position j >= i+w, subtract sum(rate[i+w:j]). All inputs
    are batched. Padded endpoints in the band are already excluded.
    """
    w = band.size(2)
    size = first.size(1) - w
    if size <= 0:
        return Intervals(band, first[:, :0], last[:, :0])
    paid = F.pad(rate[:, w:-1].double().cumsum(1), (1, 0))
    u = first[:, :size].double() + gate[:, :size].double() + paid
    v = last[:, w:].double() - paid
    valid = torch.arange(size, device=last.device)[None, :] + w < lengths[:, None]
    return Intervals(band, u, v.masked_fill(~valid, -torch.inf))


def score(first, last, left, right, bias, gate, rate, lengths):
    local = joint(first, last, left, right, bias, torch.zeros_like(lengths), lengths)
    return across(local.unflatten(1, (-1, len(bias))), first, last, gate, rate, lengths)


class LowRank(nn.Module):
    """A rank-eight update whose two factors disappear at inference."""

    def __init__(self, layer, rank=8):
        super().__init__()
        self.trunk = layer
        self.down = nn.Linear(layer.in_features, rank, bias=False)
        self.up = nn.Linear(rank, layer.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.trunk(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge(self):
        self.trunk.weight.add_(self.up.weight @ self.down.weight)
        return self.trunk


def blocks(encoder):
    for block in encoder.layers:
        for key in ("qkv", "out", "up", "down"):
            yield block, key


class Reader(nn.Module):
    """The native phrase encoder, with a selector spanning the complete page."""

    def __init__(self, parent, mode):
        super().__init__()
        from .evidence_reader import EvidenceReader

        if mode not in ("small", "full", "initial"):
            raise ValueError("Unknown parameter update")
        self.mode = mode
        # Create ordinary trainable tensors even if the source was mapped
        # under inference_mode. Never mutate the source reader.
        m = parent.model.base
        self.base = EvidenceReader(m.book.codes.size(0), depth=12)
        self.base.load_state_dict(m.state_dict(), strict=True)
        self.crossing = nn.Linear(LOCAL, 2)
        nn.init.zeros_(self.crossing.weight)
        with torch.no_grad():
            self.crossing.bias.copy_(torch.tensor([0.0, -4.8]))
        if mode == "small":
            self.base.requires_grad_(False)
            self.base.pick.requires_grad_(True)
            for b, k in blocks(self.base):
                setattr(b, k, LowRank(getattr(b, k)))
        if mode == "initial":
            self.requires_grad_(False)

    @torch.no_grad()
    def merge(self):
        if self.mode == "small":
            for b, k in blocks(self.base):
                layer = getattr(b, k)
                if isinstance(layer, LowRank):
                    setattr(b, k, layer.merge())
        self.eval().requires_grad_(False)
        return self

    def forward(self, field, addresses, lengths):
        encoder = self.base
        owner, valid, glyph = encoder.features(field)
        x = encoder.context(field, owner, glyph, 0)
        p = encoder.pick
        # Use the parent's unmodified pre-joint computation.
        semantic = p.state(x).gather(1, owner[..., None].expand(-1, -1, LOCAL))
        z = p.normal(semantic + glyph).masked_fill(~valid[..., None], 0)
        strip = F.pad(z, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(-1, -2).flatten(-2)
        h = z + F.gelu(p.mix(strip))
        local, left, right = p.output(h).split((2, FACTOR, FACTOR), -1)
        endpoint = distribute(p.region(x), local, owner, valid)

        def own(data):
            return (
                data.flatten(0, 1)
                .index_select(0, addresses.flatten())
                .unflatten(0, addresses.shape)
            )

        # A glyph can occur in several overlapping views. Its unique owner
        # supplies both potentials, independent of the other endpoint.
        first, last = own(endpoint).unbind(-1)
        gate, cross = self.crossing(own(h)).float().unbind(-1)
        return score(
            first,
            last,
            own(left),
            own(right),
            p.length,
            gate,
            F.softplus(cross),
            lengths,
        )


if INTERVAL != 96:
    raise RuntimeError("Wrong source band")
