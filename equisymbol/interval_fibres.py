"""Mass-preserving quotation of individual marks from contextual visual runs."""

from __future__ import annotations

from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import Block, Field, D, INTERVAL as W
from .run_prior import Reading, D as P, TAPS
from radial.stream_image_pointer import joint


MODES = ("conserve", "flat")
LOCAL = 128
DIM = 32
DEPTH = 3


class Bands(NamedTuple):
    owner: torch.Tensor
    live: torch.Tensor
    geometry: torch.Tensor
    rows: torch.Tensor
    allow: torch.Tensor
    size: int


def bands(f: Field):
    """Linear grouping by left run and distance in runs. O(96 times page size).

    Inside a single passage successive occupied runs are consecutive.
    Extra codes at the field boundary cannot be endpoints of a legal cut.
    """
    marks = f.marks.long()
    own = marks & 1023
    n = f.sizes.sum(1)
    pos = torch.arange(own.shape[1], device=own.device)[None]
    full = pos < n[:, None]
    prompt = pos < f.sizes[:, :1]
    allow = (~prompt[:, :, None]) & (
        (pos[:, :, None] + torch.arange(W, device=pos.device)) < n[:, None, None]
    )
    left = own[:, :, None]
    right = F.pad(own, (0, W - 1)).unfold(1, W, 1)
    rows = (left * W + (right - left)).masked_fill(~allow, 0)
    flags = torch.stack(
        [((marks >> i) & 1).bool() for i in range(10, 14)] + [prompt, ~prompt], -1
    )
    desc = torch.cat((f.layout.float(), flags.float()), -1)
    return Bands(
        own, full, desc, rows.flatten(1), allow.flatten(1), f.words.shape[1] * W
    )


def lift(a, b, g: Bands):
    """Both laws share exactly the same legal support. Return unnormalized log weights."""
    if a.shape != (len(g.owner), g.size) or b.shape != g.rows.shape:
        raise ValueError("Wrong interval dimensions")
    pair = a.gather(1, g.rows)
    allowed = g.allow
    fine = b.masked_fill(~allowed, -torch.inf)
    peak = torch.full_like(a, -torch.inf).scatter_reduce_(
        1, g.rows, fine.detach(), "amax"
    )
    safe_peak = peak.masked_fill(peak.isneginf(), 0)
    rel = fine - safe_peak.gather(1, g.rows)
    total = torch.zeros_like(a).scatter_add_(1, g.rows, rel.exp())
    # Active rows have at least one maximum. Only empty rows can have zero sum.
    log_den = total.masked_fill(total == 0, 1).log()
    return pair + rel - log_den.gather(1, g.rows), pair + fine


def frozen(raw, g: Bands):
    """Preserve raw run masses. Prefer the full admissible run excluding its lead space."""
    first, last = raw.float().unbind(-1)
    a = (first[:, :, None] + F.pad(last, (0, W - 1)).unfold(1, W, 1)).flatten(1)
    left, right = g.geometry[..., 18:20].unbind(-1)
    # Choose highest-scoring pair before preferring the first non-gap and the
    # last mark within it. Lexicographic order avoids a finite tie bonus.
    pair = a.gather(1, g.rows).masked_fill(~g.allow, -torch.inf)
    keep = pair == pair.max(-1, keepdim=True).values
    complete = left[:, :, None] + F.pad(right, (0, W - 1)).unfold(1, W, 1)
    return complete.flatten(1).masked_fill(~keep, -torch.inf)


class Endpoints(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.out = nn.Linear(width, 2 + 2 * DIM)
        self.length = nn.Parameter(torch.zeros(W))
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, bias=None):
        b, n, _ = x.shape
        pair, start, end = self.out(x).split((2, DIM, DIM), -1)
        if bias is not None:
            pair = pair.float() + bias
        left, right = pair.unbind(-1)
        return joint(
            left,
            right,
            start,
            end,
            self.length,
            x.new_zeros(b, dtype=torch.long),
            torch.full((b,), n, dtype=torch.long, device=x.device),
        )


class CutReader(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Linear(384 + 24, LOCAL), nn.GELU(), nn.LayerNorm(LOCAL)
        )
        self.message = nn.Linear(LOCAL, D, bias=False)
        self.tap = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(P), nn.Linear(P, D, bias=False)) for _ in TAPS
        )
        self.input = nn.LayerNorm(D)
        self.context = nn.ModuleList(Block() for _ in range(DEPTH))
        self.region = Endpoints(D)
        self.scale = nn.Parameter(torch.full((2,), 0.55))
        self.feedback = nn.Sequential(nn.Linear(D, LOCAL), nn.LayerNorm(LOCAL))
        self.neighbours = nn.Sequential(
            nn.Linear(3 * LOCAL, 2 * LOCAL), nn.GELU(), nn.Linear(2 * LOCAL, LOCAL)
        )
        self.output = nn.LayerNorm(LOCAL)
        self.detail = Endpoints(LOCAL)

    def terms(self, f: Field, g: Bands, prior: Reading):
        pixels = torch.cat((f.optics.float(), g.geometry), -1)
        v = self.visual(pixels).masked_fill(~g.live[..., None], 0)
        key = g.owner[..., None].expand_as(v)
        pool = torch.zeros(
            (*f.words.shape, LOCAL), dtype=torch.float32, device=v.device
        )
        pool.scatter_add_(1, key, v.float())
        x = self.message(pool)
        for proj, tap in zip(self.tap, prior.state, strict=True):
            x = x + proj(tap)
        x = self.input(x.float())
        keep = f.words.ne(1)[:, None, None, :]
        for layer in self.context:
            x = layer(x, keep)
        a = self.region(x, prior.raw.float() * self.scale)
        u = v + self.feedback(x).gather(1, key)
        u = u.masked_fill(~g.live[..., None], 0)
        strip = F.pad(u, (0, 0, 1, 1)).unfold(1, 3, 1).transpose(-1, -2).flatten(-2)
        b = self.detail(self.output(u + self.neighbours(strip)))
        return a, b

    def forward(self, f: Field, g: Bands, prior: Reading):
        a, b = self.terms(f, g, prior)
        return lift(a, b, g)
