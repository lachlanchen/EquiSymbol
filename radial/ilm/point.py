"""Visual address prediction over an entire field. A response can always decline.

The encoder sees ink in reading order. It never receives a list of candidate
words or an array of character identities. All address scores refer to the
original field, across all automatic lines at once.
"""

from __future__ import annotations
from typing import NamedTuple
import math

import torch
from torch import nn
from torch.nn import functional as F

from .ink import MAX_KEY, MAX_SPAN, SAMPLE, GEOM

WIDTH = 64
ROLES = 2
LATENT = 48
EXTRAS = 8


class Field(NamedTuple):
    """Pages [B,N,268], measurements and edges. Negative line labels denote right padding."""

    page: torch.Tensor
    lines: torch.Tensor


class Request(NamedTuple):
    """Queries [B,Q,24,268] and the number of visible positions before padding."""

    glyphs: torch.Tensor
    lengths: torch.Tensor


class Reading(NamedTuple):
    """Logits [B,Q,2,N*32+1] in start-major order. Final address is absence."""

    logits: torch.Tensor
    hidden: torch.Tensor


def frame(n=MAX_SPAN, *, dtype=torch.float32):
    if n < 1 or n & (n - 1):
        raise ValueError("Width must be a power of two")
    w = torch.ones((1, 1), dtype=dtype)
    while len(w) < n:
        w = torch.cat((torch.cat((w, w), 1), torch.cat((w, -w), 1)), 0)
    return w / math.sqrt(n)


def last_in_line(lines, size):
    """Compare endpoints, relying on nondecreasing valid line numbers."""
    n = lines.size(-1)
    j = torch.arange(n, device=lines.device)[:, None] + torch.arange(size, device=lines.device)
    return (lines[..., None] >= 0) & (j < n) & (lines[..., None] == lines[..., j.clamp_max(n - 1)])


def similarity(page, key, valid):
    """All page-query position pairs, scored before any spatial restriction."""
    page = F.normalize(page.float(), dim=-1, eps=1e-5)
    key = F.normalize(key.float(), dim=-1, eps=1e-5)
    b, n, c = page.shape
    g = key.size(1)
    dot = torch.bmm(page, key.flatten(1, 2).transpose(1, 2)).view(b, n, g, MAX_KEY)
    return dot.transpose(1, 2).float() * valid[:, :, None]


def slides(sim, lines, lengths):
    """Diagonal reads for each possible start, with a one-cell shift in either direction.

    A prefix at displacement zero followed by a shifted suffix handles a single
    extra or missing cut without a search over substrings. Every feature is
    computed without crossing a row boundary. Near an edge the lost ink scores
    zero. The amount of actual coverage is itself a feature.
    """
    b, g, n, k = sim.shape
    assert k == MAX_KEY
    offset = torch.arange(k, device=sim.device)
    valid = (offset < lengths[..., None])[:, :, None]
    scale = lengths[..., None].float().clamp_min(1)
    start = torch.arange(n, device=sim.device)
    take = start[:, None] + offset
    valid_page = last_in_line(lines, k + 1)[:, None]
    i = sim.gather(2, take.clamp_max(n - 1)[None, None].expand(b, g, -1, -1))
    exact = i * valid * valid_page[..., :k]
    before = (
        sim.gather(2, (take - 1).clamp(0, n - 1)[None, None].expand(b, g, -1, -1))
        * valid
        * F.pad(valid_page[..., : k - 1], (1, 0))
    )
    after = F.pad(i[:, :, 1:], (0, 0, 0, 1)) * valid * valid_page[..., 1:]
    soft = torch.maximum(exact, torch.maximum(before, after))

    def splice(shifted):
        # Also include the no-shift case, and an empty prefix.
        delta = exact - shifted
        return shifted.sum(-1) + delta.cumsum(-1).amax(-1).clamp_min(0)

    pool = exact.sum(-1)
    score = torch.stack(
        (
            pool / scale,
            soft.sum(-1) / scale,
            splice(before) / scale,
            splice(after) / scale,
            (valid_page[..., :k] * valid).sum(-1) / scale,
            exact.masked_fill(~valid, 1.0).amin(-1),
            scale.expand_as(pool) / MAX_KEY,
            pool / math.sqrt(MAX_KEY),
        ),
        dim=-1,
    )
    return torch.cat((exact, soft, score), dim=-1)


class Visual(nn.Module):
    def __init__(self):
        super().__init__()
        self.transform = nn.Sequential(
            nn.Linear(SAMPLE, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, WIDTH), nn.LayerNorm(WIDTH)
        )
        self.identity = nn.Linear(WIDTH, LATENT, bias=False)

    def forward(self, x):
        h = self.transform(x[..., :SAMPLE])
        e = self.identity(h)
        # Intentionally blank keys have zero similarity regardless of learned offsets.
        e = e * (x[..., :SAMPLE].amax(-1, keepdim=True) > 0)
        return h, e


class Nearby(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.mix = nn.Conv1d(WIDTH, WIDTH, 3, padding=dilation, dilation=dilation)
        self.project = nn.Linear(WIDTH, WIDTH)

    def forward(self, x, valid):
        z = self.norm(x) * valid
        z = self.mix(z.transpose(1, 2)).transpose(1, 2)
        return x + self.project(F.silu(z))


class Point(nn.Module):
    """A shared query encoder and two unconstrained interval decisions on all rows."""

    def __init__(self, learned_frame=False):
        super().__init__()
        self.visual = Visual()
        self.combine = nn.Linear(WIDTH + GEOM + 2 * MAX_KEY + EXTRAS, WIDTH)
        self.context = nn.ModuleList(Nearby(d) for d in (1, 2, 4, 8, 16))
        self.readout = nn.LayerNorm(WIDTH)
        self.code = nn.Linear(WIDTH, ROLES * MAX_SPAN)
        self.decline = nn.Linear(2 * WIDTH, ROLES)
        matrix = frame().repeat(ROLES, 1, 1)
        if learned_frame:
            self.axes = nn.Parameter(matrix)
        else:
            self.register_buffer("axes", matrix, persistent=False)

    def describe(self, field, request, mask=None):
        x = field.page.float() / 255.0
        q = request.glyphs.float() / 255.0
        lines = field.lines
        b, n, _ = x.shape
        g = q.size(1)
        if mask is not None:
            x = x.masked_fill(mask[..., None], 0)
        h, visual = self.visual(x)
        _, query = self.visual(q)
        ok = lines >= 0
        use = torch.arange(MAX_KEY, device=q.device) < request.lengths[..., None]
        sim = similarity(visual, query, use)
        trace = slides(sim, lines, request.lengths)
        local = torch.cat((h, x[..., SAMPLE:]), dim=-1)
        both = torch.cat((local[:, None].expand(-1, g, -1, -1), trace), -1)
        z = self.combine(both.flatten(0, 1))
        active = ok[:, None, :, None].expand(-1, g, -1, -1).reshape(b * g, n, 1)
        for layer in self.context:
            z = layer(z, active)
        return self.readout(z).view(b, g, n, WIDTH) * ok[:, None, :, None]

    def scores(self, z, lines):
        b, g, n, _ = z.shape
        active = lines[:, None, :, None] >= 0
        mean = z.float().sum(2) / active.sum(2).clamp_min(1)
        peak = z.float().masked_fill(~active, -1e4).amax(2)
        peak = peak.masked_fill(~active.any(2), 0.0)
        empty = self.decline(torch.cat((mean, peak), -1)).float() * 2.0
        empty = empty + (active.sum(2).float().clamp_min(1) * MAX_SPAN).log()
        codes = self.code(z).view(b, g, n, ROLES, MAX_SPAN)
        logits = torch.einsum("bgnrd,rkd->bgrnk", codes, self.axes).float() * 3.0
        ok = last_in_line(lines, MAX_SPAN)[:, None, None]
        ink = logits.masked_fill(~ok, -torch.inf).flatten(-2)
        return torch.cat((ink, empty[..., None]), -1)

    def forward(self, field, request):
        h = self.describe(field, request)
        return Reading(self.scores(h, field.lines), h)


def loss(logits, target):
    """-1 is a missing annotation. -2 means deliberately absent. A zero index is valid."""
    good = target != -1
    take = torch.where(target == -2, logits.size(-1) - 1, target).clamp_min(0)
    ce = -F.log_softmax(logits.float(), -1).gather(-1, take.long()[..., None]).squeeze(-1)
    return ce.masked_fill(~good, 0.0).sum() / good.sum().clamp_min(1)


def indices(logits):
    """First tie in reading order, then shorter width. -2 means no ink."""
    winner = logits.argmax(-1)
    return torch.where(winner == logits.size(-1) - 1, -2, winner)


def decode(address):
    if address == -2:
        return None
    if address < 0:
        raise ValueError("Unrecognized address")
    return int(address // MAX_SPAN), int(address % MAX_SPAN + 1)
