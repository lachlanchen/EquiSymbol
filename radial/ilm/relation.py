"""A shared visual field and a whole pictured question, with two ordered answers.

All arrays refer to the original cell order. No segmentation of the question
into a prefix, a key and a command is needed. The stream keeps the RGBA data.
"""

from __future__ import annotations
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import ink, point
from .binding import Binding
from .point import WIDTH, GEOM, SAMPLE, LATENT, ROLES, MAX_SPAN

MAX_QUERY = 80
READ = 16
DIST = (1, 2, 4, 8, 16, 32)


def prompt(cells):
    if not 1 <= len(cells) <= MAX_QUERY:
        raise ValueError("Supply one to 80 question cells")
    return ink.bands(ink.shapes(cells), np.zeros(len(cells), np.int32))


def pack(layer, requests, limit=None):
    """Measure arbitrary mixtures of text, visual frames, tokens and photographs."""
    tapes = [layer.stream(item) for item in requests]
    if not tapes:
        raise ValueError("One or more prompts required")
    lengths = np.array([len(p) for p in tapes], np.int32)
    width = max(lengths) if limit is None else limit
    if not 1 <= min(lengths) <= max(lengths) <= width <= MAX_QUERY:
        raise ValueError("Question outside capacity")
    x = np.zeros((len(tapes), width, ink.SIZE), np.uint8)
    for i, t in enumerate(tapes):
        x[i, : len(t)] = prompt(t.cells)
    return tapes, x, lengths


class Eye(NamedTuple):
    pixels: torch.Tensor
    local: torch.Tensor
    vector: torch.Tensor
    nearby: torch.Tensor
    valid: torch.Tensor
    dark: torch.Tensor


def places(lines):
    """Compact monotone automatic row IDs, preserving padding."""
    ok = lines >= 0
    changes = F.pad(lines[:, 1:] != lines[:, :-1], (1, 0), value=False)
    return changes.long().cumsum(1).masked_fill(~ok, -1)


def linked(scores, lines, join=True, *, validate=True):
    groups = places(lines)
    count = groups.amax(-1) + 2
    return Binding(scores, groups, count if join else 1.0, validate=validate)


class Relation(nn.Module):
    """Shared mark encoder, soft global lookup, tied dilated filters, address heads."""

    def __init__(self):
        super().__init__()
        self.visual = point.Visual()
        self.neighbours = nn.Conv1d(WIDTH, LATENT, 3, padding=1)
        self.values = nn.Linear(WIDTH, READ)
        self.gist = nn.Linear(2 * WIDTH, 2 * READ)
        self.combine = nn.Linear(WIDTH + GEOM + 3 * READ + 8, WIDTH)
        self.norm = nn.LayerNorm(WIDTH)
        self.mix = nn.Conv1d(WIDTH, WIDTH, 3)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.gain = nn.Parameter(torch.ones(len(DIST), WIDTH))
        self.bias = nn.Parameter(torch.zeros(len(DIST), WIDTH))
        self.readout = nn.LayerNorm(WIDTH)
        self.code = nn.Linear(WIDTH, ROLES * MAX_SPAN)
        self.decline = nn.Linear(2 * WIDTH, ROLES)
        self.register_buffer("axes", point.frame().repeat(ROLES, 1, 1), persistent=False)

    def see(self, x, valid):
        pixels = x.float().masked_fill(~valid[..., None], 0) / 255.0
        dark = (pixels[..., :SAMPLE].amax(-1) > 0) & valid
        local, vector = self.visual(pixels)
        local = local * valid[..., None]
        h = self.neighbours(local.transpose(-1, -2)).transpose(-1, -2)

        def unit(y):
            return F.normalize(y.float(), dim=-1, eps=1e-4) * dark[..., None]

        return Eye(pixels, local, unit(vector), unit(h), valid, dark)

    def field(self, field, mask=None):
        raw = field.page
        if mask is not None:
            raw = raw.masked_fill(mask[..., None], 0)
        return self.see(raw, field.lines >= 0)

    def attend(self, view, request):
        b, g, k, _ = request.glyphs.shape
        if not 1 <= k <= MAX_QUERY:
            raise ValueError("Question outside capacity")
        n = view.pixels.size(-2)
        use = torch.arange(k, device=view.pixels.device)[None] < request.lengths.reshape(-1, 1)
        q = self.see(request.glyphs.flatten(0, 1), use)

        def match(page, key):
            return (
                torch.bmm(page, key.reshape(b, g * k, -1).transpose(1, 2))
                .view(b, n, g, k)
                .transpose(1, 2)
                .float()
            )

        sim = match(view.vector, q.vector)
        nearby = match(view.nearby, q.nearby)
        agree = 0.5 * (sim + nearby)
        valid = q.dark.view(b, g, 1, k)
        live = valid.any(-1)
        # Entirely erased questions yield zero matches, including for ties.
        w = F.softmax((10.0 * agree).masked_fill(~valid, -1e4), -1) * valid
        values = torch.bmm(w.flatten(0, 1), self.values(q.local)).view(b, g, n, READ)
        h = q.local.float()
        summary = torch.cat(
            (
                h.sum(1) / use.sum(1, keepdim=True).clamp_min(1),
                h.masked_fill(~use[..., None], -1.0e4)
                .amax(1)
                .masked_fill(~use.any(-1, keepdim=True), 0.0),
            ),
            -1,
        )
        gist = self.gist(summary).view(b, g, 1, 2 * READ)
        norm = request.lengths.float().clamp_min(1)[..., None]
        count = norm.expand(-1, -1, n)
        position = torch.arange(k, device=w.device).float().view(1, 1, 1, k) / norm[..., None]

        def peak(z):
            return z.masked_fill(~valid, -1.0e4).amax(-1) * live

        features = torch.stack(
            (
                peak(sim),
                peak(nearby),
                peak(agree),
                (w * sim).sum(-1),
                (w * nearby).sum(-1),
                w.amax(-1),
                (w * position).sum(-1),
                count / MAX_QUERY,
            ),
            -1,
        )
        return values, gist, features

    def describe(self, view, request):
        values, gist, features = self.attend(view, request)
        b, g, n, _ = values.shape
        image = torch.cat((view.local, view.pixels[..., SAMPLE:]), -1)
        both = torch.cat(
            (image[:, None].expand(-1, g, -1, -1), values, gist.expand(-1, -1, n, -1), features), -1
        )
        x = self.combine(both.flatten(0, 1))
        active = view.valid[:, None, :, None].expand(-1, g, -1, -1).reshape(b * g, n, 1)
        for level, step in enumerate(DIST):
            # A single convolution kernel operates at six spatial scales.
            y = (self.norm(x) * self.gain[level] + self.bias[level]) * active
            z = F.conv1d(y.transpose(1, 2), self.mix.weight, self.mix.bias, padding=step, dilation=step)
            x = x + self.project(F.silu(z.transpose(1, 2)))
        return self.readout(x).view(b, g, n, WIDTH) * view.valid[:, None, :, None]

    scores = point.Point.scores

    def read(self, view, lines, request):
        h = self.describe(view, request)
        return point.Reading(self.scores(h, lines), h)

    def forward(self, field, request):
        return self.read(self.field(field), field.lines, request)
