"""Resolve numerical references across overlapping looks at a printed page.

A quantity is attached to its physical start. Multiple looks at one digit
never produce two operands. Distinct occurrences with the same value may be
used together. The coordinate features are the only difference between fits.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import number_places as grammar
from .phrase_reader import Block, D, INTERVAL, Field, LOCAL


MASK = -1.0e30
PAIR = 48


class Scene(NamedTuple):
    # Each row of page is a document, containing one or more owned views.
    page: torch.Tensor
    # Local view index per place. Negative for missing.
    view: torch.Tensor
    # Indices within that view's concatenated question and passage
    start: torch.Tensor
    end: torch.Tensor
    rank: torch.Tensor
    percent: torch.Tensor


class Reading(NamedTuple):
    log_kind: torch.Tensor
    log_view: torch.Tensor
    log_quote: torch.Tensor
    log_literal: torch.Tensor
    log_address: torch.Tensor
    log_complement: torch.Tensor
    log_total: torch.Tensor
    log_gap: torch.Tensor


def normalized(x, valid):
    """Zero mass on an empty branch. Its parent probability must be zero."""
    a = x.float().masked_fill(~valid, MASK)
    return a.log_softmax(-1).masked_fill(~valid, MASK)


def gather(x, index):
    return x.index_select(0, index.flatten()).reshape(*index.shape, x.size(-1))


class Reader(nn.Module):
    def __init__(self, base, *, order):
        super().__init__()
        self.base = base
        self.order = bool(order)
        self.coordinate = nn.Linear(grammar.ORDER_DIM, D, bias=False)
        self.combine = nn.Sequential(
            nn.LayerNorm(2 * D + 2 * LOCAL),
            nn.Dropout(0.1),
            nn.Linear(2 * D + 2 * LOCAL, D),
        )
        self.viewpoint = nn.Sequential(
            nn.LayerNorm(3 * D),
            nn.Dropout(0.1),
            nn.Linear(3 * D, D),
        )
        self.spot = nn.Embedding(grammar.MAXIMUM, D)
        self.turn = nn.Embedding(16, D)
        self.focus = nn.Parameter(torch.empty(1, 1, D))
        self.pre = nn.LayerNorm(D)
        self.read = nn.ModuleList([Block(), Block()])
        self.drop = nn.Dropout(0.1)
        self.operation = nn.Linear(D, 6)
        self.location = nn.Linear(D, 1)
        self.count = nn.Linear(D, grammar.LITERALS)
        self.point = nn.Linear(D, 4)
        self.address = nn.Linear(D, 4 * PAIR)
        with torch.no_grad():
            for v in (self.focus, self.spot.weight, self.turn.weight):
                nn.init.normal_(v, std=0.02)

    def forward(self, field: Field, bounds, scene: Scene):
        body = self.base
        ix, valid, glyph = body.features(field)
        x = body.context(field, ix, glyph, 0)
        score = body.pick(field, x, glyph, ix, valid)
        u = torch.arange(ix.size(1), device=x.device)[None, :]
        j = u - field.sizes[:, :1]
        legal = (j >= bounds[:, :1]) & (j < bounds[:, 1:])
        raw = (
            score.float()
            .unflatten(1, (-1, INTERVAL))
            .masked_fill(~legal[..., None], MASK)
        )
        quote = F.log_softmax(raw.flatten(1), -1)

        # Each window contributes a question summary and its strongest extract.
        best = quote.detach().argmax(1, keepdim=True) // INTERVAL
        suggestion = gather(
            x.flatten(0, 1),
            ix.gather(1, best)[:, 0]
            + torch.arange(len(ix), device=x.device) * x.size(1),
        )
        w = torch.zeros(x.shape[:2], device=x.device, dtype=torch.float32)
        w.scatter_add_(1, ix, (j < 0).float())
        prompt = (x * (w / field.sizes[:, :1])[..., None]).sum(1)
        overview = self.viewpoint(torch.cat([x[:, 0], prompt, suggestion], -1))
        member, view, left, right, rank, percent = scene
        b, nw = member.shape
        n = view.size(1)
        wh = gather(overview, member.clamp_min(0)) + self.turn.weight[:nw]
        ok = view >= 0
        show = member.gather(1, view.clamp_min(0)).clamp_min(0)

        def locate(offset):
            k = show * ix.size(1) + offset
            visual = gather(glyph.flatten(0, 1), k)
            group = ix.flatten().index_select(0, k.flatten()).reshape_as(k)
            semantic = gather(x.flatten(0, 1), show * x.size(1) + group)
            return torch.cat([semantic, visual], -1)

        places = self.combine(torch.cat([locate(left), locate(right)], -1))
        rank = rank if self.order else torch.zeros_like(rank)
        places = places + self.spot.weight[:n] + self.coordinate(rank)
        all_views = member >= 0
        start = self.focus.expand(b, -1, -1)
        evidence = self.pre(torch.cat((start, wh, places), 1))
        keep = torch.cat([torch.ones_like(all_views[:, :1]), all_views, ok], 1)
        for layer in self.read:
            evidence = layer(evidence, keep[:, None, None, :])
        page, views, eyes = self.drop(evidence).split([1, nw, n], dim=1)
        page = page.squeeze(1)
        log_view = normalized(self.location(views).squeeze(-1), all_views)

        # The pair energies are symmetric even though each legal action is
        # represented only in the strict upper triangle.
        scalar = self.point(eyes).float()
        one, rest, add, diff = scalar.unbind(-1)
        terms = self.address(eyes).view(b, n, 2, 2, PAIR).permute(2, 3, 0, 1, 4)
        a, z = terms.unbind(1)
        link = (a @ z.transpose(-1, -2)).float()
        link = (link + link.transpose(-1, -2)) * (0.5 / PAIR**0.5)
        pair = (ok[:, :, None] & ok[:, None, :]).triu(1).flatten(1)

        def pairs(score, h):
            logits = h + score[:, :, None] + score[:, None, :]
            return normalized(logits.flatten(1), pair)

        complement = percent & ok
        two = pair.any(1)
        always = all_views[:, 0]
        branches = torch.stack(
            [always, always, ok.any(1), complement.any(1), two, two], 1
        )
        return Reading(
            normalized(self.operation(page), branches),
            log_view,
            quote,
            F.log_softmax(self.count(page).float(), -1),
            normalized(one, ok),
            normalized(rest, complement),
            pairs(add, link[0]),
            pairs(diff, link[1]),
        )


def objective(reading, scene, targets, amounts, labels):
    """Marginal score, including the possibility of overlapping explanations."""
    logkind, logview, quotes, literals, points, remaining, plus, minus = reading
    a = (
        quotes.gather(1, targets.clamp_min(0))
        .masked_fill(targets < 0, MASK)
        .logsumexp(1)
    )
    owner = scene.page
    cond = a[owner.clamp_min(0)].masked_fill(owner < 0, MASK)
    quoted = (logview + cond).logsumexp(1)
    slots = torch.arange(grammar.LITERALS, device=points.device) * grammar.SCALE
    left = amounts[:, :, None]
    right = amounts[:, None, :]

    # The inference and training grammar use the same int64 fixed-point unit.
    def mass(s, v):
        return s.masked_fill(v != labels[:, None], MASK).logsumexp(1)

    logpass = torch.stack(
        [
            quoted,
            mass(literals, slots[None, :]),
            mass(points, amounts),
            mass(remaining, grammar.PERCENT - amounts),
            mass(plus, (left + right).flatten(1)),
            mass(minus, (left - right).abs().flatten(1)),
        ],
        1,
    )
    return -(logkind + logpass).logsumexp(1)
