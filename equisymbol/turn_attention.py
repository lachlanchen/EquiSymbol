"""Causal attention transport for follow-up questions on one visual stream.

One learned distribution lives on the original marks, even when a page
needs several overlapping views. The next step can only read the
preceding distribution. It has no access to its predecessor's labels.
"""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from . import window_reader as wb
from .phrase_reader import D, INTERVAL, Field

BREAKS = (-512, -256, -128, -64, -32, -16, 0, 16, 32, 64, 128, 256, 512)
SLOTS = len(BREAKS) + 1
WORDS = 8
MASK = -1.0e30


class Observed(NamedTuple):
    # One row per view. Only starts in the owned partition are legal.
    span: torch.Tensor
    first: torch.Tensor
    language: torch.Tensor
    word: torch.Tensor
    location: torch.Tensor
    preference: torch.Tensor
    origin: torch.Tensor
    legal: torch.Tensor


class Network(wb.Reader):
    """Reuse the full learned Joint reader with two extra projections."""

    def __init__(self, base):
        super().__init__(base)
        self.locate = nn.Linear(D, 1, bias=False)
        self.extend = nn.Sequential(
            nn.LayerNorm(3 * D),
            nn.Linear(3 * D, D),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(D, WORDS + SLOTS),
        )
        with torch.no_grad():
            nn.init.normal_(self.locate.weight, std=0.02)
            nn.init.normal_(self.extend[-1].weight[:WORDS], std=0.02)
            self.extend[-1].weight[WORDS:].zero_()
            self.extend[-1].bias.zero_()
            self.extend[-1].bias[:WORDS].fill_(-1.0)

    def forward(self, field: Field, bounds: torch.Tensor) -> Observed:
        body = self.base
        index, valid, glyph = body.features(field)
        x = body.context(field, index, glyph, 0)
        raw = body.pick(field, x, glyph, index, valid)
        i = torch.arange(index.size(1), device=x.device)[None, :]
        j = i - field.sizes[:, :1]
        owned = (j >= bounds[:, :1]) & (j < bounds[:, 1:])
        span = (
            raw.unflatten(1, (-1, INTERVAL))
            .float()
            .masked_fill(~owned[:, :, None], MASK)
        )
        # Keep the earlier reader's estimate at the most likely starting mark.
        best = span.detach().flatten(1).argmax(1, keepdim=True) // INTERVAL
        token = index.gather(1, best)
        proposal = x.gather(1, token[:, :, None].expand(-1, -1, D)).squeeze(1)
        w = torch.zeros(x.shape[:2], device=x.device, dtype=torch.float32)
        w.scatter_add_(1, index, (j < 0).float())
        query = (x * (w / field.sizes[:, :1]).unsqueeze(-1)).sum(1)
        joint = torch.cat((x[:, 0], query, proposal), -1)
        dec = self.decision(joint).float()
        output = self.extend(joint).float()
        evidence = self.locate(x).squeeze(-1).float().gather(1, index)
        return Observed(
            span,
            dec[:, 0],
            dec[:, 1:],
            output[:, :WORDS],
            evidence,
            4 * torch.tanh(output[:, WORDS:] * 0.25),
            j,
            owned,
        )


def move(previous, lengths, page, positions, beta, boundaries=None):
    """Return log ratios, integrating disjoint ranges by prefix differences.

    previous is padded [pages,capacity] and rows have mass one. page maps
    each view to one of these rows. positions contains original page indices,
    not indices relative to the current question or overlapping context.
    """
    if boundaries is None:
        boundaries = torch.as_tensor(BREAKS, device=previous.device)
    n = lengths[page, None, None]
    cut = torch.minimum((positions[:, :, None] + boundaries).clamp_min(0), n)
    cut = torch.cat(
        (torch.zeros_like(cut[:, :, :1]), cut, n.expand(-1, cut.size(1), -1)), 2
    )
    # Every row starts at 0. Counts have integer endpoints, even on a short page.
    prefix = F.pad(previous.cumsum(1), (1, 0))
    ids = cut + page[:, None, None] * prefix.size(1)
    mass = (
        prefix.flatten().index_select(0, ids.flatten()).reshape(cut.shape).diff(dim=-1)
    )
    weight = beta.exp()[:, None, :]
    note = (mass.clamp_min(0) * weight).sum(-1)
    uniform = (cut.diff(dim=-1) * weight).sum(-1) / n.squeeze(-1)
    return torch.log(note) - torch.log(uniform)


class Order(NamedTuple):
    owner: torch.Tensor  # view -> consecutive document index
    previous: torch.Tensor  # document -> earlier document index, -1 on a reset
    base: torch.Tensor  # view -> page location of local source mark zero
    length: torch.Tensor  # document -> count of source marks
    page: torch.Tensor  # one range, long enough for the longest document
    boundaries: torch.Tensor


def assemble(v, order):
    """Visit every original position exactly once, excluding duplicated context."""
    at = v.origin + order.base[:, None]
    extent = order.page.numel()
    site = at + extent * order.owner[:, None]
    src = torch.where(v.legal, v.location, 0.0)
    buf = src.new_zeros(len(order.length) * extent)
    buf.scatter_add_(0, site.masked_fill(~v.legal, 0).flatten(), src.flatten())
    evidence = buf.view(len(order.length), extent)
    result = evidence.masked_fill(order.page[None, :] >= order.length[:, None], MASK)
    return at, result


def movement(v, order, positions, logits, active):
    if not active:
        return torch.zeros_like(v.location)
    # No gradient through the past and no information from future turns.
    idx = torch.where(
        order.previous < 0,
        torch.arange(len(order.length), device=logits.device),
        order.previous,
    )
    last = logits.detach().softmax(1).index_select(0, idx)
    gain = move(
        last, order.length, order.owner, positions, v.preference, order.boundaries
    )
    return gain.masked_fill((order.previous[order.owner] < 0)[:, None], 0.0)


def marginal(v, prior, members, delta, targets):
    """One denominator for all intervals and answers in the physical word bank."""
    live = members >= 0
    ix = members.clamp_min(0)
    local = v.span.flatten(1)
    shift = prior + v.first - local.logsumexp(1)
    # A padded row has no legal start. Avoid undefined derivatives at log(0).
    starts = v.span.logsumexp(2)
    total = (starts + delta).masked_fill(~v.legal, MASK).logsumexp(1) + shift
    page = total[ix].masked_fill(~live, MASK).logsumexp(1)
    bank = (
        (v.word + prior[:, None])[ix].masked_fill(~live[:, :, None], MASK).logsumexp(1)
    )
    denominator = torch.cat((page[:, None], bank), 1).logsumexp(1)
    addr = targets.clamp_min(0)
    found = local.gather(1, addr) + delta.gather(1, addr // INTERVAL)
    gold = found.masked_fill(targets < 0, MASK).logsumexp(1) + shift
    ok = (targets >= 0).any(1)[ix] & live
    hit = gold[ix].masked_fill(~ok, MASK).logsumexp(1)
    return denominator, bank, hit


def objective(v, order, y, labels, motion):
    prior, members, targets, lang = y
    left, right, symbol, weight = labels.unbind(1)
    positions, attention = assemble(v, order)
    delta = movement(v, order, positions, attention, motion)
    normalization, word, copy = marginal(v, prior, members, delta, targets)
    chosen = word.gather(1, symbol.clamp_min(0)[:, None]).squeeze(-1)
    reward = torch.logaddexp(chosen.masked_fill(symbol < 0, MASK), copy)
    answer = (
        (normalization - reward).masked_fill(weight == 0, 0.0) * weight.float() * 0.5
    )
    q = order.page[None, :]
    visible = (q >= left[:, None]) & (q < right[:, None])
    good = attention.masked_fill(~visible, MASK).logsumexp(1)
    lens = (attention.logsumexp(1) - good).masked_fill(left < 0, 0.0)
    ll = F.cross_entropy(v.language[members[:, 0]], lang, reduction="none")
    return torch.stack((answer, lens, ll), 1)


def summary(v):
    """All quantities used by the online reader, without a reference answer.

    Each visual start needs only its total mass, its best endpoint and
    that endpoint's mass. Every possible endpoint gets the same factor.
    """
    top, end = v.span.max(2)
    z = v.span.flatten(1).logsumexp(1)
    values = torch.stack(
        (v.location, v.span.logsumexp(2) - z[:, None], top - z[:, None], end.float()), 2
    )
    return torch.cat((v.first[:, None], v.word, v.preference, values.flatten(1)), 1)
