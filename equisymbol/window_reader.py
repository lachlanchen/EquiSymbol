"""Compete for one contiguous answer across a whole stream of marks.

A context can overlap, an answer address cannot. All learned scores operate on
the existing visual phrase and pixel representation. No decoded string enters
the decision, including the choice of operating threshold.
"""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .phrase_reader import INTERVAL, D, Field
from .phrase_runs import LIMIT

QUESTION = 256  # The earlier short-passage release includes 212-mark questions.
PAGE = 4096
OVERLAP = 2 * INTERVAL - 1


@dataclass(frozen=True)
class Window:
    origin: int
    end: int
    first: int
    stop: int

    @property
    def bounds(self):
        """Local half-open start range in the passage part of the view."""
        return self.first - self.origin, self.stop - self.origin

    @property
    def size(self):
        return self.end - self.origin

    def address(self, start: int, stop: int):
        if (
            not self.first <= start < self.stop
            or not 0 < stop - start <= INTERVAL
            or stop > self.end
        ):
            raise ValueError("Interval is outside this view's partition")
        return (start - self.origin) * INTERVAL + stop - start - 1


def windows(n: int, q: int) -> tuple[Window, ...]:
    """Cover a passage without consulting any text, detections beyond its size, or answer."""
    if type(n) is bool or type(q) is bool:
        raise ValueError("Expected two mark counts")
    n, q = operator.index(n), operator.index(q)
    if not 1 <= n <= PAGE or not 1 <= q <= QUESTION:
        raise ValueError(
            f"Expected 1–{PAGE} passage marks and 1–{QUESTION} question marks"
        )
    width = LIMIT - q
    if n <= width:
        return (Window(0, n, 0, n),)
    delta = n - width
    step = width - OVERLAP
    hops = (delta + step - 1) // step
    bases = [(i * delta) // hops for i in range(hops + 1)]
    edges = [0]
    for left, right in zip(bases, bases[1:]):
        last = left + width - (INTERVAL - 1)
        # Both contexts expose every legitimate end in [right,last).
        edges.append((last + right) // 2)
    edges.append(n)
    return tuple(
        Window(x, x + width, edges[i], edges[i + 1]) for i, x in enumerate(bases)
    )


class Reading(NamedTuple):
    logits: torch.Tensor
    strength: torch.Tensor
    language: torch.Tensor


class Reader(nn.Module):
    """Read an ordinary band of intervals and predict the local log evidence."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base
        self.decision = nn.Sequential(
            nn.LayerNorm(D * 3),
            nn.Linear(D * 3, D),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(D, 3),
        )
        nn.init.normal_(self.decision[-1].weight, std=0.02)
        nn.init.zeros_(self.decision[-1].bias)

    def forward(self, field: Field, bounds: torch.Tensor) -> Reading:
        reader = self.base
        owner, valid, cells = reader.features(field)
        x = reader.context(field, owner, cells, 0)
        raw = reader.pick(field, x, cells, owner, valid)
        i = torch.arange(owner.size(1), device=x.device)[None, :]
        offset = i - field.sizes[:, :1]
        owned = (offset >= bounds[:, :1]) & (offset < bounds[:, 1:])
        scores = (
            raw.unflatten(1, (-1, INTERVAL))
            .masked_fill(~owned[:, :, None], -torch.inf)
            .flatten(1)
        )
        # Candidate state at the proposed start. The argmax is a read-only address.
        start = scores.detach().argmax(1, keepdim=True) // INTERVAL
        token = owner.gather(1, start)
        proposal = x.gather(1, token[:, :, None].expand(-1, -1, D)).squeeze(1)
        # Mean contextual phrase at a uniformly chosen question mark.
        w = torch.zeros(x.shape[:2], device=x.device, dtype=torch.float32)
        w.scatter_add_(1, owner, (offset < 0).float())
        wt = w / field.sizes[:, :1]
        mean = (x * wt.unsqueeze(-1)).sum(1)
        y = self.decision(torch.cat((x[:, 0], mean, proposal), dim=-1)).float()
        return Reading(scores, y[:, 0], y[:, 1:])


def objective(r: Reading, log_prior, members, target, lang, *, joint: bool):
    """Per document loss with or without conditioning on at most one active view.

    members[i,k] indexes a real view or -1. target[j,l] indexes one exact
    local alternative in the full question + view band, or -1. Every alternative
    has a unique owner. Missing rows must not backpropagate log(0).
    """
    if members.ndim != 2 or target.ndim != 2 or not min(members.shape + target.shape):
        raise ValueError("Expected a nonempty, padded set of views and alternatives")
    if (
        r.logits.ndim != 2
        or r.logits.size(0) != target.size(0)
        or log_prior.shape != r.strength.shape
    ):
        raise ValueError("Local scores must align with all views")
    s = r.strength + log_prior
    active = members >= 0
    ix = members.clamp_min(0)
    support = s[ix].masked_fill(~active, -torch.inf)
    if joint:
        den = torch.logsumexp(F.pad(support, (1, 0)), dim=1)
    else:
        # Independent binary decisions. Probability of zero fires, or of
        # exactly one successful view and no other fires.
        den = F.softplus(support).sum(1)
    hit = r.logits.gather(1, target.clamp_min(0))
    part = hit.masked_fill(target < 0, -1e30).logsumexp(1) - r.logits.logsumexp(1)
    positive = target.ge(0).any(1)[ix] & active
    num = (support + part[ix]).masked_fill(~positive, -1e30).logsumexp(1)
    nll = den - torch.where(positive.any(1), num, 0.0)
    language = F.cross_entropy(r.language[ix[:, 0]], lang, reduction="none")
    return nll, language


def summarize(r: Reading):
    """A constant-size, ordered summary per view suffices for exact MAP."""
    mode, index = r.logits.max(1)
    return torch.stack(
        [
            index.float(),
            mode - r.logits.logsumexp(1),
            r.strength,
            *r.language.unbind(1),
        ],
        1,
    )


@dataclass(frozen=True)
class Quote:
    left: int
    right: int
    view: int
    language: int
    log_odds: float
    probability: float
    empty: float
    conditional: float

    def accepted(self, cuts):
        if len(cuts) != 2 or not all(math.isfinite(c) for c in cuts):
            raise ValueError("Expected a finite threshold for each visual language")
        return self.log_odds >= cuts[self.language]


def combine(plan, q, values):
    """Combine local conditional modes on the host without exponentiating large logits."""
    if not plan or tuple(plan) != windows(plan[-1].stop, q):
        raise ValueError("Unexpected collection of windows")
    evidence = []
    choices = []
    language = None
    n = plan[-1].stop
    for k, (window, record) in enumerate(zip(plan, values, strict=True)):
        raw, local, strength, en, zh = map(float, record)
        if (
            not all(map(math.isfinite, (raw, local, strength, en, zh)))
            or raw != int(raw)
            or local > 1e-5
        ):
            raise ArithmeticError("Invalid view score")
        if language is None:
            language = int(zh > en)
        relative, length = divmod(int(raw), INTERVAL)
        start = relative - q + window.origin
        end = start + length + 1
        window.address(start, end)
        a = strength + math.log((window.stop - window.first) / n)
        evidence.append(a)
        choices.append((a + min(local, 0.0), -k, start, end))

    def logsum(logits):
        maximum = max(logits)
        return maximum + math.log(math.fsum(math.exp(x - maximum) for x in logits))

    log_odds, k, left, right = max(choices)
    total = logsum([0.0, *evidence])
    return Quote(
        left,
        right,
        -k,
        language,
        log_odds,
        math.exp(log_odds - total),
        math.exp(-total),
        math.exp(log_odds - logsum(evidence)),
    )
