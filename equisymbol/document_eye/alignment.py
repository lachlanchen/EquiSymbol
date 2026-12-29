"""Locate the visible marks of a written reply on a photographed page.

Condition on length. A source can explain one drawn answer in many ways.
Sum all paths before deciding whether a particular location can be shown.
Probabilities refer to this path model, not to the truth of the words.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from math import log, exp
import unicodedata

import numpy as np

from .observe import K, LIMIT

MAX_REPLY = 192
LINKS = tuple((gap, -(gap - 1) * log(8.0)) for gap in (3, 2, 1))


def incoming(scores):
    """Log sum to every destination. A reversed array gives the backward step."""
    n = len(scores)
    out = np.full(n, -np.inf)
    if n > 4:
        out[4:] = np.logaddexp.accumulate(scores[:-4]) - log(16 * n)
    for gap, penalty in LINKS:
        if gap < n:
            np.logaddexp(out[gap:], scores[:-gap] + penalty, out=out[gap:])
    return out


def maximum(scores):
    """Log maximum with the earliest previous address on a tie."""
    n = len(scores)
    out = np.full(n, -np.inf)
    previous = np.full(n, -1, np.int32)
    if n > 4:
        far = scores[:-4]
        prefix = np.maximum.accumulate(far)
        first = np.r_[True, far[1:] > prefix[:-1]]
        previous[4:] = np.maximum.accumulate(np.where(first, np.arange(len(far)), 0))
        out[4:] = prefix - log(16 * n)
    for gap, penalty in LINKS:
        if gap < n:
            closer = scores[:-gap] + penalty
            win = closer > out[gap:]
            np.copyto(out[gap:], closer, where=win)
            np.copyto(previous[gap:], np.arange(n - gap, dtype=np.int32), where=win)
    return out, previous


def sumlog(x):
    top = x.max()
    return float(top + np.log(np.sum(np.exp(x - top))))


def infer(log_weights, log_likelihoods):
    """Compute log p(y|m), log P(best address path|y,m) and its site marginals.

    The law allows every nonempty increasing path of the supplied length.
    No beam, probability clipping or local independence of posterior positions.
    """
    log_weights = np.asarray(log_weights, dtype=np.float64)
    log_likelihoods = np.asarray(log_likelihoods, dtype=np.float64)
    m, n = log_likelihoods.shape
    if (
        not 0 < m <= min(n, MAX_REPLY)
        or n > LIMIT
        or log_weights.shape != (n,)
        or not np.isfinite(log_weights).all()
        or not np.isfinite(log_likelihoods).all()
    ):
        raise ValueError("Expected positive finite weights on an admissible canvas")
    alpha = np.empty((m, n), np.float64)
    back = np.empty((m, n), np.int32)
    vertex = log_likelihoods + log_weights
    alpha[0] = vertex[0]
    best = vertex[0]
    prior = log_weights
    for j in range(1, m):
        alpha[j] = vertex[j] + incoming(alpha[j - 1])
        prior = log_weights + incoming(prior)
        predecessor, back[j] = maximum(best)
        best = vertex[j] + predecessor
    normalizer = sumlog(alpha[-1])
    address = np.empty(m, np.int32)
    address[-1] = best.argmax()
    odds = np.empty(m, np.float64)
    beta = np.zeros(n, np.float64)
    for j in range(m - 1, -1, -1):
        i = address[j]
        odds[j] = alpha[j, i] + beta[i] - normalizer
        if j:
            beta = incoming((vertex[j] + beta)[::-1])[::-1]
            address[j - 1] = back[j, i]
    path = float(best[address[-1]] - normalizer)
    if (
        not np.all(np.diff(address) > 0)
        or address[0] < 0
        or not np.isfinite(odds).all()
        or np.max(odds) > 1e-8
        or path > np.min(odds) + 1e-8
    ):
        raise ArithmeticError("Inconsistent path law")
    return (
        normalizer - sumlog(prior),
        min(path, 0.0),
        address,
        np.minimum(np.exp(odds), 1.0),
    )


@dataclass(frozen=True)
class Trace:
    # Indices in the original payload, including positions skipped by layout.
    offsets: tuple[int, ...]
    addresses: tuple[int, ...] = ()
    # A value is the conditional probability of a site AND a visual emission.
    support: tuple[float, ...] = ()
    log_mass: float | None = None
    log_path: float | None = None
    reason: str | None = None

    @property
    def sites(self):
        return tuple(
            a for a, w in zip(self.addresses, self.support, strict=True) if w >= 0.5
        )

    @property
    def missing(self):
        return tuple(
            j
            for i, j in enumerate(self.offsets)
            if not self.support or self.support[i] < 0.5
        )

    @property
    def full(self):
        return bool(self.offsets and not self.missing and self.reason is None)

    @property
    def fraction(self):
        return len(self.sites) / max(1, len(self.offsets))

    def rank(self):
        if self.log_mass is None:
            return -1.0, -np.inf
        return self.fraction, self.log_mass / len(self.offsets)

    def record(self):
        return dict(
            **asdict(self),
            sites=self.sites,
            missing=self.missing,
            fraction=self.fraction,
            full=self.full,
            path_p=exp(self.log_path) if self.log_path is not None else None,
        )


def symbol(ch):
    return unicodedata.normalize("NFKC", ch).lower()


@lru_cache(maxsize=4)
def alias_map(labels):
    keys = {}
    columns = []
    for x in labels:
        if not isinstance(x, str) or len(x) != 1:
            raise ValueError("Invalid representative")
        key = symbol(x)
        columns.append(keys.setdefault(key, len(keys)))
    return keys, np.asarray(columns, np.int32)


class Evidence:
    """A normalized optical law for each site, built once per page."""

    def __init__(self, marks, labels):
        self.keys, columns = alias_map(tuple(labels))
        self.other = len(self.keys)
        n = len(marks)
        if not self.other or marks.ndim != 2 or marks.shape[1] < 2 * K or n > LIMIT:
            raise ValueError("Invalid marks")
        directions = marks[:, :K]
        if (
            not np.isfinite(directions).all()
            or np.any((directions < -1) | (directions >= len(columns)))
            or np.any(directions != np.floor(directions))
        ):
            raise ValueError("Invalid optical direction")
        self.indices = np.r_[columns, self.other][directions.astype(np.int32)]
        weights = marks[:, K : 2 * K].astype(np.float64)
        total = weights.sum(axis=1, keepdims=True)
        if not np.isfinite(total).all() or np.any(total <= 0) or np.any(weights < 0):
            raise ValueError("Invalid optical probabilities")
        self.weights = weights / total
        self.n = n

    def match(self, characters, probability, *, complete=True):
        offset = tuple(
            i for i, ch in enumerate(characters) if ch is None or not ch.isspace()
        )
        m = len(offset)
        if not complete:
            return Trace(offset, reason="incomplete")
        if not m:
            return Trace(offset, reason="empty")
        if m > MAX_REPLY:
            return Trace(offset, reason="length")
        if m > self.n:
            return Trace(offset, reason="short_page")
        relevance = np.asarray(probability, dtype=np.float64)
        if (
            relevance.shape != (self.n,)
            or not np.isfinite(relevance).all()
            or np.any((relevance < 0) | (relevance > 1))
        ):
            raise ValueError("Invalid membership")
        omega = np.log1p(relevance * 255) - log(256.0)
        ids = np.array(
            [
                self.keys.get(symbol(characters[j]), self.other)
                if characters[j] is not None
                else self.other
                for j in offset
            ],
            np.int32,
        )
        unique, rev = np.unique(ids, return_inverse=True)
        # Aggregate every optical route for a normalized identity, including ties.
        masses = np.array(
            [np.sum(self.weights * (self.indices == v), axis=1) for v in unique]
        )
        visual = (63 / 64) * masses[rev]
        observed = visual + 1 / (64 * (self.other + 1))
        value, path, a, marginal = infer(omega, np.log(observed))
        which = (np.arange(m), a)
        share = marginal * visual[which] / observed[which]
        share[ids == self.other] = 0.0
        return Trace(
            offset,
            tuple(map(int, a)),
            tuple(map(float, share)),
            float(value),
            float(path),
        )


def verify_ink(frame, trace):
    """Create a transparent, inspectable record of the matching page cells."""
    from radial.stream_folio import png
    from radial.ilm.tokens import lexicon
    from equisymbol.visible_reply import Carrier
    from equisymbol.visual_dialogue import print_run
    from .runtime import overview, verify

    frame.validate()
    data = trace.record()
    boxes = frame.boxes[list(trace.sites)].tolist()
    data["rectangles"] = boxes
    assets = {}
    if trace.sites:
        visible = frame.take(trace.sites)
        payload = Carrier.make(lexicon(), visible).payload
        paint, cuts = print_run.proof(visible)
        display = png(paint)
        verify(payload, display, cuts, visible)
        data["cuts"] = [list(v) for v in cuts]
        assets = {
            "marks.eqg": payload,
            "marks.png": display,
            "matches.png": png(overview(frame.picture, boxes)),
        }
    return data, assets
