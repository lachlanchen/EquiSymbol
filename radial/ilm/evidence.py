"""Marginalize a visual span reader over disjoint regions of the original ink.

Each region receives the probability of both endpoints landing inside it.
Keep the complement, including every answer which straddles a boundary.
No character IDs, punctuation rules or candidate renormalization are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, fsum
from numbers import Integral
from typing import Iterable

import numpy as np

from ..stream_horizon import Choice, Span, factors, suffix
from ..stream_folio import Folio, LIMIT


def regions(bounds: Iterable[tuple[int, int]], size: int) -> tuple[Span, ...]:
    """Half-open source intervals. Declared order is the stable tie breaker."""
    boxes = []
    for a, b in bounds:
        if (
            any(isinstance(x, bool) or not isinstance(x, Integral) for x in (a, b))
            or not 0 <= a < b <= size
        ):
            raise ValueError("Expected nonempty intervals inside the supplied page")
        boxes.append(Span(int(a), int(b) - int(a)))
    spatial = sorted(boxes, key=lambda box: box.start)
    if not boxes or any(x.stop > y.start for x, y in zip(spatial, spatial[1:])):
        raise ValueError("Expected at least one region and no overlaps")
    return tuple(boxes)


@dataclass(frozen=True)
class Selection:
    """Answer before text projection. Packet and ink identify the same source cells."""

    span: Span
    packet: bytes
    visual: Folio

    @classmethod
    def extract(cls, page, span):
        packet = span.pack()
        address, distance = Span.receive(packet)
        if address != span or any(distance):
            raise ArithmeticError("Damaged coordinate packet")
        return cls(span, packet, address.extract(page))


@dataclass(frozen=True)
class Measure:
    bounds: tuple[Span, ...]
    log_mass: tuple[float, ...]
    log_peak: tuple[float, ...]
    outside: float
    best: Choice
    containing: int | None

    def ranking(self, method="mass", *, baseline=None):
        if method == "peak":
            scores = self.log_peak
        elif method == "mass":
            scores = self.log_mass
        elif method == "lift":
            if not isinstance(baseline, Measure) or self.bounds != baseline.bounds:
                raise ValueError("Need a comparison on the same ordered intervals")
            scores = tuple(x - y for x, y in zip(self.log_mass, baseline.log_mass, strict=True))
        else:
            raise ValueError("Unknown evidence reduction")
        return tuple(sorted(range(len(scores)), key=lambda i: -scores[i]))


def measure(features, head, bounds, *, block=64):
    """Exact reduction with at most block conditional rows in memory.

    The leading start and final conditional probabilities share the floating
    point kernel of the unbounded reader. Reductions stay in log space even
    when a candidate is much less likely than the floating point floor.
    """
    if isinstance(block, bool) or not isinstance(block, Integral) or not 1 <= block <= 256:
        raise ValueError("Choose 1 to 256 starts per block")
    par = factors(features, head)
    a = par[0]
    n = len(a)
    if n > LIMIT:
        raise ValueError("Page exceeds one folio")
    spans = regions(bounds, n)
    owner = np.full(n, -1, np.int64)
    for i, s in enumerate(spans):
        owner[s.start : s.stop] = i
    mass = np.full(len(spans), -np.inf)
    peak = mass.copy()
    best = None
    # A region is contiguous. Only the rectangle bounded by its end can
    # contribute to the marginal. Suffix still normalizes over the whole row.
    for start in range(0, n, int(block)):
        stop = min(start + int(block), n)
        idx = np.arange(start, stop)
        end, origin = suffix(par, idx)
        end += a[start:stop, None]
        if origin != start:
            raise ArithmeticError("Unexpected suffix origin")
        u, v = divmod(int(end.argmax()), end.shape[1])
        choice = Choice(Span(start + u, 1 + v - u), float(end[u, v]))
        if best is None or choice.priority() < best.priority():
            best = choice
        for i in np.unique(owner[start:stop]):
            if i < 0:
                continue
            span = spans[i]
            lo = max(0, span.start - start)
            hi = span.stop - start
            tile = end[lo : min(hi, stop - start), lo:hi]
            top = tile.max()
            peak[i] = max(top, peak[i])
            subtotal = top + np.log(np.exp(tile - top).sum())
            mass[i] = np.logaddexp(mass[i], subtotal)
    inside = fsum(exp(float(v)) for v in mass)
    if not (np.isfinite(peak).all() and np.isfinite(mass).all() and inside <= 1 + 1e-10):
        raise ArithmeticError("Invalid mass on disjoint intervals")
    k = int(owner[best.span.start])
    contains = k if k >= 0 and best.span.stop <= spans[k].stop else None
    return Measure(
        spans, tuple(map(float, mass)), tuple(map(float, peak)), max(0.0, 1 - inside), best, contains
    )


@dataclass(frozen=True)
class Evidence:
    """Whole-region choice and unconstrained response to precisely the same input."""

    selected: Selection
    free: Selection
    order: tuple[int, ...]
    scores: Measure
    control: Measure | None


class Reader:
    """Bind a learned endpoint encoder to an external page layout."""

    def __init__(self, encoder):
        self.encoder = encoder

    def predict(self, question, page, bounds, *, method="mass", block=64):
        if not isinstance(question, Folio) or not isinstance(page, Folio):
            raise ValueError("Expected two glyph streams")
        fixed = tuple((s.start, s.stop) for s in regions(bounds, len(page)))
        if method not in ("mass", "peak", "lift"):
            raise ValueError("Unknown evidence reduction")
        q, p = question.strip_labels(), page.strip_labels()

        def read(erased):
            acts = self.encoder.measure(q, p, erased=erased)
            if len(acts) != len(page):
                raise ValueError("Changed number of physical addresses")
            return measure(acts, self.encoder.head, fixed, block=block)

        scores = read(False)
        control = read(True) if method == "lift" else None
        order = scores.ranking(method, baseline=control)
        return Evidence(
            Selection.extract(p, scores.bounds[order[0]]),
            Selection.extract(p, scores.best.span),
            order,
            scores,
            control,
        )
