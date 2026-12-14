"""Ordered pairs of glyphs without a width cutoff or a transcription.
Each start probability bounds all extensions. Prefix and exhaustive searches
use the same float64 kernel on the exported endpoint tensors, even at ties.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
import numpy as np
from .stream_edges import signs, balanced, restore

ORDER = 64
CAP = ORDER**3
FACTORS = 6
BYTES = ORDER * FACTORS // 4
BLOCK = 4
RANK = 32
WIDTH = 96
FEATURES = 2 + 2 * RANK


@dataclass(frozen=True)
class Span:
    start: int
    length: int

    def __post_init__(self):
        if any(not isinstance(x, Integral) or isinstance(x, bool) for x in (self.start, self.length)):
            raise ValueError("Need integer coordinates")
        object.__setattr__(self, "start", int(self.start))
        object.__setattr__(self, "length", int(self.length))
        if self.start < 0 or self.length < 1 or self.stop > CAP:
            raise ValueError("Invalid interval")

    @property
    def stop(self):
        return self.start + self.length

    def pack(self):
        chunks = [
            balanced(signs(ORDER, (x // d) % ORDER))
            for x in (self.start, self.length - 1)
            for d in (ORDER**2, ORDER, 1)
        ]
        return np.packbits(np.concatenate(chunks)).tobytes()

    @classmethod
    def receive(cls, packet):
        if not isinstance(packet, bytes) or len(packet) != BYTES:
            raise ValueError("Need six complete factors")
        slab = np.unpackbits(np.frombuffer(packet, np.uint8)).reshape(FACTORS, 2 * ORDER)
        digits, delta = zip(*(restore(row, ORDER) for row in slab))

        def value(i):
            return (digits[i] * ORDER + digits[i + 1]) * ORDER + digits[i + 2]

        return cls(value(0), 1 + value(3)), delta

    def extract(self, page):
        from .stream_folio import Folio

        if not isinstance(page, Folio) or len(page) < self.stop:
            raise ValueError("Selected interval outside the supplied folio")
        return Folio(page.cells[self.start : self.stop]).strip_labels()


@dataclass(frozen=True)
class Choice:
    span: Span
    log_probability: float

    def priority(self):
        return -self.log_probability, self.span.start, self.span.length


@dataclass(frozen=True)
class Search:
    winner: Choice
    greedy: Choice
    first_four: Choice
    rows: int
    evaluated: int
    next_bound: float | None
    processed: int

    def verify(self, n):
        if not 1 <= self.rows <= n or not 1 <= self.evaluated <= self.processed <= n * self.rows:
            raise ArithmeticError("Invalid search accounting")
        if self.rows < n and (
            self.next_bound is None
            or not isfinite(self.next_bound)
            or self.next_bound >= self.winner.log_probability
        ):
            raise ArithmeticError("Missing a strict bound on omitted starts")
        if (self.rows == n) != (self.next_bound is None):
            raise ArithmeticError("Unexpected right frontier")
        if not self.winner.priority() <= self.first_four.priority() <= self.greedy.priority():
            raise ArithmeticError("Prefix objective decreased")
        for c in (self.winner, self.first_four, self.greedy):
            if c.span.stop > n or not isfinite(c.log_probability) or c.log_probability > 0:
                raise ArithmeticError("Invalid choice")
        return self


def lengths(head, n):
    head = np.asarray(head, np.float64)
    if head.shape != (WIDTH,) or not np.isfinite(head).all() or n <= 0:
        raise ValueError("Need all finite length logits")
    if n <= WIDTH:
        return head[:n]
    return np.r_[head, head[-1] + np.log(WIDTH / np.arange(WIDTH + 1, n + 1))]


def normalize(z):
    centered = z - z.max(axis=-1, keepdims=True)
    return centered - np.log(np.exp(centered).sum(axis=-1, keepdims=True))


def factors(features, head):
    f = np.asarray(features, np.float64)
    if f.ndim != 2 or f.shape[1] != FEATURES or not 1 <= len(f) <= CAP or not np.isfinite(f).all():
        raise ValueError("Supply one finite row per source glyph")
    return (
        normalize(f[:, 0]),
        f[:, 1],
        np.ascontiguousarray(f[:, 2 : 2 + RANK]),
        np.ascontiguousarray(f[:, 2 + RANK :]),
        lengths(head, len(f)),
    )


def suffix(params, indices):
    """Rows share a suffix of the passage. No square output tensor."""
    _, b, u, v, prior = params
    origin = int(indices.min())
    delta = np.arange(origin, len(b))[None] - indices[:, None]
    scores = b[None, origin:] + (u[indices] @ v[origin:].T) * (RANK**-0.5) + prior[delta]
    scores[delta < 0] = -np.inf
    return normalize(scores), origin


def solve(features, head, *, exhaust=False):
    params = factors(features, head)
    a = params[0]
    n = len(a)
    order = np.argsort(-a, kind="stable")
    best = prefix = greedy = None
    count = actual = 0
    for i in range(0, n, BLOCK):
        if not exhaust and best is not None and a[order[i]] < best.log_probability:
            break
        selected = order[i : i + BLOCK]
        end, origin = suffix(params, selected)
        count += int((n - selected).sum())
        actual += end.size
        winners = end.argmax(axis=-1)
        for k, left in enumerate(selected):
            j = int(winners[k])
            score = float(a[left] + end[k, j])
            if not isfinite(score) or score > a[left]:
                raise ArithmeticError("End row violated its start bound")
            c = Choice(Span(int(left), origin + j + 1 - int(left)), score)
            if best is None or c.priority() < best.priority():
                best = c
            if i == 0:
                if k == 0:
                    greedy = c
                prefix = best
        examined = i + len(selected)
    omitted = None if examined == n else float(a[order[examined]])
    return Search(best, greedy, prefix, examined, count, omitted, actual).verify(n)
