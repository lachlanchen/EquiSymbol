"""Rank-only reweighting of candidate regions with a proof of when to stop.

See research/formal/VisualCompetition.lean. All operations on prior masses
after exponentiation are exact, including sums over ties and omitted sites.
"""

from __future__ import annotations
from itertools import groupby
from dataclasses import dataclass
import math
from typing import Callable, Sequence


def integers(energy: Sequence[float]) -> tuple[int, ...]:
    a = tuple(map(float, energy))
    if not a or not all(map(math.isfinite, a)):
        raise ValueError("Expected nonempty finite prior scores")
    top = max(a)
    ratios = [math.exp(z - top).as_integer_ratio() for z in a]
    if not all(n for n, _ in ratios):
        raise ValueError("Unrepresentable prior")
    common = max(d for _, d in ratios)
    return tuple(n * (common // d) for n, d in ratios)


def weight(p: int, a: int, b: int) -> int:
    return p * (a + b) * (a * a + b * b)


def check(w):
    if not len(w) or any(
        isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in w
    ):
        raise ValueError("Use positive integer weights")


def bounds(w, known):
    a = 0
    out = {}
    if any(
        isinstance(i, bool)
        or not isinstance(i, int)
        or not 0 <= i < len(w)
        or not math.isfinite(t)
        for i, t in known.items()
    ):
        raise ValueError("Invalid score or address")
    for _, block in groupby(sorted(known, key=known.get), key=known.get):
        members = list(block)
        b = a + sum(w[i] for i in members)
        for i in members:
            out[i] = (a, b)
        a = b
    return out


def masses(w: Sequence[int], scores: Sequence[float]) -> tuple[int, ...]:
    """Integer numerators, with common denominator sum(w)**4."""
    check(w)
    if len(scores) != len(w):
        raise ValueError("Supply all scores for an exact distribution")
    x = bounds(w, dict(enumerate(scores)))
    y = tuple(weight(w[i], *x[i]) for i in range(len(w)))
    if sum(y) != sum(w) ** 4:
        raise ArithmeticError("Mass loss")
    return y


def first(xs):
    return max(range(len(xs)), key=xs.__getitem__)


def certify(w: Sequence[int], known: dict[int, float]) -> int | None:
    """Return the unique guaranteed winner or None.

    If known is nonempty it must include at least one heaviest site.
    This is automatic with decreasing-weight acquisition.
    """
    check(w)
    if len(w) == 1:
        bounds(w, known)
        return 0
    t = sum(w)
    if not known:
        i, j = sorted(range(len(w)), key=w.__getitem__, reverse=True)[:2]
        return i if w[i] ** 4 > t**4 - (t - w[j]) ** 4 else None
    cells = bounds(w, known)
    if max(w[i] for i in cells) < max(w):
        raise ValueError("Read a heaviest region first")
    r = t - sum(w[i] for i in cells)

    def mass(i, x):
        a, b = cells[i]
        return weight(w[i], a + x, b + x)

    k = max(cells, key=lambda i: mass(i, 0))
    low = mass(k, 0)
    if r:
        biggest = max(p for j, p in enumerate(w) if j not in cells)
        if low <= t**4 - (t - biggest) ** 4:
            return None
    raised = mass(k, r)
    for j in cells:
        if j == k:
            continue
        if known[j] < known[k]:
            good = raised > mass(j, r)
        elif known[j] == known[k]:
            good = w[k] > w[j]
        else:
            good = low > mass(j, r)
        if not good:
            return None
    return k


@dataclass(frozen=True)
class Choice:
    index: int
    order: tuple[int, ...]
    scores: tuple[float, ...]
    strict: bool
    total: int

    def complete(self):
        if set(self.order) != set(range(self.total)) or not self.order:
            raise ValueError("Incomplete observations")
        d = dict(zip(self.order, self.scores, strict=True))
        return tuple(d[i] for i in range(len(self.order)))


def read(w: Sequence[int], acquire: Callable, *, batch: int = 8, stop=True) -> Choice:
    check(w)
    if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
        raise ValueError("Need a positive batch size")
    order = sorted(range(len(w)), key=w.__getitem__, reverse=True)
    seen = {}
    for start in range(0, len(w), batch):
        if stop:
            site = certify(w, seen)
            if site is not None:
                return Choice(site, tuple(seen), tuple(seen.values()), True, len(w))
        ids = order[start : start + batch]
        seen.update(zip(ids, map(float, acquire(ids)), strict=True))
    m = masses(w, [seen[i] for i in range(len(w))])
    winner = first(m)
    return Choice(
        winner, tuple(seen), tuple(seen.values()), m.count(m[winner]) == 1, len(w)
    )
