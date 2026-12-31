"""Choose a cutoff on fixed paired predictions with exact passage weights."""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
import math


@dataclass(frozen=True)
class Proposal:
    passage: str
    score: float
    correct: bool
    absent: bool


def partition(rows):
    items = defaultdict(lambda: ([], []))
    for r in rows:
        if not math.isfinite(r.score) or (r.absent and r.correct):
            raise ValueError("Invalid proposal")
        items[r.passage][int(r.absent)].append(r)
    return [p for p in items.values() if all(p)]


def midpoint(lo, hi):
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        raise ValueError("Threshold interval must have two ordered finite endpoints")
    x = float((Fraction.from_float(lo) + Fraction.from_float(hi)) / 2)
    return x if lo < x < hi else hi


def fit(rows, floor):
    """A proposed quotation survives iff score >= cutoff. Earlier ties win."""
    if not math.isfinite(floor):
        raise ValueError("Missing starting threshold")
    rows = list(rows)
    books = partition(rows)
    events = defaultdict(Fraction)
    pairs = promising = 0
    for pos, neg in books:
        size = len(pos) * len(neg)
        dx = Fraction(1, len(books) * size)
        pairs += size
        for yes in pos:
            if not yes.correct:
                continue
            for no in neg:
                if no.score < yes.score:
                    events[no.score] += dx
                    events[yes.score] -= dx
                    promising += 1
    value = sum((v for t, v in events.items() if t < floor), Fraction())
    curve = [(floor, value)]
    points = sorted({r.score for r in rows if r.score >= floor})
    for left, right in zip(points, points[1:]):
        value += events[left]
        curve.append((midpoint(left, right), value))
    # Above the last score no interval can receive credit. This cannot improve a maximum.
    assert value + (events[points[-1]] if points else 0) == 0
    best = max(curve, key=lambda item: item[1])
    return dict(
        rows=len(rows),
        passages=len({r.passage for r in rows}),
        mixed=len(books),
        pairs=pairs,
        intervals=promising,
        alternatives=len(curve),
        initial=floor,
        cutoff=best[0],
        before=float(curve[0][1]),
        after=float(best[1]),
        maxima=sum(v == best[1] for t, v in curve),
    ), curve


def verify(rows, summary, curve):
    """Count positive hits times negative rejections directly at every candidate."""
    floor = summary["initial"]
    scores = sorted(set(x.score for x in rows if x.score >= floor))
    assert curve and len(curve) == max(1, len(scores)) and curve[0][0] == floor
    groups = {}
    for r in rows:
        group = groups.setdefault(r.passage, [[], []])
        group[r.absent].append(r)
    data = []
    scale = 1
    for a, b in groups.values():
        if a and b:
            n = len(a) * len(b)
            scale = math.lcm(scale, n)
            data.append(([x.score for x in a if x.correct], [x.score for x in b], n))
    scale *= max(1, len(data))
    data = [(a, b, scale // (n * len(data))) for a, b, n in data]
    assert len(data) == summary["mixed"]
    optimum = -1
    for j, (t, v) in enumerate(curve):
        if j:
            assert scores[j - 1] < t <= scores[j]
        y = sum(sum(x >= t for x in a) * sum(x < t for x in b) * w for a, b, w in data)
        assert v.numerator * scale == y * v.denominator
        if y > optimum:
            optimum = y
            winner = t
    assert (
        summary["cutoff"] == winner
        and float(Fraction(optimum, scale)) == summary["after"]
    )
    return True
