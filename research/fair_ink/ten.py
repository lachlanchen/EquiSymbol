"""Certify the stationarity tolerance without relying on floating-point logarithms.

Every quantity used in a comparison is rational, including both endpoints
of each square-root enclosure. We retain only aggregate counts publicly.
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import isqrt

from . import oracle

SCALE = 1 << 80
RESIDUAL = F(1, 10**10)
TOL = F(1, 10**8)


def enclosure(x):
    floor = isqrt((x.numerator * SCALE * SCALE) // x.denominator)
    a = F(floor, SCALE)
    b = a + F(1, SCALE)
    assert a >= 0 and a * a <= x < b * b
    return a, b


def evaluate(counts, groups, q):
    """Exact normalized projection of one binary64-fit probability vector."""
    if not (
        1 <= sum(counts) <= 10
        and min(counts) >= 1
        and len(counts) == len(q)
        and len(groups) == 4
    ):
        raise ValueError("Require up to ten positive votes and four partitions")
    p = [F(x, sum(counts)) for x in counts]
    total = sum(map(F, q))
    predicted = [F(value) / total for value in q]
    assert min(predicted) > 0 and sum(predicted) == sum(p) == 1
    lo = [x / y for x, y in zip(p, predicted, strict=True)]
    hi = lo.copy()
    for level in groups:
        assert len(level) == len(q)
        for group in set(level):
            ids = [j for j, k in enumerate(level) if k == group]
            P = sum(p[j] for j in ids)
            Q = sum(predicted[j] for j in ids)
            a, b = enclosure((3 + 2 * P) / (5 * Q))
            d, e = enclosure(2 * P / (5 * Q))
            for j in ids:
                lo[j] += (P * a + (1 - P) * d) / 8
                hi[j] += (P * b + (1 - P) * e) / 8
    gap = max(hi) - min(lo)
    if gap > RESIDUAL:
        raise ArithmeticError("Uncertified marginal residual")
    d = gap * len(q) / (2 * min(p))
    strict = 0
    unresolved = 0
    for j, k in combinations(range(len(p)), 2):
        if p[j] != p[k]:
            assert (p[j] - p[k]) * (predicted[j] - predicted[k]) > 0
            strict += 1
        diff = abs(predicted[j] - predicted[k])
        if abs(diff - TOL) <= 2 * d:
            unresolved += 1
        assert (diff > TOL) == (abs(q[j] - q[k]) > oracle.TOL)
    return gap, d, strict, unresolved


@lru_cache(maxsize=16384)
def checked(counts, groups):
    r = oracle.optimum(counts, groups)
    return evaluate(counts, groups, r["q"])


class Check:
    def __init__(self):
        self.histories = self.strict = self.uncertain = self.pairs = 0
        self.gap = self.radius = F(0)

    def add(self, paths, tables):
        # Build histories independently by grouping word occurrences at each depth.
        for depth in range(max(map(len, paths))):
            labels = {}
            for path in paths:
                if depth < len(path):
                    labels.setdefault(path[:depth], []).append(path[depth])
            for votes in labels.values():
                if len(set(votes)) <= 1:
                    continue
                ids = sorted(set(votes), key=lambda a: (-votes.count(a), a))
                counts = tuple(votes.count(j) for j in ids)
                singleton = tuple(range(len(ids)))
                choices = [(singleton,) * 4]
                for name in ("physical", "shuffle"):
                    rows = []
                    for level in tables[name]:
                        values = [int(level[a]) for a in ids]
                        rows.append(tuple(values.index(t) for t in values))
                    choices.append((*rows, singleton))
                for groups in choices:
                    gap, d, strict, uncertain = checked(counts, groups)
                    self.histories += 1
                    self.pairs += len(ids) * (len(ids) - 1) // 2
                    self.strict += strict
                    self.gap = max(self.gap, gap)
                    self.radius = max(self.radius, d)
                    self.uncertain += uncertain

    def summary(self):
        return dict(
            histories_over_three_groupings=self.histories,
            unordered_pairs=self.pairs,
            strict_order_verified=self.strict,
            maximum_marginal_gap_upper=str(self.gap),
            maximum_action_error_upper=str(self.radius),
            tolerance="1/100000000",
            potentially_ambiguous=self.uncertain,
            sqrt_bits=80,
        )
