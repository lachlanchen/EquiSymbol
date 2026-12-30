"""Read an unordered set of quotations under a part-recovery objective.

The only inputs are mark identities and the page reader's interval rates.
See evidence/stream-v1/reading-lists/method.md for the pruning and error bounds.
"""

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from scipy.special import roots_legendre

from .set_reading import Part, TAU

LIMIT = 4096
RULES = ("mode", "parts", "existence", "required")


class BudgetExceeded(ValueError):
    """The chosen workspace cannot establish the best nonempty size."""


@dataclass(frozen=True)
class Decision:
    ranking: tuple[Part, ...]  # Only as far as the largest requested action.
    sizes: dict[str, int]
    utility: tuple[float, ...]
    log_exact: dict[str, float]
    types: int
    mean: float
    total: float
    order: int
    pruned_bound: float
    lower: float
    margin: float

    def picks(self, rule="parts"):
        return tuple(
            sorted(self.ranking[: self.sizes[rule]], key=lambda a: (a.start, a.end))
        )


class Groups:
    """Adjacent prefix runs in a bounded suffix sort, with exact integer symbols."""

    def __init__(self, keys, rates):
        a = np.asarray(rates, dtype=np.float64)
        if a.ndim != 2 or min(a.shape) < 1 or len(keys) != a.shape[0]:
            raise ValueError("Provide one band row per glyph")
        n, w = a.shape
        if n > 4096 or w > 96:
            raise BudgetExceeded("Use no more than 4096 marks and 96 columns")
        if not np.isfinite(a).all() or a.min() < 0:
            raise ValueError("Invalid occurrence rate")
        # Reversing the rows puts the invalid tail above the diagonal.
        if np.triu(a[-min(n, w) :][::-1], 1).any():
            raise ValueError("An interval overruns the page")
        codes = {}
        ids = np.fromiter(
            (codes.setdefault(g, len(codes)) for g in keys), np.int32, count=n
        )
        w = min(w, n)
        columns = np.lib.stride_tricks.sliding_window_view(
            np.pad(ids, (0, w - 1), constant_values=-1), w
        )
        # Prefix doubling. After reaching distinct ranks, extra digits no
        # longer affect the order, though short prefixes still need grouping.
        rank = ids + 1
        span = 1
        while span < w and int(rank.max()) < n:
            halves = rank.astype(np.int64) * (n + 1)
            halves[:-span] += rank[span:]
            _, inverse = np.unique(halves, return_inverse=True)
            rank = inverse.ravel().astype(np.int32) + 1
            span *= 2
        # When digits are unique, rank order may be any order of the alphabet.
        self.order = np.argsort(rank, kind="stable")
        seq = columns[self.order]
        joined = np.zeros((w, n), dtype=np.bool_)
        joined[:, :-1] = np.logical_and.accumulate(seq[:-1] == seq[1:], axis=1).T
        self.joined = joined
        self.occurrences = a
        self.n = n
        v = a[self.order, :w].T.copy(order="C").ravel()
        edges = joined.ravel()
        run = np.diff(edges.astype(np.int8), prepend=np.int8(0))
        first = np.flatnonzero(run == 1)
        final = np.flatnonzero(run == -1)
        # Zero invalid entries have equal padding but cannot form a positive run.
        m = v.copy()
        m[1:][edges[:-1]] = 0.0
        m[first] += v[first + 1]
        long = final - first > 1
        for i, j in zip(first[long].tolist(), final[long].tolist(), strict=True):
            m[i] = math.fsum(v[i : j + 1])
        self.head = np.flatnonzero(m)
        self.mass = m[self.head]
        if not len(self.head) or not np.isfinite(self.mass).all():
            raise ValueError("The proposal has no finite positive support")

    def witness(self, index):
        length, row = divmod(int(self.head[index]), self.n)
        stop = row
        while self.joined[length, stop]:
            stop += 1
        if stop == row:
            start = int(self.order[row])
            return Part(
                start,
                start + length + 1,
                float(self.mass[index]),
                float(self.mass[index]),
                1,
            )
        js = self.order[row : stop + 1]
        x = self.occurrences[js, length]
        best = x.max()
        start = int(js[x == best].min())
        return Part(
            start,
            start + length + 1,
            float(self.mass[index]),
            float(best),
            int(np.count_nonzero(x)),
        )

    def leading(self):
        """At most one extra rank for the proof of exclusion."""
        a = self.mass
        indices = (
            np.arange(a.size)
            if a.size <= LIMIT + 1
            else np.argpartition(-a, LIMIT)[: LIMIT + 1]
        )
        return indices[np.argsort(-a[indices], kind="stable")]

    def winners(self, seq, count):
        if count == 0:
            return ()
        # A tie crossing the boundary of argpartition cannot be eliminated
        # by a strict upper bound. Check explicitly before tie resolution.
        if (
            len(seq) < len(self.mass)
            and self.mass[seq[count - 1]] <= self.mass[seq[-1]]
        ):
            raise BudgetExceeded("Too many equally probable quotations")
        stop = count
        while stop < len(seq) and self.mass[seq[stop - 1]] == self.mass[seq[stop]]:
            stop += 1
        candidates = [self.witness(i) for i in seq[:stop]]
        return tuple(
            sorted(candidates, key=lambda a: (-a.mass, a.start, a.end))[:count]
        )


@lru_cache(maxsize=128)
def _rule(order):
    x, w = roots_legendre(order)
    return (x + 1) * 0.5, w * 0.5


def _product(p, x):
    """Log product at all nodes. No denominator from a zero endpoint."""
    big = p > 0.125
    result = np.log(1.0 - p[big] + np.outer(x, p[big])).sum(axis=1)
    y = p[~big]
    if y.size:
        power = y.copy()
        moments = np.empty(17)
        moments[0] = 0.0
        for i in range(1, 17):
            moments[i] = power.sum() / i
            if i < 16:
                power *= y
        result -= np.polynomial.polynomial.polyval(1 - x, moments)
    return np.exp(result)


def integrate(p, leading, mu):
    bound = leading.size
    order = math.ceil((bound + math.expm1(1.0) * mu + 46.0) / 2)
    if order > LIMIT:
        raise BudgetExceeded("The list is too dispersed for this quadrature")
    x, w = _rule(order)
    weight = (2 * w) * _product(p, x)
    u = np.empty(bound)
    # Bound workspace even on very diffuse lists by carrying the prefix sum.
    carry = np.zeros_like(x)
    for j in range(0, bound, 128):
        piece = leading[j : j + 128, None]
        denom = (1 - piece) + piece * x
        sum_ = np.cumsum(piece / denom, axis=0) + carry
        exponent = np.arange(j + 1, j + 1 + len(piece))[:, None]
        u[j : j + len(piece)] = ((x**exponent) * sum_).dot(weight)
        carry = sum_[-1]
    return u, order


def select(keys, rates):
    """Return quotes and model utilities. An exception never means abstention."""
    groups = Groups(keys, rates)
    m = groups.mass
    p = -np.expm1(-m)
    probs = float(p.sum())
    total = math.fsum(m)
    top = groups.leading()
    leading = p[top]
    summed = np.cumsum(leading)
    ks = np.arange(1, len(top) + 1)
    lower = float(np.max(2 * summed / (ks + 1 + probs)))
    upper = 2 * summed / ks
    n_mode = int(np.count_nonzero(m > TAU))
    cut = np.flatnonzero(upper < lower - 1e-12)
    bound = max(n_mode, int(cut[0]) if len(cut) else len(top), 1)
    if bound > LIMIT:
        raise BudgetExceeded("Cannot exclude larger sets at the workspace limit")
    excluded = float(upper[bound]) if bound < len(top) else 0.0
    score, order = (
        (p.copy(), 0) if len(p) == 1 else integrate(p, leading[:bound], probs)
    )
    if not np.isfinite(score).all() or score.max() > 1 + 1e-10 or score.min() < 0:
        raise ArithmeticError("Expected F1 outside its range")
    empty = math.exp(-total)
    best = int(score.argmax()) + 1
    sizes = dict(
        mode=n_mode,
        parts=best if score[best - 1] > empty else 0,
        existence=best if total > TAU else 0,
        required=best,
    )
    values = np.concatenate(([empty], score))
    two = np.partition(values, -2)[-2:]
    ranking = groups.winners(top, max(sizes.values()))
    log_exact = {}
    for name, count in sizes.items():
        missing = max(0.0, total - math.fsum(m[top[:count]]))
        log_exact[name] = (
            math.fsum(math.log(t.chance) for t in ranking[:count]) - missing
        )
    return Decision(
        ranking,
        sizes,
        tuple(map(float, values)),
        log_exact,
        len(p),
        probs,
        total,
        order,
        excluded,
        lower,
        float(two[1] - two[0]),
    )
