"""Choose a fixed-size subset of a physical page by exact fractional ordering.

The inputs are two nonnegative weight vectors over the same N sites, each with
one last slack bin. Binary weights are interpreted as supplied and normalised by
their exact sums. Only the exposed image sites can be removed.
"""

from dataclasses import dataclass
from math import gcd, isfinite

import numpy as np


@dataclass(frozen=True)
class Removal:
    keep: tuple[int, ...]
    numerator: int
    denominator: int
    separation: int | None
    rounds: int

    @property
    def risk(self):
        return self.numerator / self.denominator

    def record(self):
        return dict(
            keep=list(self.keep),
            numerator=str(self.numerator),
            denominator=str(self.denominator),
            gap=None if self.separation is None else str(self.separation),
            steps=self.rounds,
        )


def integers(raw):
    x = np.asarray(raw)
    if (
        x.ndim != 1
        or len(x) < 2
        or x.dtype.kind != "f"
        or x.dtype.itemsize > 8
        or not np.isfinite(x).all()
        or np.any(x < 0)
    ):
        raise ValueError(
            "Expected nonnegative finite binary weights with one remainder"
        )
    # Convert each column separately. Every denominator is a power of two.
    ratios = [u.as_integer_ratio() for u in x.tolist()]
    scale = max(k for _, k in ratios)
    nums = [i * (scale // k) for i, k in ratios]
    unit = gcd(*nums)
    if unit == 0:
        raise ValueError("Zero measure")
    return [v // unit for v in nums]


def minimum(response, mass, budget):
    """Global minimum for the two supplied measures, preserving order and ties.

    Stop only when the true linear objective at the current ratio cannot
    descend any further. In the linear minimisation the kept sites are those
    with the greatest scores. A score tie favours the earlier site.
    """
    b, m = integers(response), integers(mass)
    n = len(m) - 1
    if (
        len(b) != len(m)
        or not isinstance(budget, int)
        or isinstance(budget, bool)
        or not 1 <= budget <= n
    ):
        raise ValueError("Incompatible number of page sites")
    if m[n] == 0 and sum(x == 0 for x in m[:-1]) >= budget:
        raise ValueError("Some admissible subsets have zero reserve")
    B, M = sum(b), sum(m)
    if budget == n:
        return Removal(tuple(range(n)), 0, 1, None, 0)
    slots = range(n)
    # At a candidate ratio f/r (in native units), origin-conditioned costs
    # in the two integer columns have a common positive multiplier.
    f, r = 0, 1
    for t in range(1, 65):
        price = [x * r + y * f for x, y in zip(b[:-1], m[:-1], strict=True)]
        order = sorted(slots, key=price.__getitem__, reverse=True)
        kept = order[:budget]
        u = B - b[n] - sum(b[i] for i in kept)
        v = m[n] + sum(m[i] for i in kept)
        if v <= 0 or u < 0:
            raise ArithmeticError("Invalid subset")
        if u * r == v * f:
            top = price[order[budget - 1]]
            other = price[order[budget]]
            # Report the gap recomputed using this returned set's integer
            # reserve, even if the previous set had the same optimal ratio.
            gap, rem = divmod((top - other) * v, r)
            if rem or gap < 0:
                raise ArithmeticError("Inconsistent boundary")
            return Removal(tuple(sorted(kept)), u * M, v * B, gap, t)
        if t > 1 and u * r > v * f:
            raise ArithmeticError("Non-descending update")
        f, r = u, v
    raise ArithmeticError("No certificate in 64 refinements")


def certificate(response, mass, solution):
    """Check an external solution in linear time, including every tie.

    The optimality condition uses each candidate's own discarded totals, so
    the check does not need to replay its starting guess or iteration count.
    """
    b, m = integers(response), integers(mass)
    sites = len(m) - 1
    keep = solution.keep
    if (
        not keep
        or len(b) != len(m)
        or any(
            not isinstance(x, int) or isinstance(x, bool) or x < 0 or x >= sites
            for x in keep
        )
        or not isinstance(keep, tuple)
        or any(i >= j for i, j in zip(keep, keep[1:]))
    ):
        raise ValueError("Malformed selection")
    if m[sites] == 0 and sum(x == 0 for x in m[:-1]) >= len(keep):
        raise ValueError("An admissible reserve is zero")
    K = set(keep)
    drop = [i for i in range(sites) if i not in K]
    lost = sum(b[i] for i in drop)
    left = sum(m[i] for i in keep) + m[sites]
    if solution.denominator <= 0 or solution.numerator * left * sum(
        b
    ) != solution.denominator * lost * sum(m):
        raise ValueError("Risk mismatch")
    if not drop:
        if solution.separation is not None:
            raise ValueError("No boundary")
        return

    def key(i):
        return b[i] * left + m[i] * lost, -i

    last = min(map(key, keep))
    first = max(map(key, drop))
    if last <= first or solution.separation != last[0] - first[0]:
        raise ValueError("Wrong threshold or tie")
    if not isfinite(solution.risk):
        raise ArithmeticError("Out-of-range score")


def variation(estimate, teacher):
    def norm(x):
        v = np.asarray(x, dtype=np.float64)
        return v / v.sum()

    x, y = norm(estimate), norm(teacher)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("Expected matching distributions")
    return float(np.abs(x - y).sum() / 2)
