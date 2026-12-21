"""Independent subset enumeration on the supplied binary weights."""

from dataclasses import replace
from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from equisymbol.visual_dialogue.site_budget import minimum, certificate, variation


def check(b, m, k):
    n = len(b) - 1
    x, y = ([Fraction(float(t)) for t in v] for v in (b, m))

    def rate(kept):
        return (
            sum(x[i] for i in range(n) if i not in kept)
            * sum(y)
            / ((y[-1] + sum(y[i] for i in kept)) * sum(x))
        )

    r, keep = min((rate(j), j) for j in combinations(range(n), k))
    plan = minimum(b, m, k)
    assert plan.keep == keep
    assert Fraction(plan.numerator, plan.denominator) == r
    certificate(b, m, plan)
    return plan


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_exact(dtype):
    seed = np.random.default_rng(1200426)
    for n in range(1, 9):
        for _ in range(7):
            b, m = seed.integers(0, 10, (2, n + 1)).astype(dtype)
            b[-1] += 1
            m[-1] += 1
            for k in range(1, n + 1):
                check(b, m, k)
        for x in [np.nextafter(dtype(0), dtype(1)), np.finfo(dtype).max]:
            b, m = seed.random((2, n + 1)).astype(dtype)
            b[-1] = x
            m[0] = x
            check(b, m, 1)


def test_order_and_gap():
    # A tie at the boundary. An equivalent later set must be rejected.
    b, m = [1.0, 1.0, 3.0, 0.0], [1.0, 1.0, 3.0, 2.0]
    r = check(b, m, 2)
    assert r.keep == (0, 2) and r.separation == 0
    for bad in (
        replace(r, keep=(1, 2)),
        replace(r, keep=(2, 0)),
        replace(r, separation=1),
        replace(r, numerator=r.numerator + 1),
    ):
        with pytest.raises(ValueError):
            certificate(b, m, bad)
    r = check([0.4, 0.3, 0.2, 0.1], [0.01, 0.35, 0.37, 0.27], 1)
    assert r.keep == (1,)
    assert r.rounds > 2
    assert variation([2, 0], [0, 4]) == 1


def test_reserve():
    check([0.0, 0.0, 1.0], [0.1, 0.2, 0.0], 1)
    for b, m, k in (
        ([1.0, 0.0, 1.0], [1.0, 0.0, 0.0], 1),
        ([0.0, 0.0], [1.0, 1.0], 1),
        ([0.0, 1.0], [1.0, 1.0], 2),
        ([0.0, 1.0], [1.0, 1.0], 0),
        ([-1.0, 2.0], [1.0, 1.0], 1),
        ([1.0, np.inf], [1.0, 1.0], 1),
    ):
        with pytest.raises(ValueError):
            minimum(b, m, k)
