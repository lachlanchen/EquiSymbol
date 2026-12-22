from fractions import Fraction
from itertools import product
import numpy as np
import pytest
from equisymbol.visual_dialogue import separate_words as s
from research.separate_words import emit, seal


def brute(a, x, b, y):
    return max(
        (
            (i, j)
            for i, left in enumerate(a)
            for j, r in enumerate(b)
            if min(left[2], r[2]) <= max(left[0], r[0])
            or min(left[3], r[3]) <= max(left[1], r[1])
        ),
        key=lambda ij: Fraction(float(x[ij[0]])) + Fraction(float(y[ij[1]])),
        default=None,
    )


def test_different_lists():
    rng = np.random.default_rng(237)
    for _ in range(512):

        def draw():
            n = rng.integers(0, 13)
            lt = rng.integers(0, 8, (n, 2))
            return np.hstack((lt, lt + rng.integers(1, 7, (n, 2)))).astype(
                "uint32"
            ), rng.integers(-2, 4, n).astype(float)

        a, x = draw()
        b, y = draw()
        assert s.best(a, x, b, y) == brute(a, x, b, y)
        assert seal.reference(a, x, x) == s.best(a, x, a, x) == brute(a, x, a, x)


def test_boundary_and_ties():
    a = np.array([[0, 0, 1, 2], [1, 0, 2, 2], [0, 0, 2, 2]])
    for x in product(range(3), repeat=3):
        for y in product(range(3), repeat=3):
            assert s.best(a, x, a, y) == seal.reference(a, x, y) == brute(a, x, a, y)
    assert s.best(a[2:], [2], a, [1, 2, 3]) is None
    with pytest.raises(ValueError):
        s.best(a, [1, 2, np.nan], a, [1, 2, 3])
    with pytest.raises(ValueError):
        s.best(a, [1, 2, 3], a[:, ::-1], [1, 2, 3])


def test_rounded_sums_can_conceal_the_winner():
    # Only pair (0,1) and pair (1,0) are feasible. The independent maxima collide on site 1.
    a = np.array([[0, 0, 5, 6], [6, 0, 9, 6]])
    for w in (2**60, np.finfo(float).max):
        x, y = [0.0, w], [1.0, w]
        assert x[0] + y[1] == x[1] + y[0]
        assert s.best(a, x, a, y) == seal.reference(a, x, y) == (1, 0)
    f = np.finfo(float).max
    assert (
        s.best(a, [f / 2, f], a, [f * 0.9, f])
        == seal.reference(a, [f / 2, f], [f * 0.9, f])
        == (1, 0)
    )


def test_pairing_and_laws():
    rows = [
        dict(rgb=r, language=left, ordinal=i)
        for i, (r, left) in enumerate(
            [
                ("a", "en"),
                ("b", "en"),
                ("a", "zh"),
                ("a", "en"),
                ("a", "zh"),
                ("a", "en"),
                ("c", "en"),
            ]
        )
    ]
    p, stats = emit.roster(rows)
    assert (
        p == [(0, 3), (2, 4)]
        and stats["all"]["paired_photos"] == 1
        and stats["en"]["beyond_two"] == 1
    )
    data = [
        dict(
            blank=np.array([0.25, 1], dtype="f"),
            question=np.array([1, k], dtype="f"),
            answer=np.array([k, 2], dtype="f"),
        )
        for k in (3, 5)
    ]
    for m in s.MODES:
        assert all(
            np.array_equal(z, seal.recalc(data, m, k))
            for k, z in enumerate(s.fields(*data, m))
        )
