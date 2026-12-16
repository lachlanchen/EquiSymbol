"""Exact attainment, information symmetry and length conditioning."""

import numpy as np
import pytest
from research.glyph_law.agreement import bound as b


def test_tight_both_ways():
    y = np.array([[1, 0], [1, 2]])
    p, q = b.evaluate(y), b.evaluate(b.reflect(y))
    assert (p["first_minus_last"], q["first_minus_last"]) == (-1.0, 1.0)
    assert p["budget"] == 1 == q["budget"]
    assert p["first"]["length"] == 1 and p["last"]["length"] == 2
    assert p["first"]["occupied"] == 0 and p["last"]["occupied"] == 1


def test_empirical_bound_and_permutations():
    rng = np.random.default_rng(193)
    for width in (1, 2, 3, 6, 8):
        lengths = rng.integers(0, width + 1, (236, 1))
        y = np.where(np.arange(width) < lengths, rng.integers(1, 21, (236, width)), 0)
        note = b.evaluate(y)
        assert note["max_error"] < 1e-12
        assert note["budget"] <= width * note["entropy"] + 1e-12
        assert abs(note["last"]["plain"] - note["first"]["plain"]) <= note["budget"] + 1e-12


def test_constant_or_zero_width():
    for z in (np.zeros((5, 4), int), np.array([[1, 3, 4, 0], [1, 2, 5, 0], [1, 2, 1, 0]])):
        r = b.evaluate(z)
        assert r["budget"] == 0 and abs(r["first_minus_last"]) < 1e-14
    with pytest.raises(ValueError):
        b.evaluate(np.array([[3, 0, 2]]))
