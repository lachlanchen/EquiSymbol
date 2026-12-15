from fractions import Fraction
import itertools
import math
import numpy as np
import pytest

from radial.stream_contrast import compare, dominates


def cast(probs):
    return np.log(np.array(probs).astype(float).reshape(-1, 1))


def test_exact_posterior():
    n = 0
    for p, q in itertools.product(itertools.product(range(1, 5), repeat=3), repeat=2):
        a = [Fraction(x, sum(p)) for x in p]
        b = [Fraction(x, sum(q)) for x in q]
        u = [x * x / (x + y) for x, y in zip(a, b)]
        v = [x * x / y for x, y in zip(a, b)]
        score = compare(cast(a), cast(b))
        assert u[score.bounded.left] == max(u) and v[score.ratio.left] == max(v)
        assert math.isclose(float(sum(u)), score.normalizer, abs_tol=1e-14)
        if score.certified:
            assert a[score.bounded.left] == max(a)
        n += 1
    assert n == 4096


def test_no_unbounded_rare_reward():
    p = np.array([[0.0, -1.0], [-99.0, -np.inf]])
    q = np.array([[0.0, -1.0], [-1000.0, -np.inf]])
    a = compare(p, q)
    b = compare(p + 23020, q - 23020)
    assert a == b and a.bounded[:2] == (0, 1) and a.ratio[:2] == (1, 2) and a.certified
    assert abs(a.normalizer - 0.5) < 1e-12
    assert compare(p, p).tv < 1e-12
    assert compare(np.array([[0.0]]), np.array([[3.0]])).bounded.probability == 1.0
    a = compare(cast([0.6, 0.4]), cast([0.9999, 0.0001]))
    assert not a.certified and a.bounded.left == 1
    assert not dominates(0.5, 1 / 6)
    assert dominates(0.5, 0.1666)


def test_corrupt_addresses():
    for q in (np.zeros((2, 2)), np.array([[0], [np.nan]]), np.empty((2, 0))):
        with pytest.raises(ValueError):
            compare(q, q)
    with pytest.raises(ValueError):
        compare(cast([1]), cast([1, 1]))
    with pytest.raises(ValueError):
        dominates(0.25, 0.5)
