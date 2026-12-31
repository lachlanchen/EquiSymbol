import itertools
import math
from fractions import Fraction
import pytest
from research.paired_refusal.policy import fit, verify, midpoint, Proposal


def scenario(spec, cut):
    rows = [Proposal(*z) for z in spec]
    summary, curve = fit(rows, cut)
    assert verify(rows, summary, curve)
    return summary, curve


def test_equal_bound_and_unusable_pairs():
    x, _ = scenario(
        [
            ("a", 1, True, False),
            ("a", 1, False, True),
            ("b", 4, False, False),
            ("b", 0, False, True),
        ],
        -2,
    )
    assert x["after"] == 0 and x["cutoff"] == -2 and x["pairs"] == 2
    e, _ = scenario([], 4)
    assert e["cutoff"] == 4 and e["pairs"] == 0


def test_half_closed():
    x, y = scenario([("a", 1, True, False), ("a", 0, False, True)], 0)
    assert x["cutoff"] == 0.5 and y == [(0, Fraction()), (0.5, Fraction(1))]
    z, _ = scenario([("a", 1, True, False), ("a", 0, False, True)], 1)
    assert z["after"] == 1 and z["cutoff"] == 1


def test_monotone_update_and_weights():
    # First passage has 100 pairs. Its total weight equals each of the other two.
    data = [("1", 3, True, False), ("1", 2, False, True)] * 10
    for k in "23":
        data.extend([(k, 1, True, False), (k, -2, False, True)])
    assert scenario(data, -3)[0]["cutoff"] == -0.5
    assert scenario(data, -1)[0]["cutoff"] == -1
    assert scenario(data, 2)[0]["cutoff"] == 2.5
    assert scenario(data, 4)[0]["cutoff"] == 4


def test_gap_and_overflow():
    up = math.nextafter(1, 2)
    assert midpoint(1.0, up) == up
    assert midpoint(-1e308, 1e308) == 0.0
    assert math.isfinite(midpoint(1e308, 1.7e308))
    with pytest.raises(ValueError):
        midpoint(0, 0)
    with pytest.raises(ValueError):
        midpoint(0, math.inf)


def test_invalid():
    with pytest.raises(ValueError):
        scenario([("a", 0, True, True)], 0)
    with pytest.raises(ValueError):
        scenario([("a", math.nan, False, False)], 0)
    with pytest.raises(ValueError):
        scenario([], math.inf)


def test_small_exhaustive():
    for lo, x, y, z, u in itertools.product(range(-2, 3), repeat=5):
        raw = [
            ("a", x, True, False),
            ("a", y, False, True),
            ("b", z, True, False),
            ("b", u, False, True),
        ]
        pred, _ = scenario(raw, lo)
        oracle = max(((y < t <= x) + (u < t <= z)) / 2 for t in range(lo, 5))
        assert pred["after"] == oracle
