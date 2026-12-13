from fractions import Fraction
import numpy as np
import pytest
from research.check_stream_interval_stability import scale, decision


def test_distinct_minimum_margin_and_most_changed_competitor():
    a = np.array([0.5, 0.25, -1], dtype=np.float32)
    near = decision(a, a + 0.125)
    assert near["bounded"] and not near["changed"]
    false_alarm = decision(a, np.array([0.5, 0.25, 0.125], dtype=np.float32))
    assert not false_alarm["bounded"] and false_alarm["strict"] and not false_alarm["changed"]
    tie = decision(a[::-1], np.array([0.5, 0, 0.5], dtype=np.float32))
    assert tie["changed"] and not tie["bounded"] and tie["remaining"] == 0


def test_exact_margins_match_fraction_for_extreme_scores_and_ties():
    rng = np.random.default_rng(53)
    for length in (2, 9, 97):
        for exponent in (1, 30, 144):
            values = np.ldexp(
                rng.normal(size=(2, length)),
                rng.integers(-exponent, min(exponent, 124) + 1, size=(2, length)),
            ).astype("f4")
            v, s = scale(*values)
            ratio = Fraction(2) ** s
            for f, i in zip(values.flat, v.flat, strict=True):
                assert Fraction(float(f)) * ratio == int(i)
            row = decision(*values)
            a, b = ([Fraction(float(x)) for x in vec] for vec in values)
            i = a.index(max(a))
            assert min(a[i] - v for j, v in enumerate(a) if j != i) * ratio == row["margin"]
            assert (
                max((b[j] - v) - (b[i] - a[i]) for j, v in enumerate(a) if j != i) * ratio
                == row["drift"]
            )
    d = np.zeros(5, dtype="f4")
    assert decision(d, d)["remaining"] == 0
    with pytest.raises(ValueError):
        decision(np.full_like(d, np.inf), d)
