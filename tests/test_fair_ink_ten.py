from fractions import Fraction as F
from itertools import product
import pytest
from research.fair_ink import ten


def test_all_three_class_tallies():
    count = 0
    for counts in product(range(1, 9), repeat=3):
        if sum(counts) > 10:
            continue
        for share in range(4):
            groups = ((0, 1, 1),) * share + ((0, 1, 2),) * (4 - share)
            gap, bound, strict, unknown = ten.checked(counts, groups)
            assert 0 < gap < ten.RESIDUAL and bound < ten.TOL / 2
            assert strict == sum(a > b for a in counts for b in counts)
            assert unknown == 0
            count += 1
    assert count == 480


def test_wrong_forecast_fails():
    with pytest.raises(ArithmeticError):
        ten.evaluate((6, 4), ((0, 1),) * 4, (0.4, 0.6))
    with pytest.raises(ValueError):
        ten.evaluate((334, 333, 333), ((0, 1, 1),) * 4, (0.334, 0.333, 0.333))


def test_history_occurrences():
    audit = ten.Check()
    tables = {"physical": [[0, 1, 1, 2, 2, 3]] * 3, "shuffle": [[0, 0, 1, 1, 2, 3]] * 3}
    audit.add(
        [(0, 5)] * 5 + [(0, 1, 5), (0, 2, 5), (0, 1, 3, 5), (1, 5), (2, 5)], tables
    )
    detail = audit.summary()
    assert detail["histories_over_three_groupings"] == 9
    assert detail["unordered_pairs"] == 21
    assert detail["strict_order_verified"] == 15
    assert F(detail["maximum_marginal_gap_upper"]) < ten.RESIDUAL
    assert detail["potentially_ambiguous"] == 0
