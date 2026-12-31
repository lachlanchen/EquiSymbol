import numpy as np
import pytest
from research.paired_clocks.measure import ordered
from research.paired_clocks.check import meter, relative, calculate


def test_counterbalance():
    calls = list(ordered())
    assert len(calls) == 50
    assert [(a, b, c) for a, b, c, k in calls[2:] if k == "8b"] == [
        (r, i, 1 - (r + i) % 2) for r in (0, 1) for i in range(12)
    ]


def test_rates_distinguish_quantity_from_use():
    grid = np.tile(
        np.array([[1.0, 2.0, 4.0, 3.0], [4.0, 140.0, 2.0, 2.0]]), (2, 12, 1, 1)
    )
    rate = calculate(grid)
    assert [k for k, w in rate.items() if w["above_100"]] == ["exact_per_joule"]
    assert rate["energy"]["estimate"] == 70.0 and rate["exact_per_joule"]["limits"] == [
        140.0,
        140.0,
    ]
    grid[1, :, 0, 3] = 1.0
    assert not calculate(grid)["exact_per_joule"]["above_100"]
    np.testing.assert_array_equal(
        relative(grid.sum(axis=(0, 1))), [4.0, 70.0, 8.0, 140.0]
    )


def test_order_and_identity():
    raw = dict(
        boundary=[
            dict(time=n, boards=[dict(id=0, uuid="trial", millijoules=n * 1230)])
            for n in (1, 2)
        ],
        joules=1.23,
    )
    assert meter(raw) == ("trial", 1.23)
    raw["boundary"][1]["boards"][0]["uuid"] = "else"
    with pytest.raises(AssertionError):
        meter(raw)
