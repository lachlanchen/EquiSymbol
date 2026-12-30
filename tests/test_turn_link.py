"""Paired story weighting and refusals in the shared picture study."""

import numpy as np
import pytest

from research.turn_memory.link import compare, sample


def test_dialogues_stay_together_and_domains_keep_their_counts():
    a = np.zeros((3, 4, 3))
    a[0] = 1
    a[1:, :2] = 0.5
    b = np.zeros_like(a)
    draw = sample(["x", "y", "y"], ("x", "y"), 7, 200)
    assert np.all(draw[:, 0] == 0) and not (draw[:, 1:] == 0).any()
    z = compare(a, b, draw)
    assert z["first"]["f1"]["a"] == pytest.approx(2 / 3)
    assert z["later"]["em"]["a"] == pytest.approx(4 / 9)
    assert z["later"]["f1"]["n"] == 9 and z["later"]["em"]["more"] == 5
    assert z["all"]["f1"]["interval"] == [0.5, 0.5]
    assert z["all"]["em"]["less"] == 0


def test_no_partial_or_nonfinite_records():
    draw = sample(["x"], ("x",), 1, 20)
    with pytest.raises(ValueError):
        sample(["x", "y"], ("x",), 1, 20)
    for v in [np.zeros((1, 3, 3)), np.full((1, 4, 3), np.nan), np.full((1, 4, 3), 2.0)]:
        with pytest.raises(ValueError):
            compare(v, v, draw)
