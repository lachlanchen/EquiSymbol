import numpy as np
import pytest
from research.answer_region.first import crossed, differences, PAIRS, r, summary


def test_average_path():
    samples = dict(zip(PAIRS, (0.85, 0.12, 0.92, 0.44)))
    a = differences(samples)
    assert a["late"] == pytest.approx((0.73 + 0.48) / 2)
    assert a["early"] == pytest.approx((-0.07 - 0.32) / 2)
    assert a["total"] == pytest.approx(a["late"] + a["early"])
    assert summary([]) == {"n": 0}


def test_fields_have_separate_sources():
    rng = np.random.default_rng(17)
    obs = rng.normal(size=(2, 2, 30, r.HEADS)).astype("<f2")
    coeff = rng.normal(size=5 + 2 * r.HEADS) / 90
    hw = (5, 6)
    mask = crossed(obs, hw, coeff)
    for i, j in PAIRS:
        raw = np.stack([obs[i, 0], obs[j, 1]])
        assert np.array_equal(mask[i, j], r.solve(raw, hw, coeff).mask)
    obs[1, 0] = obs[0, 0]
    mask = crossed(obs, hw, coeff)
    for j in range(2):
        assert np.array_equal(mask[0, j], mask[1, j])
