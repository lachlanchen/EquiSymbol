from __future__ import annotations
from fractions import Fraction
import numpy as np
import pytest
import torch

from equisymbol.visual_support import WIDTH
from . import train, read


def fixture(n=120):
    torch.manual_seed(67777)
    x = torch.randn(n, WIDTH)
    concentration = torch.sigmoid(x[:, 0])
    k = torch.arange(n)
    lang = (k // 3) % 2
    sites = k
    gold = torch.where(k % 3 == 2, -1, sites - k % 3)
    return read.labelled(x, concentration, lang, gold, sites)


def test_fixed_trajectory():
    m = fixture()
    ix, weight, key = train.schedule(m.language, m.y)
    assert ix.shape == (6, 60 * 9) and len(key) == 64
    assert all(torch.equal(row.bincount(), 1 + 7 * m.language) for row in ix)
    for g in (0, 1):
        w = [weight[(m.language == g) & ((m.y == 2) == flag)].sum() for flag in (True, False)]
        assert np.isclose(float(w[0]), float(w[1]))
    assert torch.isclose(weight[ix].sum(), torch.tensor(ix.numel()).float())
    with pytest.raises(ValueError):
        train.schedule(m.language, torch.zeros_like(m.y))


def test_step_and_calibration():
    sample = fixture()
    assert torch.equal(sample.y, torch.arange(120) % 3)
    for arm in train.ARMS:
        a, ra = train.train(sample, arm)
        b, rb = train.train(sample, arm)
        assert ra["schedule"] == rb["schedule"] and ra["epochs"] == rb["epochs"]
        y = a.odds(sample.x)
        assert torch.equal(y, b.odds(sample.x)) and torch.isfinite(y).all()
        choice = train.calibrate_head(y, sample)
        cut = choice["threshold"]
        assert Fraction(*choice["minimum"]) == Fraction(95, 100)
        for g in (0, 1):
            right = (sample.language == g) & (sample.y == 0)
            assert float((y[right] >= cut).sum()) >= 19


def test_relative_payoff_depends_only_on_odds():
    # For common decision costs, mistakes on a positive page pay zero either way.
    m = fixture()
    head, _ = train.train(m, "context")
    probabilities = head(m.x).softmax(-1)
    for cost in [0.5, 1.0, 4.0]:
        assert torch.equal(
            head.odds(m.x) >= np.log(cost), probabilities[:, 0] >= cost * probabilities[:, 2]
        )
