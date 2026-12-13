"""Tests for open-identity risk and the unchanged glyph return."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.optimize import check_grad
from radial.stream_sign_confidence import Calibrated, Policy, measurements, support, law, PRINT
from radial.stream_variants import encode
from research.fit_stream_sign_confidence import calibrate, loss, learn, fold


def test_count_by_slot():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(14, 128))
    vec = rng.normal(size=(2, 128))
    raw = encode(z, np.array([0, 3, 14]), vec, vec[:1], 4)
    assert support(raw).tolist() == [3, 11]
    with pytest.raises(ValueError):
        support(raw[:-1])


def test_missing_and_correct_estimates_with_known_error_rest():
    assert np.allclose(law(np.eye(3), np.zeros((4, 2))), 1 / 3)
    x = np.arange(16).reshape(8, 2) * 0.01
    y = np.arange(16).reshape(8, 2) % 3 == 0
    u = np.arange(4) / 5
    assert check_grad(lambda t: loss(t, x, y)[0], lambda t: loss(t, x, y)[1], u) < 1e-5
    a, res = learn(np.column_stack([x, np.ones(len(x))]), y)
    assert res < 0.005 and a.shape == (4, 2)
    assert fold(np.int32(17)) == fold(17)


def test_threshold_preserves_ties_and_absence_counts():
    y = np.zeros((100, 2), int)
    y[:97, 0] = 1
    y[97:, 1] = 1
    p = np.ones(100)
    keep, _ = calibrate(p, np.zeros_like(p), p > 0, y)
    assert keep["cutoff"] is None
    keep, _ = calibrate(p, y[:, 1], p > 0, y)
    assert keep["correct"] == 97 and keep["missing"] == 0 and keep["penalty"] == 1
    keep, _ = calibrate(p, y[:, 1], p < 0, y)
    assert keep["cutoff"] is None


def test_uncertain_camera_leaves_pixels_intact():
    c = np.zeros((1, PRINT + 2))
    c[0, -1] = 1
    row = measurements(np.array([1]), np.array([0.4]), [0.5], c, np.array([4]))
    assert row.shape == (1, 19)
    law = Policy(np.zeros((20, 2)).tolist(), 0.0, 0.0)
    model = Calibrated(NS(names=("one",)), np.array([4]), law)
    r = NS(
        slot=0,
        value=1.0,
        next_value=0.4,
        confidence=0.5,
        source=NS(probabilities=c[0]),
        status="outside",
        original=object(),
    )
    out = model.decide(r)
    assert out.original is r.original and out.reading is None
    r.source.probabilities = np.roll(c[0], 1)
    assert model.decide(r).reading == "one"
    r.next_value = 1.0
    assert model.decide(r).reading is None
