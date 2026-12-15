import numpy as np
import pytest
from radial.ilm import contrast


def test_intervals_are_ranked_by_mean_ink_only():
    rng = np.random.default_rng(1)
    for width in [1, 5, 101]:
        h = rng.normal(size=(width, 64)).astype(np.float32)
        m = np.arange(width) % 3 != 0
        w = rng.normal(size=(64, 64))
        d = np.eye(64)[:3]
        scores = contrast.adjustments(h, m, w, d)

        def avg(i, j):
            mt = m[i:j]
            return h[i:j][mt].sum(0, dtype=np.float64) / max(mt.sum(), 1)

        starts, k = contrast.addresses(width)
        assert len(starts) == len(scores) == sum(min(96, width - i) for i in range(width))
        delta = []
        for i, n in zip(starts, k):
            y = (avg(i, i + n + 1) - avg(0, width)) @ w
            delta.append(4 * (d @ y) / max(1.0e-12, np.linalg.norm(y)))
        np.testing.assert_allclose(delta, scores, atol=1.0e-11)


def test_full_support_ties_change_and_malformed():
    base = np.zeros((3, 96))
    base[np.arange(3)[:, None] + np.arange(96) >= 3] = -np.inf
    first = contrast.select(base, np.zeros(6))
    assert (first["left"], first["right"]) == (0, 1)
    assert first["probability"] == pytest.approx(1 / 6)
    assert contrast.select(base, np.arange(6))["left"] == 2
    with pytest.raises(ValueError):
        contrast.select(base, np.zeros(5))
    with pytest.raises(ValueError):
        contrast.select(np.ones_like(base), np.zeros(6))
    with pytest.raises(ValueError):
        contrast.statistics([1000, np.nan])


def test_missing_question_and_silence_are_zero():
    h = np.ones((3, 64))
    for mask in ([True] * 3, [False] * 3):
        assert not contrast.adjustments(h, mask, np.eye(64), np.eye(64)).any()
