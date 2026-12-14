from radial.stream_direction_range import enclosure, bin_number, corners, survivors
import numpy as np
import pytest


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_cap_is_sharp_and_retains_parallel_and_opposite_directions():
    a = np.linspace(-np.pi, np.pi, 99)
    ang = np.column_stack([np.cos(a), np.sin(a)])
    scores = np.repeat(ang[:, 0, None], len(a), axis=1)
    low, high = enclosure(scores, ang[:, 0], ang[:, 0])
    true = ang @ ang.T
    np.testing.assert_allclose(np.minimum(abs(true - low), abs(high - true)), 0, rtol=0, atol=3e-12)
    assert survivors(low, high).diagonal().all()


def test_bins_and_tie_set():
    rng = np.random.default_rng(12)
    optical = normalize(rng.normal(size=(175, 24)))
    compact = normalize(rng.normal(size=(101, 24)))
    exact = normalize(compact + 0.015 * rng.normal(size=compact.shape))
    exact[1::2] = exact[0:-1:2]
    c = (exact * compact).sum(1)
    q = bin_number(c)
    a, b = corners(q)
    assert np.all((a <= c) & (c <= b))
    s = optical @ compact.T
    dense = optical @ exact.T
    original = dense == dense.max(1, keepdims=True)
    assert (original.sum(1) > 1).any()
    wide = enclosure(s, c, c, sphere=False)
    tight = enclosure(s, c, c)
    compacted = enclosure(s, a, b)
    assert np.all(tight[0] >= wide[0]) and np.all(tight[1] <= wide[1])
    assert np.all(tight[0] >= compacted[0] - 1e-14) and np.all(tight[1] <= compacted[1] + 1e-14)
    for lo, hi in (wide, tight, compacted):
        assert np.all((lo - 1e-14 <= dense) & (dense <= hi + 1e-14))
        keep = survivors(lo, hi)
        assert keep[original].all()
        assert np.array_equal(np.where(keep, dense, -np.inf).argmax(1), dense.argmax(1))


def test_uncertainty_and_malformed():
    assert bin_number(np.array([-1, 1])).tolist() == [0, 255]
    assert survivors(np.array([[0.0, 0.0]]), np.array([[0.0, 0.0]])).all()
    with pytest.raises(ValueError):
        enclosure([[1]], [1], [0])
    with pytest.raises(ValueError):
        bin_number([2.0])
    with pytest.raises(ValueError):
        corners([1.0])
    with pytest.raises(ValueError):
        survivors(np.array([[1]]), np.array([[0]]))
