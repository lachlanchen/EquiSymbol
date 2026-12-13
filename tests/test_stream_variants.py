"""Controls for collision mass, compact encoding and missing readings."""

import math
import numpy as np
import pytest
from radial.stream_variants import (
    DIM,
    HEADER,
    Choice,
    Confidence,
    Inventory,
    cluster,
    variant_scores,
    angular8,
    combine,
    coverage,
    denominator,
    summary,
    encode,
)
from research.fit_stream_variants import threshold, signals, decision


def sample(k):
    eye = np.eye(DIM, dtype=np.float32)
    x, y, w = eye[:3]
    drawings = np.stack([x, y, y, -w])
    return encode(drawings, np.array([0, 3, 4]), np.stack([x, -w]), np.stack([w]), k)


def test_centres():
    u, v = np.eye(DIM)[:2]
    z, count = cluster(np.stack([u, u, u, v, v]), 4)
    assert sorted(count) == [2, 3] and np.array_equal(z[count.argmax()], u)
    z, count = cluster(np.stack([u, -u]), 1)
    assert count[0] == 2 and np.array_equal(z[0], u)
    assert len(cluster(np.stack([u] * 9), 4)[1]) == 1
    with pytest.raises(ValueError):
        cluster(np.zeros((2, DIM)), 2)


def test_angular_coding():
    a = np.zeros((1, DIM))
    a[0, :7] = [127, 0.5, 1.5, -0.5, -1.5, -127, 2.5]
    assert angular8(a)[0, :7].tolist() == [127, 0, 2, 0, -2, -127, 2]
    assert np.array_equal(angular8(a), angular8(a * 10))
    with pytest.raises(ValueError):
        angular8(np.zeros_like(a))


def test_split_invariance_and_bounds():
    u, v = np.eye(DIM)[:2]
    features = np.stack([u, -u, v])
    a = variant_scores(features, np.stack([u, v]), np.array([0.25, 0.75]), np.array([0]))
    b = variant_scores(features, np.stack([u, v, v]), np.array([0.25, 0.25, 0.50]), np.array([0]))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-15)
    for row, (x, y) in zip(a, features[:, :2], strict=True):
        assert min(x, y) <= row[0] <= max(x, y)
        assert math.isclose(
            math.exp(36 * row[0]), 0.25 * math.exp(36 * x) + 0.75 * math.exp(36 * y), rel_tol=1e-13
        )
    assert np.all(combine(a, b, 1) == a) and np.all(combine(a, b, 0) == b)


def test_controls_and_inference():
    one, many = [Inventory(sample(i)) for i in (1, 4)]
    assert one.count == 2 and many.count == 3
    assert (one.keys == many.keys).all()
    eye = np.eye(DIM)[:3]
    q = np.array([0.25, 1.0, 1.0])
    base = signals(many, Choice("many", 0.5), eye, [24])
    r = Confidence(24, True, 0.1)
    p, eligible = decision(base, r, 2, q, np.zeros(3))
    slot, top, next_best, quality = many.predict(eye, q, 0.5, r)
    for x, y in zip(
        [slot, top, next_best, quality], [base["slot"], base["best"], base["second"], p], strict=True
    ):
        assert np.array_equal(x, y)
    assert eligible[0] and p[0] <= q[0]
    assert p[-1] < 1e-8
    a = np.array([[0.5, 0.5]])
    d, b, s = summary(a)
    assert d[0] == 0 and b[0] == s[0]
    inn, out = denominator(a, np.array([[0.5]]), b, 36)
    assert coverage(inn, out, b, 2, np.ones(1), Confidence(36, True, 0.5))[0] == 0.2


def test_malformed_index():
    raw = sample(4)
    for wrong in [
        raw[:6],
        raw[:-1],
        b"invalid!" + raw[8:],
        raw[: HEADER.size] + bytes([0]) + raw[HEADER.size + 1 :],
    ]:
        with pytest.raises(ValueError):
            Inventory(wrong)
    with pytest.raises(ValueError):
        Confidence(500, True, None)


def test_distinct_threshold_groups_and_no_coverage():
    q = np.r_[np.ones(19), 0.9, 0.9]
    ok = np.arange(21) < 19
    all_ok = np.full(21, True)
    assert threshold(q, ok, ~ok, all_ok) == (1.0, (19, 19, 0))
    assert threshold(q, ~all_ok, ~ok, all_ok)[0] is None
    p = np.arange(200, dtype=float)
    unknown = p < 6
    t, (n, good, pen) = threshold(p, ~unknown, unknown, np.ones_like(unknown))
    assert (t, n, good, pen) == (1.0, 199, 194, -5)
