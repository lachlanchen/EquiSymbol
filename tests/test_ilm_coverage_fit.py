from radial.ilm.coverage_fit import Loss
from radial.ilm.neighbourhood import features
import pytest
import numpy as np


def lesson():
    a = features("xxyz", ["aaa", "zzzz", "yxxxyzzz"])
    b = features("xx", ["yy", "xx"])
    c = features("wxy", ["wxy"])
    return np.vstack((a, b, c)), [3, 2, 1], [2, 1, 0]


@pytest.mark.parametrize("name", ["layout", "ordered", "single"])
def test_gradient_and_reduction(name):
    x, n, y = lesson()
    job = Loss(x, n, y, mode=name)
    rng = np.random.default_rng(312)
    w = rng.normal(size=len(job.scale))
    w *= 0.01
    z, g = job.evaluate(w)
    assert abs(job.evaluate(np.zeros(len(w)))[0] - np.log(6) / 3) < 1e-13
    eps = 1e-6
    for i, shift in enumerate(eps * np.eye(len(w))):
        expected = (job.evaluate(w + shift)[0] - job.evaluate(w - shift)[0]) / (2 * eps)
        assert abs(g[i] - expected) < 1e-8
    model, info = job.fit()
    assert info["objective"] < info["initial"] and info["gradient_linf"] < 1e-5
    raw = model.predict(x)
    centered = job.x @ np.asarray(info["standard_coefficient"])
    np.testing.assert_allclose(np.diff(raw), np.diff(centered), atol=1e-12)
    np.testing.assert_array_equal(model.predict(x[::-1]), raw[::-1])
    assert raw[:3].argmax() == 2 and raw[3:5].argmax() == 1


def test_unusable():
    x, n, y = lesson()
    for sizes, gold in [
        ([1, 2, 1], y),
        ([6], [6]),
        ([5, 1], [3, -1]),
        (n, []),
        ([0, 6], [0, 0]),
        ([6.0], [0]),
    ]:
        with pytest.raises(ValueError):
            Loss(x, sizes, gold)
    with pytest.raises(ValueError):
        Loss(x, n, y, ridge=float("nan"))
    with pytest.raises(ValueError):
        Loss(x, n, y).fit(max_iter=True)
