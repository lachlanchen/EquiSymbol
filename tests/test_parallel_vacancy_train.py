import numpy as np
import pytest
from research.parallel_vacancy import train as t


def test_plan():
    groups = np.arange(4 * 19, dtype=np.int32).reshape(-1, 4)
    a, key = t.schedule(157, groups)
    assert t.schedule(157, groups)[1] == key
    assert set(len(r) for r, p, k in a) == {64, 12, 17}
    assert all((np.diff(r.reshape(-1, 4), axis=1) == 1).all() for r, p, k in a if p)
    with pytest.raises(ValueError):
        t.schedule(157, np.zeros((2, 4), np.int32))
    assert all(not p for r, p, k in t.schedule(61, groups[:0])[0])


def test_averaging():
    g = np.array([0, 0, 0, 1, 1, 2, 2])
    y = np.array([1, 1, 0, 0, 1, 0, 1])
    w = t.weights(g, y)
    assert abs(w.mean() - 1) < 1e-6
    assert w[2] == 2 * w[0] and w[4] == 6 * w[6]
    assert t.rate(2, 40) == 0.0003 and abs(t.rate(40, 40) - 0.000015) < 1.0e-10


def test_calibration():
    r = [
        dict(group=i % 2, hit=True, scores=dict.fromkeys(t.m.ARMS, i))
        for i in range(100)
    ]
    cut, info = t.limits(r)
    assert cut["matched"] == [6, 7] and info["natural"][0]["count"] == 50
