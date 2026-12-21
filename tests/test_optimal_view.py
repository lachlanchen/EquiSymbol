from fractions import Fraction
from itertools import product
from math import log1p
import numpy as np
import pytest

from equisymbol import optimal_view as opt
from research.optimal_view.survey import full


def exact(probs):
    h, w = probs.shape
    units = opt.apportion(probs)
    rows = []
    for i, j in product(range(h), range(w)):
        for a, b in product(range(i + min(2, h), h + 1), range(j + min(2, w), w + 1)):
            area = (a - i) * (b - j)
            v = sum(int(z) for z in units[i:a, j:b].flat)
            score = v * opt.factor(h * w, area)
            mass = probs[i:a, j:b].sum() / probs.sum()
            ideal = mass * log1p(4 * h * w / (3 * area))
            rows.append(((score, area, -i, -j, b - j), (j, i, b, a), v, ideal))
    win = max(rows)
    assert opt.choose(units) == (win[1], win[0][0], win[2])
    gap = max(r[-1] for r in rows) - win[-1]
    assert gap <= 2 * (1 / opt.LOG + h * w * log1p(4 * h * w / 3) / opt.UNITS)


def test_ties_and_weights():
    rng = np.random.Generator(np.random.PCG64(1200411))
    for h, w in product(range(1, 8), repeat=2):
        z = np.zeros((h, w))
        z[h // 2, w // 2] = 1
        for p in [
            np.ones((h, w)),
            z,
            rng.random((h, w)),
            rng.integers(1, 7, (h, w)).astype(float),
        ]:
            exact(p)
    a = np.array([[1.0, 1.0, 1.0]])
    q = opt.apportion(a)
    assert q[0, 0] == q[0, -1] + 1
    assert opt.choose(q)[0] == (0, 0, 3, 1)


def test_enclosure_and_high_contrast():
    a = np.array([[1.2, 1e308, 3.3, 1e307], [1e-308, 1e-10, 1e-20, 1e-308]])
    p = list(map(Fraction, a.flat))
    u = opt.apportion(a)
    for orig, new in zip(p, u.flat, strict=True):
        assert abs(orig / sum(p) * opt.UNITS - int(new)) < 1
    for k in range(1, opt.LIMIT + 1):
        assert opt.factor(opt.LIMIT, k) == int(opt.LOG * log1p(4 * opt.LIMIT / (3 * k)))
    assert opt.rectangle(np.ones((24, 16)), (501, 1003))["box"] == (0, 0, 501, 1003)
    x = np.zeros((8, 8))
    x[3, 5] = 1
    best = opt.rectangle(x, (81, 102))
    assert best["cell_box"] == (4, 2, 6, 4) and best["box"] == (40, 25, 61, 51)
    assert not full((81, 102), (8, 8), [[1, 20, 80, 65]])[0]


def test_bad_input():
    for x in (
        [[0.0]],
        [],
        [[float("inf")]],
        [[float("nan")]],
        [[3.0, -1.0]],
        np.ones((38, 28)),
        [1, 2],
    ):
        with pytest.raises(ValueError):
            opt.apportion(x)
    with pytest.raises(ValueError):
        opt.choose(np.full((16, 16), 2**62, dtype=np.int64))
    with pytest.raises(ValueError):
        opt.rectangle([[1]], (1, 0))
