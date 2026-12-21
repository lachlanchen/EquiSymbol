import math
from types import SimpleNamespace
from itertools import product
import pytest
import numpy as np

from equisymbol import visual_calibration as v


def test_density():
    w = v.density([{"a": 5, "b": 2}, {"b": 7}])
    assert math.isclose(w["a"], math.log(1 / 11))
    assert math.isclose(w["b"], math.log(3))
    assert v.group(w, ["a", "b", "b"]) == 0
    assert v.group(w, ["b", "a", "b", "b", "?"]) == 1
    assert v.group(w, ["?"]) == 0
    with pytest.raises(ValueError):
        v.density([{}, {"a": 42}])
    with pytest.raises(ValueError):
        v.group(w, [])


def test_product():
    for u, m, a in product([1, 2, 7, 71], repeat=3):
        z = v.combine(math.log((u + m) / a), u / (u + m))
        assert math.isclose(z, math.log(u / a), abs_tol=1e-14)
    assert v.allow(0.0, 0.0)
    assert v.allow(-9.0, None)
    with pytest.raises(ValueError):
        v.combine(1.0, 0.0)
    with pytest.raises(ValueError):
        v.allow(float("nan"), None)


def test_holdout():
    rng = np.random.default_rng(442)
    for n in [4, 12, 13, 25, 90, 108]:
        xs = rng.integers(0, 53, n)
        lost = 0
        for i in range(n):
            obs = np.delete(xs, i)
            q, empty = v.quantiles(obs, [True] * (n - 1), [0] * (n - 1))
            assert empty["cut"] is None and q["rank"] == (8 * n) // 100
            lost += int(not v.allow(xs[i], q["cut"]))
        assert lost <= 8 * n // 100


def test_groups():
    rows = dict(
        truth=np.zeros(30, int),
        confidence=np.ones(30),
        separated=np.arange(30),
        separated_presence=np.linspace(-10, 19, 30),
    )
    old = {
        k: dict(threshold=None)
        for k in ("confidence", "separated", "separated_presence")
    }
    cuts, stats = v.calibrate(rows, [0] * 15 + [1] * 15, old)
    assert cuts["hit"] == [0, 15] and cuts["common"] == -10
    z = dict(separated=13, confidence=1.0, separated_presence=0.0)
    a, b = [v.indicators(k, z, cuts) for k in [0, 1]]
    assert tuple(a) == v.METHODS and a["primary"] and b["common"] and not b["primary"]
    assert not b["visual"] and a["visual"] and b["original"]
    assert stats["product"][1]["below"] == 0


def test_received_picture():
    def cell(b):
        return SimpleNamespace(width=32, height=32, rgba=b)

    f = v.Filter({v.key(cell(b"a")): 1.0, v.key(cell(b"b")): -2.0}, {})
    assert f.assign(SimpleNamespace(cells=[cell(b"a"), cell(b"b")])) == 0
    assert f.assign(SimpleNamespace(cells=[cell(b"a"), cell(b"a"), cell(b"x")])) == 1
