import hashlib
import json
import math

import numpy as np
import pytest

from radial.stream_extent import Correction, features, probability, spacing
from radial.stream_folio import Folio, Glyph


def ink(i):
    return Glyph(1, 1, bytes([i, i, i, 255]), text="x")


@pytest.mark.parametrize("n,w", [(1, 1), (2, 4), (8, 3), (34, 16), (11, 96)])
def test_two_sweeps_against_explicit_subsets(n, w):
    rng = np.random.default_rng(21)
    x = rng.standard_normal((n, w)) * 17
    x[np.arange(n)[:, None] + np.arange(w) >= n] = -np.inf
    mask, s, p = probability(x)
    raw, f = features(x)
    assert np.array_equal(raw, s)
    assert raw.dtype == f.dtype == np.float64
    starts, k = np.nonzero(mask)
    ends = starts + k
    values = p[mask]

    def log(q):
        return math.log(max(math.exp(-80), q))

    for a, b in zip(starts, ends):
        left = values[starts == a].sum()
        right = values[ends == b].sum()
        above = values[(starts <= a) & (ends >= b)].sum()
        below = values[(starts >= a) & (ends <= b)].sum()
        expected = [
            log(p[a, b - a]),
            math.log(b - a + 1),
            0.5 * (log(left) + log(right)),
            log(above),
            log(below),
        ]
        assert f[a, b - a] == pytest.approx(expected, abs=1e-11)
    assert np.array_equal(features(x, False)[1], f[:, :, :2])
    add = 23.125
    assert features(x + add)[1][mask] == pytest.approx(f[mask], abs=1e-11)


def test_address_ambiguity_and_whitespace():
    p = Folio((ink(0),) * 6 + (ink(255), Glyph(1, 1, bytes([12, 35, 0, 0]))) + (ink(1),) * 12)
    assert spacing(p) == 0.5
    assert spacing(p) == spacing(p.strip_labels())
    x = np.zeros((20, 4))
    x[np.arange(20)[:, None] + np.arange(4) >= 20] = -np.inf
    corr = Correction((0, 2, 0, -1))
    assert corr.direction(0.5)[1] == 0.5
    i, j, cut, q = corr.select(x, p)
    assert (i, j) == (0, 4)
    assert cut.fingerprint == p.take(range(4)).fingerprint and cut.project() == "\ufffc" * 4
    assert q == pytest.approx(2 / sum((21 - k) * math.sqrt(k) for k in range(1, 5)))
    assert Correction((0,) * 10).select(x, p)[:2] == (0, 1)
    with pytest.raises(ValueError):
        corr.select(x, p.take([0, 1]))


def test_ink_adjustment_only_changes_extent():
    x = np.asarray([[0.0, -7.0, 3.0], [2.5, -9.0, -np.inf], [-5.0, -np.inf, -np.inf]])
    p = Folio(tuple(map(ink, [37, 38, 39])))
    assert Correction((0,) * 4).select(x, p)[:2] == (0, 3)
    assert Correction((0, -1, 0, 0)).select(x, p)[:2] == (1, 2)
    with pytest.raises(ValueError):
        Correction((0, 1)).select(x, p)
    for bad in (1, np.nan, np.inf):
        x[-1, -1] = bad
        with pytest.raises(ValueError):
            probability(x)


def test_pinned_read(tmp_path):
    f = tmp_path / "r"
    f.write_text(json.dumps(dict(models=dict(nested=dict(coefficients=[0] * 10)))))
    pin = hashlib.sha256(f.read_bytes()).hexdigest()
    assert Correction.load(f, pin) == Correction((0,) * 10)
    f.write_bytes(f.read_bytes() + b" ")
    with pytest.raises(ValueError):
        Correction.load(f, pin)
