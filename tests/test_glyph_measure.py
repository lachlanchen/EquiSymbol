import numpy as np
import pytest
import torch
from equisymbol import glyph_measure as m


def matrix(p):
    d = m.transport(p)
    a = np.zeros((d.count, len(p)))
    np.add.at(a, (d.slot, d.site), d.weight)
    return a


def test_sparse_geometry():
    rng = np.random.default_rng(180)
    for n in range(32):
        for _ in range(5):
            raw = rng.random(n)
            raw[raw < 0.15] = 0
            got = matrix(raw)
            total = raw.sum()
            wanted = int(total + 0.5)
            assert got.shape == (wanted, n)
            if not wanted:
                continue
            right = np.cumsum(raw) / total * wanted
            left = np.r_[0, right[:-1]]
            j = np.arange(wanted)[:, None]
            a = np.maximum(0, np.minimum(right, j + 1) - np.maximum(left, j))
            np.testing.assert_allclose(got, a, atol=1e-13, rtol=0)
            np.testing.assert_allclose(got.sum(1), 1.0)
            np.testing.assert_allclose(got.sum(0), raw * wanted / total, atol=1e-13)
            t = m.transport(raw)
            assert len(t.site) <= n + wanted - 1
            assert (np.diff(m.centers(t, np.full(n, 10.0))[0]) > 0).all()


@pytest.mark.parametrize("bad", [[float("nan")], [-1], [1.001], [[0.2]], np.ones(4100)])
def test_malformed(bad):
    with pytest.raises(ValueError):
        m.transport(bad)


def test_tie():
    assert m.transport([]).count == m.transport([0.499999]).count == 0
    assert m.transport([0.5]).count == 1
    a = matrix([0.5, 0.5, 0.5, 0.5])
    np.testing.assert_array_equal(a, [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]])
    assert m.transport([0, 1, 0, 0, 0.5, 0.5]).count == 2


def test_aligned_and_ragged():
    x = torch.tensor(
        [[[1.0, 0], [4.0, 0], [0, 1], [0, 2]], [[0, 0], [3, 4], [12, 16], [0, 0]]]
    )
    counts = [[0.4, 0.6, 0.25, 0.75], [0, 0.5, 0.5]]
    slot = 0
    triple = []
    for j, y in enumerate(counts):
        t = m.transport(y)
        triple.append((t.site + 4 * j, t.slot + slot, t.weight))
        slot += t.count
    z = m.mean_queries(x, triple)
    torch.testing.assert_close(z, torch.tensor([[1.0, 0], [0.0, 1], [0.6, 0.8]]))
