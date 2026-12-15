from math import exp, log
import numpy as np
import pytest

from radial.ilm.evidence import measure, Reader, regions
from radial.stream_horizon import Span, solve
from radial.stream_folio import Folio, Glyph


def dense(x, h):
    # Independent upper triangle, separate normalization for each end.
    a = np.exp(x[:, 0] - x[:, 0].max())
    a /= a.sum()
    n = len(a)
    masses = np.zeros((n, n))
    for i in range(n):
        cost = []
        for j in range(i, n):
            w = j + 1 - i
            base = h[w - 1] if w <= 96 else h[-1] + log(96 / w)
            cost.append(x[j, 1] + x[i, 2:34].dot(x[j, 34:]) / np.sqrt(32) + base)
        q = np.exp(np.asarray(cost) - max(cost))
        masses[i, i:] = a[i] * q / q.sum()
    return masses


@pytest.mark.parametrize("n", [1, 6, 123, 202])
def test_marginal(n):
    r = np.random.default_rng(n)
    x = r.normal(size=(n, 66))
    h = r.normal(size=96)
    parts = [(n - 1, n), (0, n // 2)] if n > 1 else [(0, 1)]
    expect = dense(x, h)
    m = [expect[i:j, i:j].sum() for i, j in parts]
    peak = [expect[i:j, i:j].max() for i, j in parts]
    for block in (1, 19, 64, 256):
        y = measure(x, h, parts, block=block)
        np.testing.assert_allclose(np.exp(y.log_mass), m, rtol=2e-14)
        np.testing.assert_allclose(np.exp(y.log_peak), peak, rtol=2e-14)
        assert y.outside == pytest.approx(1 - sum(m), abs=5e-15)
        assert y.best.span == solve(x, h).winner.span
        a, b = np.unravel_index(expect.argmax(), expect.shape)
        assert y.containing == next(
            (j for j, (lft, rgt) in enumerate(parts) if lft <= a <= b < rgt), None
        )


def test_mass_wins_over_peak_with_crossing_and_ties():
    # First start gives [.2,.2,.2], second [.02,.02], third [.36].
    x = np.zeros((3, 66))
    x[:, 0] = np.log([0.60, 0.04, 0.36])
    y = measure(x, np.zeros(96), [(0, 2), (2, 3)])
    assert y.ranking() == (0, 1)
    assert y.ranking("peak") == (1, 0)
    assert y.ranking("lift", baseline=y) == (0, 1)
    assert y.containing == 1
    assert exp(y.log_mass[0]) == pytest.approx(0.42)
    assert y.outside == pytest.approx(0.22)
    h = np.arange(96) * 100.0
    free = measure(x, h, [(0, 1), (2, 3)])
    assert free.best.span == Span(0, 3) and free.containing is None
    x[:, 0] = np.array([0, -1, -10000])
    y = measure(x, h, [(0, 3)])
    w = measure(x, h, [(2, 3)])
    assert w.log_mass[0] < -9999 and np.isfinite(w.log_mass[0])
    assert abs(y.outside) < 1e-14
    with pytest.raises(ValueError):
        w.ranking("lift", baseline=y)


def test_anonymous_originals():
    seen = []

    class Example:
        head = np.zeros(96)

        def measure(self, q, p, erased):
            assert q == q.strip_labels() and p == p.strip_labels()
            seen.append(erased)
            y = np.zeros((len(p), 66))
            if not erased:
                y[1, 0] = 10
            return y

    raw = (Glyph(1, 1, bytes((13, 15, 40, 73)), text="q"), Glyph(3, 2, bytes(range(24))))
    p = Folio(raw)
    response = Reader(Example()).predict(p, p, [(0, 1), (1, 2)], method="lift")
    assert response.selected.visual.cells == (raw[1],)
    assert response.free == response.selected
    assert seen == [False, True]
    assert Span.receive(response.selected.packet) == (Span(1, 1), (0,) * 6)


@pytest.mark.parametrize("bad", [[], [(0, 0)], [(0, 3), (2, 6)], [(5, 7)], [(0, True)], [(1.0, 2)]])
def test_bad_regions(bad):
    with pytest.raises(ValueError):
        regions(bad, 6)
