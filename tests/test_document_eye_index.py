"""Independent dense match probabilities and an adversarial page boundary."""

from math import log
from collections import Counter
import numpy as np
import pytest

from equisymbol.document_eye import index as ix


def mark(k):
    return np.array([k, -1, -1, -1, -1, 1.0, 0.0, 0.0, 0.0, 0.0])


def reference(s):
    c = Counter()
    mass = [x * 255 / sum(s[5:]) for x in s[5:]]
    initial = [int(x) for x in mass]
    order = sorted(range(5), key=lambda k: initial[k] - mass[k])
    for d in order[: 255 - sum(initial)]:
        initial[d] += 1
    for k, v in zip(s[:5], initial, strict=True):
        if k >= 0:
            c[k] += v / 255
    return s[0], c


def dense(pages, question):
    qs = [reference(s) for s in question]
    ds = [[reference(s) for s in page] for page in pages]
    totals = np.zeros((len(pages), 21))
    mean = sum(map(len, pages)) / len(pages) or 1
    prev = [{} for _ in pages]
    for q, h in qs:
        partial = np.zeros((len(pages), 5))
        best = np.zeros_like(partial)
        for j, doc in enumerate(ds):
            next_ = {}
            for i, (d, g) in enumerate(doc):
                a = sum(h[k] * g[k] for k in g)
                b = int(q >= 0 and q == d)
                f, u, v = prev[j].get(i - 1, (0, 0, 0))
                _, x, y = prev[j].get(i - 2, (0, 0, 0))
                values = np.array(
                    [b, b * f, a, a * (0.8 * u + 0.2 * x), a * (0.8 * v + 0.2 * y)]
                )
                next_[i] = (b, a, values[3])
                partial[j] += values
                best[j] = np.maximum(best[j], values)
            prev[j] = next_
        for k in range(5):
            info = log((len(ds) + 1) / (0.5 + sum(min(1, f) for f in partial[:, k])))
            for j, doc in enumerate(ds):
                f = partial[j, k]
                u = best[j, k]
                bm = info * 2.2 * f / (f + 1.2 * (0.25 + 0.75 * len(doc) / mean))
                totals[j, k * 4 : k * 4 + 4] += [
                    bm,
                    bm / len(qs),
                    info * u,
                    u / len(qs),
                ]
    totals[:, -1] = np.log1p(list(map(len, pages)))
    return totals


def test_dense_independent():
    rng = np.random.default_rng(493)

    def noisy(n):
        x = rng.integers(-1, 10, (n, 5))
        y = rng.dirichlet([1] * 5, n)
        return np.column_stack([x, y])

    pages = [noisy(n) for n in (0, 1, 8, 10, 0, 22, 73)]
    idx = ix.Index.build(pages)
    for size in (1, 4, 16, 21):
        query = noisy(size)
        table, cost = idx.features(query)
        np.testing.assert_allclose(table, dense(pages, query), rtol=2e-14, atol=2e-14)
        assert cost["matches"] <= cost["visits"]
    assert idx.nbytes == sum(m.nbytes for m in (idx.offsets, idx.end, idx.codes))
    assert np.array_equal(idx.sizes, [len(x) for x in pages])


def test_gaps_and_boundaries():
    a, b, c = (mark(i) for i in range(3))
    pages = [
        np.array([a, b]),
        np.array([c]),
        np.array([a, c, b, c]),
        np.array([a, b, c]),
        np.array([c, b, a]),
    ]
    x = ix.Index.build(pages)
    q = np.array([a, b, c])
    f, _ = x.features(q)
    assert np.allclose(f, dense(pages, q))
    assert list(ix.rank(f[:, 16]))[:2] == [3, 2]
    assert f[1, 4] == 0 and f[1, 12] == 0 and f[1, 16] == 0
    assert np.allclose(f[[0, 4], 16], 0)
    assert list(ix.rank(np.zeros(5))) == list(range(5))


def test_index_mass_and_limits():
    t = mark(2)
    t[5:] = [0.5, 0.5, 0, 0, 0]
    t[1] = 3
    assert ix.symbols(t[None])[1].tolist() == [[128, 127, 0, 0, 0]]
    none = np.zeros((0, 10))
    book = ix.Index.build([none, none])
    scores, counts = book.features(t[None])
    assert not scores.any() and not counts["visits"]
    with pytest.raises(ValueError):
        book.features(none)
    with pytest.raises(ValueError):
        ix.Index.build([none] * (ix.MAX_PAGES + 1))
    t[3] = np.nan
    with pytest.raises(ValueError):
        ix.Index.build([t[None]])


def test_skip_one_for_uncertain_identity():
    a = mark(1)
    a[:2] = [1, 2]
    a[5:7] = [0.6, 0.4]
    pages = [np.array([a, mark(3), mark(4)]), np.array([mark(4), mark(2)])]
    scores, _ = ix.Index.build(pages).features(np.array([mark(2), mark(4)]))
    assert not scores[:, 4].any()
    assert scores[0, 12] > scores[1, 12] == 0
