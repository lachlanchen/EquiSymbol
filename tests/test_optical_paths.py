"""Compare the sparse kernel with an exhaustive list of every legal path."""

from itertools import product
from math import log2, fsum
import numpy as np
import pytest

from equisymbol.document_eye import index as ix, paths, shelf


def page(names):
    z = np.zeros((len(names), 10), np.float32)
    z[:, : ix.K] = -1
    for i, (x, y, w) in enumerate(names):
        z[i, :2] = [x, y]
        z[i, 5:7] = [w, 1 - w]
    return z


def row(x, leading):
    labels, weights = ix.symbols(x)
    a = np.zeros((len(x), ix.WIDTH))
    for j in range(len(x)):
        for k, label in enumerate(labels[j]):
            if label >= 0:
                a[j, label] += float(k == 0) if leading else weights[j, k] / 255
    return a


def oracle(local, mode):
    m, n = local.shape
    if not m * n:
        return -np.inf
    steps = [(1, 0.75), (2, 0.25)]
    if mode == "single":
        steps = []
    if mode == "rigid":
        steps = [(1, 1.0)]
    terms = []

    def visit(i, j, a, b):
        if i >= m or j >= n:
            return
        s = a * local[i, j]
        terms.append((s, b))
        for (u, p), (v, q) in product(steps, steps):
            w = 0.75 * p * q
            visit(i + u, j + v, s * w, b * w)

    for i, j in np.ndindex(m, n):
        visit(i, j, 1, 1)
    p = fsum(x for x, _ in terms) / fsum(t for _, t in terms)
    return log2(p) if p else -np.inf


def scores(q, books):
    answer = {}
    for leading in (False, True):
        query = row(q, leading)[row(q, False).sum(-1) > 0]
        blocks = [row(b, leading) for b in books]
        prior = 1 + np.concatenate(blocks).sum(0)
        freq = prior / prior.sum()
        for k in paths.METHODS:
            if (k == "leading") != leading:
                continue
            answer[k] = np.array([oracle((query / freq) @ b.T, k) for b in blocks])
    return answer


def test_compiled_random_books():
    rng = np.random.default_rng(41)

    def draw(n):
        return page(
            [
                (int(rng.integers(-1, 4)), int(rng.integers(-1, 4)), rng.random())
                for j in range(n)
            ]
        )

    books = [draw(i) for i in (1, 2, 0, 5, 3, 4)]
    books += books[-1:]
    a = ix.Index.build(books[:3])
    b = ix.Index.build(books[3:])
    engine = paths.OpticalPaths(shelf.Directory((a, b)))
    for n in (1, 2, 3, 4, 5, 3, 5):
        q = draw(n)
        expected = scores(q, books)
        actual, w = engine.score(q)
        selected, _ = engine.score(q, 1)
        assert w["visits"] >= w["matches"]
        for k in paths.METHODS:
            np.testing.assert_allclose(actual[k], expected[k], rtol=0, atol=5e-13)
            np.testing.assert_array_equal(actual[k][3:], selected[k])
            assert actual[k][-2] == actual[k][-1]
    bad, _ = engine.score(page([(-1, -1, 1)]))
    for arr in bad.values():
        assert np.isneginf(arr).all()
    with pytest.raises(ValueError):
        engine.score(draw(97))


def test_lengths():
    for n in range(1, 8):
        m = np.arange(23)
        den = paths.normalization(n, m)
        truth = []
        for size in m[1:]:
            x = np.ones((n, size))
            q = np.zeros_like(x)
            v = np.zeros_like(x)
            for i, j in np.ndindex(*x.shape):
                q[i, j] = 1 + 0.75 * sum(
                    a * b * q[i - u, j - t]
                    for u, a in ((1, 0.75), (2, 0.25))
                    for t, b in ((1, 0.75), (2, 0.25))
                    if i >= u and j >= t
                )
                v[i, j] = 1 + 0.75 * (v[i - 1, j - 1] if i * j else 0)
            truth.append([q.sum(), v.sum(), q.sum(), x.sum()])
        np.testing.assert_allclose(den[1:], np.log2(truth), rtol=0, atol=1e-13)


def test_long_query_extended_range():
    # Rare directions in long matches can exceed IEEE double's exponent range.
    q = page([(x, -1, 1.0) for x in range(96)])
    b = page([(200, -1, 1.0)] * 8192)
    engine = paths.OpticalPaths(ix.Index.build([q, b, b, b, b, q[::-1]]))
    y, w = engine.score(q)
    for k in paths.METHODS:
        assert np.isfinite(y[k][0]) and np.isneginf(y[k][1:5]).all()
    assert y["chain"][0] > 1024 and y["rigid"][0] > y["chain"][0] > y["chain"][-1]
    assert y["chain"][0] == y["leading"][0]
    assert y["single"][0] == y["single"][-1]


def test_breaks_boundaries_and_empty_sites():
    a, b, c = (1, -1, 1.0), (2, -1, 1.0), (-1, -1, 1.0)
    q = page([a, c, b])
    docs = [page(v) for v in [[a], [b], [a, c, b], [b, a, c], [a, b], [a, b]]]
    scores0, _ = paths.OpticalPaths(ix.Index.build(docs)).score(q)
    expected = scores(q, docs)
    for k, y in scores0.items():
        np.testing.assert_allclose(y, expected[k], atol=2e-14)
    assert scores0["chain"][2] > scores0["chain"][3]
    assert paths.order(scores0["chain"])[:2].tolist() == [4, 5]


def test_reciprocal():
    a = np.array([1.0, 1.0, 2.0])
    b = np.array([0.3, 0.1, 0.3])
    np.testing.assert_array_equal(paths.reciprocal(a, b), shelf.fused(a, b))
    np.testing.assert_array_equal(
        paths.reciprocal(a, [0.3, -np.inf, 0.3]), shelf.fused(a, b)
    )
    with pytest.raises(ValueError):
        paths.order([np.nan, 1.0])


def test_reverse_lattice():
    from research.reading_paths import parity

    docs = [
        page([(11, 2, 0.2), (2, 3, 0.782)]),
        page([]),
        page([(1, 2, 0.4)] * 100),
        page([(2, 3, 0.2)] * 313),
    ]
    index = ix.Index.build(docs)
    prior = parity.counts([index])
    app = paths.OpticalPaths(index)
    for i in (1, 8, 29, 96):
        q = page([(2, 3, 0.2)] * i)
        forward, _ = app.score(q)
        check = parity.reverse([index], prior, q)
        np.testing.assert_allclose(
            np.stack(list(forward.values())), check, atol=1e-12, rtol=0
        )
