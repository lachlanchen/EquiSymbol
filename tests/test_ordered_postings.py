"""Direct expansion of every one-, two- and three-mark alternative."""

from pathlib import Path
import sys
import numpy as np
import pytest
from equisymbol.document_eye import index as ix, shelf, postings as p

pytestmark = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and Path("/usr/bin/c++").is_file()),
    reason="Optional compiled Linux kernel",
)


def random(rng, n, alphabet=20):
    prob = rng.exponential(size=(n, 5))
    prob /= prob.sum(1, keepdims=True)
    ids = rng.integers(-1, alphabet, size=(n, 5))
    return np.column_stack((ids, prob))


def expanded(query, source):
    heads, num = ix.symbols(query)
    keys, val = ix.symbols(source)
    hard = np.zeros((len(heads), len(keys)))
    a = hard.copy()
    for t in range(len(heads)):
        for i in range(len(keys)):
            hard[t, i] = heads[t, 0] == keys[i, 0] and keys[i, 0] >= 0
            a[t, i] = (
                sum(
                    int(num[t, j]) * int(val[i, k])
                    for j in range(5)
                    for k in range(5)
                    if heads[t, j] == keys[i, k] and heads[t, j] >= 0
                )
                / 65025
            )
    b = np.zeros((len(heads), 10))
    for t in range(len(heads)):
        for j in range(len(keys)):
            pair = float(t >= 1 and j >= 1 and hard[t - 1, j - 1] and hard[t, j])
            x = (
                sum(
                    a[t - 1, j - i] * w / 5
                    for i, w in ((1, 4), (2, 1))
                    if t >= 1 and j >= i
                )
                * a[t, j]
            )
            y = (
                sum(
                    a[t - 2, j - i - k] * a[t - 1, j - i] * w * v / 25
                    for i, w in ((1, 4), (2, 1))
                    for k, v in ((1, 4), (2, 1))
                    if t >= 2 and j >= i + k
                )
                * a[t, j]
            )
            row = [hard[t, j], pair, a[t, j], x, y]
            b[t, :5] += row
            b[t, 5:] = np.maximum(b[t, 5:], row)
    return b


def test_independent_expansion_collisions():
    rng = np.random.default_rng(49)
    for _ in range(12):
        query = random(rng, 8, 6)
        pages = [random(rng, i, 6) for i in (0, 3, 9, 0, 5)]
        actual, _, _ = p.partials(ix.Index.build(pages), *ix.symbols(query))
        for j, page in enumerate(pages):
            np.testing.assert_allclose(
                actual[:, j, :10], expanded(query, page), rtol=1e-14, atol=1e-14
            )


def compare(model, ask):
    ref, s = model.features(ask)
    got, u = p.features(model, ask)
    assert s == u
    np.testing.assert_array_equal(got, ref)


def test_terms_weights_and_breaks():
    blank = np.array([[-1] * 5 + [1, 0, 0, 0, 0]], float)
    letter = np.array([[3, 4, 5, 6, 7, 1, 0, 0, 0, 0]], float)
    repeated = letter.repeat(4, axis=0)
    book = ix.Index.build([letter] * 4 + [blank, letter[:0]])
    compare(book, repeated)
    compare(book, blank)
    frame, meta = p.features(book, repeated)
    assert np.all(frame[:, [4, 12, 16]] == 0) and meta["matches"] == 16


def test_bitwise_join():
    rng = np.random.default_rng(440)
    for letters in (9, 241, 7900):
        a = [random(rng, j, letters) for j in (0, 5, 130, 1007, 0, 2012)]
        b = [random(rng, j, letters) for j in (1, 1203, 49, 8192)]
        q = random(rng, 17, letters)
        compare(ix.Index.build(a + b), q)
        compare(shelf.Directory((ix.Index.build(a), ix.Index.build(b))), q)


def test_empty_and_tamper():
    d = np.array([[0, -1, -1, -1, -1, 1, 0, 0, 0, 0]]).astype(float)
    inc = ix.Index.build([d, d])
    compare(ix.Index.build([d[:0]]), d)
    with pytest.raises(ValueError):
        p.features(inc, d.repeat(97, axis=0))
    with pytest.raises(ValueError):
        p.features(inc, d[:0])
    with pytest.raises(ValueError):
        p.partials(inc, *[np.empty((1, 4))] * 2)
    for bad in (np.flip(inc.codes).copy(), inc.codes * 0):
        with pytest.raises(ValueError, match="Malformed"):
            p.features(ix.Index(inc.end, inc.offsets, bad), d)
