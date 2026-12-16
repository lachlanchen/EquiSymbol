"""Independent set semantics, alias tests and a lost-information witness."""

import numpy as np
import pytest

from equisymbol import evidence_runs as run


def marked(field, books, length):
    # Use actual tuples of marks. Neither the rolling fingerprint nor the
    # bit-mask implementation is used by the slow path.
    masks = [set() for _ in field]
    query = list(field)
    for d, other in enumerate(books):
        grams = {tuple(other[i : i + length]) for i in range(len(other) - length + 1)}
        for k in range(len(query) - length + 1):
            if tuple(query[k : k + length]) in grams:
                for mark in range(k, k + length):
                    masks[mark].add(d)
    return masks


def reference(q, pages):
    n = len(pages)
    all_fields = [t for t, _ in pages] + [b for _, b in pages] + [q]
    x = np.zeros((n, n + 1, len(run.LENGTHS), 12))
    for level, w in enumerate(run.LENGTHS):
        for i, (title, _) in enumerate(pages):
            for keys in marked(q, all_fields, w):
                t = {k for k in keys if k < n}
                b = {k - n for k in keys if n <= k < 2 * n}
                a = t | b
                share = 1 / len(a) if i in a else 0
                items = [i in t, i in b, i in a, 1 / len(t) if i in t else 0, share, a == {i}]
                x[i, 0, level, :6] += np.array(items) / len(q)
                for j in range(n):
                    if i == j:
                        continue
                    items = [
                        i in t and j in t,
                        i in t and j in b,
                        i in a and j in a,
                        a == {i, j},
                        i in t and j not in a,
                        share if j not in a else 0,
                    ]
                    x[i, j + 1, level, 6:] += np.array(items) / len(q)
            for keys in marked(title, all_fields, w):
                t = {k for k in keys if k < n} - {i}
                b = {k - n for k in keys if n <= k < 2 * n}
                p = b - {i}
                asked = 2 * n in keys
                items = [
                    asked,
                    i in b,
                    len(t) > 0,
                    len(p) > 0,
                    not asked and len(p) > 0,
                    asked or len(p) > 0,
                ]
                x[i, 0, level, 6:] += np.array(items) / len(title)
                for j in range(n):
                    if i == j:
                        continue
                    items = [
                        j in t,
                        j in b,
                        j in b and not asked,
                        1 / len(p) if j in p else 0,
                        j in (t | b),
                        j in b and asked,
                    ]
                    x[i, j + 1, level, :6] += np.array(items) / len(title)
    return x.reshape(n, n + 1, -1)


def array(s):
    return np.asarray(s, dtype=np.uint16)


def test_match():
    rng = np.random.default_rng(442)

    def draw(n=26):
        return rng.integers(0, 4, size=rng.integers(n), dtype=np.uint16)

    for n in (2, 3, 5, 7, 16):
        repeated = array([0] * 41 + [1] + [0] * 11)
        q = draw()
        pages = [(q, draw()), (repeated, repeated)] + [(draw(), draw(34)) for _ in range(n - 2)]
        assert np.allclose(run.rows(q, pages), reference(q, pages), rtol=1e-6, atol=2e-7)

        def rev(x):
            return array(65535 - x)

        remap = run.rows(rev(q), [(rev(a), rev(b)) for a, b in pages[::-1]])[::-1]
        z = run.rows(q, pages)
        assert np.array_equal(z[:, 0], remap[:, 0])
        assert np.array_equal(z[:, 1:], remap[:, 1:][:, ::-1])


def test_white_unknown_and_bounds():
    white = 65535
    a, b = array([0, white, 3]), array([3, 0, 3])
    pages = [(a, b), (a[1:2], a)]

    def ink(ids):
        return np.stack([np.full((32, 32), min(255, int(k)), np.uint8) for k in ids])

    assert np.array_equal(
        run.images(ink(a), [(ink(x), ink(y)) for x, y in pages]), run.rows(a, pages, [white])
    )
    assert not np.any(run.rows(a[:0], [(a[:0], a[:0])] * 2))
    for bad in ([], pages[:1], pages * 10):
        with pytest.raises(ValueError):
            run.rows(a, bad)
    for bad in (a.astype(float), a[:, None], np.array([78910], dtype="i4")):
        with pytest.raises(ValueError):
            run.rows(bad, pages)


def test_two_routes_hidden_by_single_page_summary():
    # Both collections have identical single-page rows. The bridge target
    # moves from 1 to 2 and is determined by an actual image relation.
    def ring(next_):
        return run.rows(array([0]), [(array([i]), array([j])) for i, j in enumerate(next_)])

    a, b = ring([1, 2, 3, 0]), ring([2, 3, 1, 0])
    assert np.array_equal(a[:, 0], b[:, 0])
    assert np.array_equal(a[:, 1, 2], [0, 1, 0, 0])
    assert np.array_equal(b[:, 1, 2], [0, 0, 1, 0])
