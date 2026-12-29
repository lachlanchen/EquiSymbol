from fractions import Fraction
from types import SimpleNamespace as NS
import numpy as np
import pytest
from equisymbol.document_eye import index as ix, shelf


def test_directory_against_concatenation():
    rng = np.random.default_rng(4843)

    def rows(n):
        return np.column_stack(
            (rng.integers(-1, 40, (n, 5)), rng.dirichlet([1] * 5, n))
        )

    pages = [rows(i) for i in (0, 1, 30, 0, 4, 60, 17, 14, 3, 0)]
    one = ix.Index.build(pages)
    joint = shelf.Directory(
        (
            ix.Index.build(pages[:2]),
            ix.Index.build(pages[2:6]),
            ix.Index.build(pages[6:]),
        )
    )
    assert [joint.locate(j) for j in range(10)] == [
        (j, k) for j, n in enumerate((2, 4, 4)) for k in range(n)
    ]
    for _ in range(10):
        q = rows(rng.integers(1, 25))
        f, w = one.features(q)
        g, work = joint.features(q)
        assert np.array_equal(f, g)
        assert w == work
    for i in (-1, 10, 1.5):
        with pytest.raises(ValueError):
            joint.locate(i)


def test_book_boundary_and_optical_selection():
    def marks(*keys):
        return np.array([[x, -1, -1, -1, -1, 1, 0, 0, 0, 0] for x in keys])

    def volume(name, *units):
        return NS(
            stamp="9",
            pin=None,
            method="bigram",
            models={},
            identities=tuple(f"{name}:{i}" for i in range(len(units))),
            index=ix.Index.build(units),
            page=lambda i: units[i],
        )

    a = volume("a", marks(8), marks(1))
    b = volume("b", marks(2), marks(1, 2))
    lib = shelf.Shelf([("a", a), ("b", b)])
    query = marks(1, 2)
    features, _ = lib.directory.features(query)
    assert list(features[:, 4] > 0) == [False, False, False, True]
    eye = NS(stamp="9", question=lambda q: NS(key="q", view=NS(marks=q)))
    search = lib.search(eye, query)
    assert search.entry()["rgb"] == "b:1"
    assert search.entry()["page"] == 2
    assert np.array_equal(search.page(), query)
    assert lib.search(eye, query, book="a").entry()["page"] == 2
    with pytest.raises(ValueError):
        shelf.Shelf([("a", a), ("a", b)])
    with pytest.raises(ValueError):
        lib.search(NS(stamp="other"), query)


def test_fusion_against_exact_arithmetic():
    x = np.array([1, 3, 2, 6, 4, 3, 4, 4, 9, 1, 8, 6, 9])
    y = x[::-1]
    order = lambda s: sorted(range(len(s)), key=lambda i: -int(s[i]))
    a, b = order(x), order(y)
    exact = [
        Fraction(1, a.index(i) + 2) + Fraction(1, b.index(i) + 2) for i in range(len(x))
    ]
    assert shelf.fused(x, y).tolist() == [float(q) for q in exact]
    assert ix.rank(shelf.fused(x, y)).tolist() == sorted(
        range(len(x)), key=lambda i: -exact[i]
    )
    with pytest.raises(ValueError):
        shelf.fused(x, y[:-1])
