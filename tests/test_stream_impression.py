import math
from itertools import product
import numpy as np
import pytest
from radial.stream_impression import expected, LENGTHS
from radial.stream_glance_cpu import layout


def indicator(q, x):
    idx = {s: i for i, s in enumerate(dict.fromkeys(q + x))}
    z = np.array([idx[c] for c in q + x], np.int32)
    return layout(z, len(q))[:, 8:].astype("d")


def exhaustive(q, x, y, p):
    total = np.zeros((len(q) + len(x), 10), "d")
    for choices in product([0, 1], repeat=len(x)):
        page = "".join((x, y)[v][i] for i, v in enumerate(choices))
        mass = math.prod((p[i] if v else 1 - p[i]) for i, v in enumerate(choices))
        total += mass * indicator(q, page)
    return total


@pytest.mark.parametrize(
    "q,x,y",
    [
        ("aaa", "aaaa", "aabb"),
        ("aa", "bbb", "aaa"),
        ("abababa", "babbbaba", "ababbaaa"),
        ("abaaba", "001111", "aaaaaa"),
        ("a", "aa", "bb"),
        ("aaabbb", "a", "a"),
        ("aaa", "bbbb", "aaaa"),
    ],
)
def test_all(q, x, y):
    for p in [np.full(len(x), 0.5), np.linspace(0.1, 0.97, len(x)), np.zeros(len(x)), np.ones(len(x))]:
        a, b = expected(q, x, y, p)
        assert np.max(abs(a - exhaustive(q, x, y, p))) < 2e-13
        assert np.array_equal(a[len(q) :], b[len(q) :])


def test_self_overlap():
    # aa occurs in aaa, aab and baa. Treating the starts as independent
    # counts too much. ab cannot occupy both starts and gives the opposite sign.
    good, bad = expected("aa", "bbb", "aaa", [0.5] * 3)
    assert good[0, 2] == 3 / 8 and abs(bad[0, 2] - 7 / 16) < 1e-15
    good, bad = expected("ab", "bbb", "aaa", [0.5] * 3)
    assert good[0, 2] == 0.5 and abs(bad[0, 2] - 7 / 16) < 1e-15


def test_repeat():
    a, _ = expected("aaaa", "ab", "aa", [1, 0.32])
    assert a[4, 2] == 0.32
    assert np.all(a[:3, 2] == 0.32)


def test_deterministic():
    for n in range(1, 24):
        rng = np.random.default_rng(n)
        q, x, y = ["".join(rng.choice(list("abc"), size=k)) for k in (17, n, n)]
        p = rng.choice([0, 1], size=n)
        a, b = expected(q, x, y, p)
        z = indicator(q, "".join((x, y)[v][i] for i, v in enumerate(p)))
        assert np.array_equal(a, z) and np.array_equal(a, b)


def test_ranges():
    for q, a, b, c in (
        ("", "a", "b", [0.1]),
        ("a", "b", "", ""),
        ("a", "a", "b", [1.00001]),
        ("a", "b", "a", [float("nan")]),
        ("a" * 960, "b", "a", [0]),
    ):
        with pytest.raises((TypeError, ValueError)):
            expected(q, a, b, c)


def test_run_of_heads():
    for k in LENGTHS:
        m = 800
        a, _ = expected("a" * k, "a" * m, "b" * m, [0.5] * m)
        amounts = [1] + [0] * (k - 1)
        for _ in range(m):
            amounts = [sum(amounts), *amounts[:-1]]
        assert abs(a[0, 2 * LENGTHS.index(k)] - (1 - sum(amounts) / 2**m)) < 5e-13
