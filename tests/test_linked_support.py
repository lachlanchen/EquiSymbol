"""Small exhaustive checks of the order model. No learned camera or passages."""

from collections import Counter
from itertools import permutations, product
from math import expm1
from statistics import mean
import numpy as np
import pytest

from equisymbol import reading_support as r


def test_shared_order_against_distinct_rearrangements():
    cases = 0
    for q in (tuple("abba"), tuple("abcdb"), tuple("aaaaa")):
        paths = set(permutations(q))
        for n in (1, 2, 3):
            for page in product("abc", repeat=n):
                for k in range(1, n + 1):
                    freq = Counter(path[:k] for path in paths)
                    nvalid = sum(page[i : i + k] in freq for i in range(n - k + 1))
                    terms = []
                    for p in paths:
                        a, b = r.measurement(p, page, k)
                        windows = [p[i : i + k] for i in range(len(p) - k + 1)]
                        sources = [page[i : i + k] for i in range(n - k + 1)]
                        assert a == mean(t in sources for t in windows)
                        brute = mean(
                            (len(paths) / freq[t] if t == s else 0.0)
                            for s in sources
                            for t in windows
                        )
                        assert np.isclose(expm1(b), brute, atol=1e-13, rtol=1e-13)
                        terms.append(expm1(b))
                        cases += 1
                    assert np.isclose(
                        mean(terms), nvalid / (n - k + 1), atol=1e-13, rtol=1e-13
                    )
    assert cases == sum([6, 60, 1]) * (3 + 9 * 2 + 27 * 3)


def test_ink_only_renaming():
    q = tuple("quest answer end")
    p = tuple("Ink before the correct answer or after.")
    vocab = {v: (2, 3, bytes([i, 42, 255])) for i, v in enumerate(sorted(set(q + p)))}

    def ids(seq):
        return tuple(vocab[s] for s in seq)

    y = r.features(q, p, 0.61, 4)
    assert y == r.features(ids(q), ids(p), 0.61, 4)
    assert y != r.features(q, p, 0.61, 4, reverse=True)
    assert r.measurement(q, p, 40) == (0.0, 0.0)
    assert r.measurement(tuple("aa"), tuple("zz"), 2) == (0.0, 0.0)
    assert r.features((0,) * 256, (0,) * 4096, 1.0, 96)[-1] == pytest.approx(np.log(2))
    assert len(r.features(tuple(range(256)), tuple(range(4096)), 0.0, 4)) == 12
    assert not r.decide(0.75) and r.decide(0.751)
    with pytest.raises(ValueError):
        r.features(q, p, float("nan"), 2)


def test_fit_has_unique_decision_with_constant_axes():
    from research.linked_support.fit import fit

    x = np.array(
        [
            [0.0, 3.0, 2.0, 0.0],
            [1.0, 3.0, 2.0, 1.0],
            [0.0, 3.0, 2.0, 0.0],
            [1.0, 3.0, 2.0, 1.0],
        ]
    )
    fitdata, diagnostic = fit(x, np.array([0.0, 1.0, 0.0, 1.0]))
    assert diagnostic["gradient"] < 1e-5
    w = r.Model.restore(fitdata)
    assert w(x[1]) > 0.5 > w(x[0])
    assert fitdata["scale"][1:3] == [1.0, 1.0]
    with pytest.raises(ValueError):
        r.Model.restore(dict(fitdata, scale=[0.0] * 4))
    with pytest.raises(ValueError):
        w([3])
