"""Exact small embeddings and adversarial leakage cases."""

from itertools import combinations, product
import numpy as np
from research.line_binding import stability as s


def test_earliest_best_injection():
    for n in range(1, 5):
        for m in range(n, 6):
            for letters in product((0, 1), repeat=n + m):
                x, y = letters[:n], letters[n:]
                _, ids = s.alignment(x, y)
                best = max(
                    combinations(range(m), n), key=lambda c: sum(x[j] == y[k] for j, k in enumerate(c))
                )
                assert tuple(ids) == best
    assert s.binding(list(range(96)), [0, 1000, *range(1, 96)])[0] == "too_wide"
    assert s.binding([1, 2], [2])[0] == "short"
    assert s.binding([1], [])[0] == "empty"
    assert s.binding([1], [1] * 257)[0] == "outside"


def test_lost_to_a_new_cell_and_retained_bad_ink():
    t = np.zeros((1, 1))
    z = np.array([[2 * np.log(0.1), -np.inf], [-np.inf, 2 * np.log(0.9)]])
    k = s.binding([2], [2, 3])[1]
    r = s.compare(t, z, k, {(0, 1)}, {(0, 1)})
    assert abs(r["conditional"]) < 1e-14 and abs(r["leak"] - 0.9) < 1e-14
    assert not r["agrees"] and r["lost_new"] and not r["certificate"]
    r = s.compare(t, t, s.binding([2], [3])[1], {(0, 1)}, set())
    assert r["certificate"] and r["certified_wrong_ink"]


def test_irregular_insertions_and_ties():
    r = np.random.default_rng(99)

    def legal(n, wide=10):
        m = np.triu(r.normal(size=(n, n)) * wide)
        m[np.tril_indices(n, k=-1)] = -np.inf
        return m

    for _ in range(200):
        x = list(range(7))
        y = [-1, *x[:3], -2, *x[3:]]
        b = s.binding(x, y)[1]
        u = legal(len(x))
        v = legal(len(y))
        s.compare(u, v, b, set(), set())
        i, j, a, c = b
        v[a, c] = u[i, j] + 50
        f = s.compare(u, v, b, set(), set())
        assert f["agrees"] and not f["lost_new"]
    a = legal(4, 0)
    f = s.compare(a, a, s.binding(list(range(4)), list(range(4)))[1], set(), set())
    assert f["ties"] and not f["certificate"]
