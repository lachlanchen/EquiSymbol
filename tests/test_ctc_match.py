"""Full path enumeration. No trained weights or publisher cases."""

from itertools import product
from collections import defaultdict

import numpy as np
import pytest
from equisymbol.document_eye.ctc_match import collision, affinity, best_path, hard_law


def exhaustive(table):
    law = defaultdict(float)
    norm = table / table.sum(-1, keepdims=True)
    for z in product(range(table.shape[1]), repeat=len(table)):
        word = tuple(x for j, x in enumerate(z) if x and (j == 0 or x != z[j - 1]))
        if word:
            law[word] += float(np.prod([norm[j, t] for j, t in enumerate(z)]))
    return law


def test_all_moves_and_silent_schedules():
    gen = np.random.default_rng(7193)
    m = 0
    for alphabet, span in [(2, 6), (3, 5), (4, 4)]:
        for left, right in product(range(1, span + 1), repeat=2):
            x = gen.integers(0, 6, (left, alphabet))
            y = gen.integers(0, 6, (right, alphabet))
            x[:, 0] += 1
            y[:, 1] += 1
            a, b = exhaustive(x), exhaustive(y)
            expected = sum(a[v] * b[v] for v in a.keys() & b.keys())
            assert collision(x, y)[0] == pytest.approx(expected, abs=2e-15)
            assert collision(y, x)[0] == pytest.approx(expected, abs=2e-15)
            m += 1
    assert m == 77


def test_exact_short_sequences():
    seq = [bytes(x) for x in [[], [1], [2], [1, 1], [1, 2], [2, 1], [2, 2]]]
    for a in seq:
        x = hard_law(a, 3)
        assert best_path(x) == [a]
        for b in seq:
            y = hard_law(b, 3)
            assert collision(x, y)[0] == int(bool(a) and a == b)
    assert not affinity(hard_law(b"", 3), hard_law(b"", 3))[0]


def test_posterior_preserves_an_unlikely_repeat():
    almost = np.array([[0, 1], [1e-26, 1], [0, 1]], np.float64)
    repeated = hard_law(bytes([1, 1]), 2)
    assert collision(repeated, almost)[0] == 1e-26
    assert best_path(almost) == [bytes([1])]


def test_symmetry_broadcast_and_cached_norm():
    g = np.random.default_rng(3424)
    x = g.random((5, 23, 27)).astype("f")
    y = g.random((14, 27)).astype("f")
    same = collision(x, x)
    np.testing.assert_allclose(affinity(x, x), 1, rtol=3e-13)
    np.testing.assert_allclose(affinity(x, y), affinity(y, x, same), rtol=2e-14)
    np.testing.assert_allclose(collision(x, y), [collision(y, t)[0] for t in x])
    with pytest.raises(ValueError):
        affinity(y, x, same[:-1])


def test_different_paths_can_choose_a_different_common_word():
    a = np.array([[0.42, 0.58], [0.51, 0.49], [0.42, 0.58]])
    b = hard_law(bytes([1]), 2)
    c = hard_law(bytes([1, 1]), 2)
    assert best_path(a) == best_path(c)
    assert collision(a, b)[0] > collision(a, c)[0]


@pytest.mark.parametrize(
    "law", [[], [[-1, 1]], [[0, 0]], [[1, np.nan]], np.ones((257, 2)), np.ones((2, 1))]
)
def test_guard(law):
    with pytest.raises(ValueError):
        collision(law, law)
