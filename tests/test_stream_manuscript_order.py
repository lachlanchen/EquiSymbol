from itertools import product
import pytest
import numpy as np
from research import stream_manuscript_order as m


def brute(edges, i, j, used, unordered):
    key = tuple(t for t in edges if t[0] > i and (unordered or t[1] > j) and t[1] not in used)
    return max((1 + brute(key, a, b, used | {b}, unordered) for a, b in key), default=0)


def test_every_three_by_three_graph_has_certified_optima():
    square = list(product(range(3), range(2, -1, -1)))
    for bitset in range(512):
        e = [t for i, t in enumerate(square) if (1 << i) & bitset]
        walk, piles = m.reading(e)
        assert m.certify(e, walk, piles) == brute(e, -1, -1, set(), False)
        assert len(m.spatial(e, 3, 3)) == brute(e, -1, -1, set(), True)


def test_same_bbox_overlap_and_exact_halves():
    q = [[0, 0, 12, 10], [0, 0, 12, 10], [6, 0, 12, 10]]
    refs = [[0, 0, 6, 10], [6, 0, 12, 10]]
    v = m.measure(refs, q)
    assert v["counts"] == dict(labels=2, returned=3, ordered=2, spatial=2, edges=5)
    assert m.f1(2, 3, 2) == 0.8
    assert m.possible(refs, [[0, 0, 13, 10]]) == []
    assert m.possible(q, q[:1]) == [(0, 0), (1, 0), (2, 0)]
    assert m.certify(*([[]] * 3)) == 0


def test_order_not_coverage():
    r = m.xyxy([[14, 16, 5, 6], [60, 60, 12, 12], [8, 41, 5, 5]])
    assert m.measure(r, r[::-1])["counts"]["ordered"] == 1
    assert m.measure(r, r[::-1])["counts"]["spatial"] == 3
    assert m.measure(r, [])["counts"]["ordered"] == 0
    assert m.f1(0, 1, 0) == 0.0 and m.f1(0, 0, 0) == 1.0


def test_bad_coordinates_and_false_witnesses():
    for bad in ([[0, 0, 1, 0]], [[-1, 1, 3, 3]], np.array([[0.5, 2.0, 4.0, 6.0]])):
        with pytest.raises(ValueError):
            m.possible([], bad)
    e = [(0, 0), (1, 1)]
    for chain, piles in [([(0, 0)], [0, 0]), ([(0, 0), (1, 0)], [0, 1]), (e, [1, 2]), (e, [1])]:
        with pytest.raises(ValueError):
            m.certify(e, chain, piles)
    with pytest.raises(ValueError):
        m.reading([(0, 0), (0, 1)])
