"""Crossed question identity at fixed page location."""

import numpy as np
import pytest
from research.glyph_context import same_page as s


def test_identity():
    z = np.random.Generator(np.random.PCG64(4))
    q = z.normal(size=(4, 21, 6))
    x, y = z.normal(size=(2, 21, 6))
    v = s.score(*q)
    w = s.score(q[0] + x, q[1] + x, q[2] + y, q[3] + y)
    assert v["cosine"] == pytest.approx(w["cosine"], abs=1e-13)
    assert v["sign"] == w["sign"] and w["drift"] < 1e-11
    assert s.score(q[0], q[0], *q[2:])["inactive"] == 1
    pos = s.score(*q[:2], *q[:2])
    neg = s.score(*q[:2], q[1], q[0])
    assert pos["cosine"] == pytest.approx(1) and neg["cosine"] == pytest.approx(-1)
    result = s.summary([dict(v, positions=7) for v in (pos, neg)], 50)
    assert abs(result["cosine"]) < 1e-14 and result["balance"] == 0


def test_selection():
    f = np.array([1, 7, 7, 2, 7, 7, 3, 7, 7, 3, 4, 5], dtype="<u2")
    records = np.array(
        [(0, 0, 3 * i, 1, 3) for i in range(4)],
        dtype=[(q, int) for q in ["base", "group", "first", "question", "total"]],
    )
    s1 = np.array([0, 2, 3, 1, 7, 9, 1, 7, 9, 1, 7, 9])
    pairs, z = s.select(records, f, s1, [1, 1, 1, 1])
    assert z["pages"] == 2 and pairs == [(1, 2, 0, True)]
    pairs, z = s.select(records, f, s1, [1, 1, 0, 1])
    assert pairs == [(0, 1, 0, False)]
    y = s.contrast(
        np.eye(4), np.array([0, 1, 0, 0]), np.array([True, False, True, True]), np.array([3, 1])
    )
    np.testing.assert_allclose(y.sum(0), 0, atol=1e-13)
