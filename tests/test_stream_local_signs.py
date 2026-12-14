import pytest
import numpy as np
from radial.stream_inline import Mark
from radial.stream_local_signs import choose, adjacent


def test_nonrecursive():
    a, b, c, d = (Mark((i, 1, i + 20, 19), s) for i, s in zip((2, 26, 51, 74), (0.89, 0.51, 0.55, 0.10)))
    assert choose((c, b, a, d), 0.8) == (b, a)
    assert choose((c, b, a, d), 0.8, "global") == (c, b, a)
    assert choose((b, c, d), 0.8) == ()
    assert choose((b, c, d), 0) == (b, c, d)
    assert choose((b, c, d), 1) == ()
    with pytest.raises(ValueError):
        choose((Mark(a.box, float("nan")),), 0.5)


def test_odd_boxes_and_equality():
    x = (10, 1, 30, 21)
    assert adjacent(x, (42, 15, 62, 35))
    assert not adjacent(x, (43, 15, 63, 35))
    assert not adjacent(x, (42, 16, 62, 36))
    assert adjacent(x, (25, 1, 45, 21))
    assert not adjacent(x, (24, 1, 44, 21))
    assert not adjacent(x, (40, 3, 58, 12))
    assert adjacent(x, (40, 3, 58, 13))
    pair = (Mark(x, 0.8), Mark((42, 15, 62, 35), 0.5))
    assert choose(pair, 0.8) == pair


def test_envelope_and_exhaustive_neighbour_search():
    rng = np.random.default_rng(3367)
    for _ in range(32):
        marks = [
            Mark((x, y, x + w, y + h), float(rng.random()))
            for x, y, w, h in rng.integers(1, 111, (73, 4)).tolist()
        ]
        t = 0.784
        p = choose(marks, t, "ordinary")
        q = choose(marks, t)
        r = choose(marks, t, "global")
        assert set(p) <= set(q) <= set(r)
        assert bool(p) == bool(q)
        assert q == tuple(m for m in r if m in p or any(adjacent(m.box, k.box) for k in p))
