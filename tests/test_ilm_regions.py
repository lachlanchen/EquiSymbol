"""Check the region projector independently on exhaustive small grids and gaps."""

import numpy as np
import pytest
from radial.ilm.regions import Grid, Address


def scalar(a, b):
    x, y, r, d = a
    l0, t0, u, v = b
    if not y <= (t0 + v) * 0.5 < d:
        return 0.0
    w = max(0, min(r, u) - max(x, l0)) * max(0, min(d, v) - max(y, t0))
    return w / ((r - x) * (d - y) + (u - l0) * (v - t0) - w)


def test_enumeration():
    rng = np.random.default_rng(77)
    for step in [2, 6, 39]:
        boxes = []
        lines = []
        for j in range(4):
            for i in range(step):
                x = 6 * i
                y = 10 * j
                boxes.append([x, y, x + int(rng.integers(2, 8)), y + int(rng.integers(4, 13))])
                lines.append(j)
        grid = Grid(boxes, lines)
        raw = []
        for start in range(len(lines)):
            stop = min((lines[start] + 1) * step, start + 32)
            for end in range(start + 1, stop + 1):
                a, b, c, d = zip(*boxes[start:end])
                raw.append(((min(a), min(b), max(c), max(d)), start, end - start))
        for _ in range(40):
            x, y = rng.integers(-1, step * 6), rng.integers(-1, 44)
            truth = [x, y, x + int(rng.integers(2, 18)), y + int(rng.integers(2, 12))]
            best = max(raw, key=lambda c: scalar(c[0], truth))
            actual = grid.nearest(truth)
            if scalar(best[0], truth) == 0.0:
                assert actual is None
            else:
                assert actual.address == Address(*best[1:])
                assert actual.area == scalar(best[0], truth)
                assert actual.hit == (actual.area >= 0.5)


def test_gaps_kept():
    g = Grid([(0, 1, 3, 7), (4, 2, 6, 8), (5, 10, 7, 12)], [0, 0, 3])
    t = g.nearest([0, 1, 6, 8])
    assert t.address == Address(0, 2) and t.hit
    assert list(g.centres(t.address, [(0, 1), (3, 1), (4, 2), (2, 7), (6, 7)])) == [
        True,
        False,
        True,
        False,
        False,
    ]
    with pytest.raises(ValueError):
        g.slice(Address(1, 2))
    with pytest.raises(ValueError):
        g.nearest([4, 0, 3, 6])
    with pytest.raises(ValueError):
        g.nearest([1, 2, float("nan"), 8])
    with pytest.raises(ValueError):
        g.nearest([1, 2, float("inf"), 8])
    assert g.nearest([0, 8, 4, 10]) is None


def test_boundary_failures_and_ties():
    box = (3, 3, 7, 7)
    assert Grid([box] * 3, [1, 1, 2]).nearest(box).index == 0
    with pytest.raises(ValueError):
        Grid([box] * 3, np.array([1, 0, 2], dtype="u4"))
    with pytest.raises(ValueError):
        Grid([box], [1.4])
    with pytest.raises(ValueError):
        Grid([box], [0, 0])
    with pytest.raises(ValueError):
        Grid([(0, 0, 2**36, 5)], [0])
