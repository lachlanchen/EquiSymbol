from math import exp
from itertools import product
import numpy as np
import pytest
from shapely.geometry import box
from equisymbol.visual_dialogue import surface_decision as d
from research.surface_decision.native import Solver


@pytest.fixture(scope="module")
def cpu():
    return Solver()


def check(cpu, b, f, exhaust=False):
    menu = d.prepare(b, f)
    ref, weights = cpu.distribute(b, [f, np.zeros(len(f))])
    assert np.array_equal(menu.weights, weights[:, 0])
    v = ref[:, 0]
    k = max(range(len(f)), key=lambda i: (int(v[i]), f[i], -i))
    full = cpu.compare(b, f, True)
    fast = cpu.compare(b, f)
    plain = d.choose(b, f)
    for c in (full, fast, plain):
        assert (c.index, c.support, c.total) == (k, int(v[k]), int(sum(menu.weights)))
    assert full.tests == len(b) * (len(b) - 1) // 2
    assert fast.tests <= len(b) * (len(b) - 1)
    if exhaust:
        # Independent intersection and convex hull in the original coordinate system.
        rectangles = [box(*r) for r in b]
        covered = np.array(
            [
                [
                    2 * a.intersection(z).area >= a.union(z).convex_hull.area
                    for z in rectangles
                ]
                for a in rectangles
            ],
            bool,
        )
        xy = menu.boxes.astype(np.int64)
        assert np.array_equal(covered, d._covered(xy[:, None, :], xy[None, :, :]))
        assert np.array_equal(covered @ weights, ref)
    return fast


@pytest.mark.parametrize("m", [1, 2, 8, 6000])
def test_sharp(cpu, m):
    # Every rectangle has its own address. The unique best action has zero weight.
    b = [[0, 0, 4, 1], [1, 0, 5, 1]] + m * [[2, 0, 6, 1]]
    f = [0, -60] + [0] * m
    fast = check(cpu, b, f, m < 10)
    assert fast.index == 1 and fast.support == fast.total == (m + 1) * d.SCALE
    assert d.identical(d.prepare(b, f)).index == (2 if m > 1 else 0)
    # Traversal follows score order, so the zero-vote action is *last*.
    # First m, first at the other end m, remaining duplicates m-1, final m+1.
    assert fast.tests == 4 * m


def test_every_geometry(cpu):
    # All possible pairs of small boxes, including adjacency, containment, half and overlap ties.
    b = [(x, y, X, Y) for x, y, X, Y in product(range(5), repeat=4) if x < X and y < Y]
    f = np.linspace(-1.467, 4.339, len(b))
    check(cpu, b, f, True)
    enlarged = [[u * 25_000_000 for u in row] for row in b]
    check(cpu, enlarged, f, True)


def test_degenerate(cpu):
    singleton = check(cpu, [[0, 0, 1, 1]], [-65.3], True)
    assert singleton.index == singleton.tests == 0
    b = [[0, 0, 2, 1], [0, 0, 1, 1], [1, 0, 2, 1], [8, 8, 9, 9]]
    assert check(cpu, b, [0, 2, 1, 2], True).index == 0
    # Identical coverage, ties by native score then raster order even if weights coincide.
    b = [[0, 0, 2, 1]] * 3
    assert check(cpu, b, [-1e-25, 0.0, 0.0], True).index == 1
    assert check(cpu, b, [1e308, 0.0, -1e308], True).index == 0


def test_random(cpu):
    rng = np.random.Generator(np.random.PCG64(1200465))
    for j, n in enumerate([9, 36, 111, 809, 2049, 6400]):
        frame = 512
        start = rng.integers(0, frame, (n, 2))
        end = start + rng.integers(1, 135, (n, 2))
        b = np.column_stack((start, end))
        for z in (np.zeros(n), rng.uniform(-60, 0, n), rng.normal(size=n) * 6):
            check(cpu, b, z, j < 2)
        if n == 6400:
            b[:] = [0, 5, 19, 13]
            ans = check(cpu, b, np.zeros(n))
            assert ans.total == n * d.SCALE and ans.index == 0


def test_floor_is_one_sided():
    x = np.array([0.0, -51.1, -0.75, -0.22, -0.375])
    q = d.prepare([[0, 0, 1, 1]] * len(x), x).weights
    gap = np.exp(x) - np.ldexp(q.astype(np.float64), -48)
    assert np.all((0 <= gap) & (gap < 1 / d.SCALE)) and exp(x[1]) > 0 and not q[1]


def test_bad_geometry(cpu):
    for b, f in (
        ([], []),
        ([[0, 0, 0, 1]], [0]),
        ([[1, 2, 3, 4]], []),
        ([[0, 1, 2, 3]], [np.nan]),
        ([[0.0, 0.0, 4.0, 1.0]], [2]),
        ([[-1, 0, 4, 4]], [2]),
        ([[0, 0, 100000001, 4]], [2]),
        ([[0, 0, 1, 2]] * 6401, np.zeros(6401)),
    ):
        with pytest.raises(ValueError):
            cpu.compare(b, f)
        with pytest.raises(ValueError):
            d.choose(b, f)
