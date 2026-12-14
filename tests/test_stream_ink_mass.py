from itertools import product
import numpy as np
import pytest
from PIL import Image
from radial import stream_ink_mass as m


def manual(g):
    groups = []
    mask = g > 0
    fg = (~mask) if 2 * int(mask.sum()) >= mask.size else mask
    left = set(map(tuple, np.argwhere(fg)))
    while left:
        todo = [left.pop()]
        size = 0
        while todo:
            i, j = todo.pop()
            size += 1
            for x, y in product(range(i - 1, i + 2), range(j - 1, j + 2)):
                if (x, y) in left:
                    left.remove((x, y))
                    todo.append((x, y))
        groups.append(size)
    return sorted(groups)


def test_every_small_raster():
    for cell in product([0, 255], repeat=9):
        g = np.array(cell, dtype="u1").reshape(3, 3)
        assert sorted(m.components(g)) == manual(g)


def test_diagonals_and_dark_ties():
    g = np.full((4, 4), 255, dtype="u1")
    np.fill_diagonal(g, 0)
    assert m.components(g) == m.components(255 - g) == (4,)
    g = np.full((4, 4), 255, dtype="u1")
    g[0] = g[-1] = 0
    assert m.components(g) == (4, 4) and m.components(255 - g) == (8,)
    assert not m.dominant(()) and m.dominant((4, 4))
    assert not m.dominant((4, 4, 1))
    with pytest.raises(ValueError):
        m.components(np.full((1001, 4000), 255, dtype="u1"))


def test_exact_dominance():
    for areas in product(range(1, 9), repeat=4):
        keys = [i for i, n in enumerate(areas) for _ in range(n)]
        matches = sum(i == j for i in keys for j in keys)
        assert m.dominant(areas) == (2 * matches >= len(keys) ** 2)
        if m.dominant(areas):
            assert 2 * max(areas) >= sum(areas)
    for bad in ((True,), (0,), (-1, 5), (1.5,)):
        with pytest.raises(ValueError):
            m.dominant(bad)


def test_no_unconditional_rescue():
    geometry = (200, 100)
    sets = [(20, 9, (35, 4, 4)), (10, None, ())]

    def check(score):
        return {
            mode: m.allowed(m.Plan(0, 2, score, (100,)), geometry, sets, 19, 0.95, mode)
            for mode in m.METHODS
        }

    assert check(0.95) == dict(pitch=True, square=True, ink=False, mass=False)
    assert all(check(0.951).values())
    sets[0] = (20, 9, (9, 9, 9))
    assert check(0.999) == dict(pitch=True, square=True, ink=False, mass=False)
    sets[0] = (None, None, (7,))
    assert not any(check(0.999).values())
    with pytest.raises(ValueError):
        m.allowed(m.Plan(0, 2, 0.99, (100,)), geometry, sets[:1], 19, 0.95, "ink")


def test_square_confidence():
    for c in (0.96875, 0.98, 0.99609375, 0.9999):
        p = m.Plan(0, 2, c, (50,))
        status = [m.allowed(p, (100, 100), [(4, None, ())] * 2, 19, 0.9375, mode) for mode in m.METHODS]
        assert status == [c > 0.96875, c > 0.99609375, c > 0.96875, c > 0.99609375]


def test_all_mode_agreement():
    x = np.zeros((120, 240), dtype="u1")
    x[:, ::3] = 255
    x[0, :] = 255
    image = Image.fromarray(x).convert("RGBA")
    p = m.Plan(0, 2, 0.999, (120,))
    left, right = [m.properties(image, p, 19, all_modes=b) for b in (False, True)]
    assert all(a > 19 and c for a, _, c in left)
    for k in ("ink", "mass"):
        assert m.allowed(p, image.size, left, 19, 0.95, k) == m.allowed(
            p, image.size, right, 19, 0.95, k
        )
