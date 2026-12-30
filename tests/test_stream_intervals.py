from itertools import product
import numpy as np
from research.stream_camera import intervals as f, attainable as oracle


def test_all_short_nonmonotone_boxes():
    cover = [tuple(j for j in range(3) if (mask >> j) & 1) for mask in range(8)]
    total = 0
    for vals in product(cover, repeat=3):
        bits = [sum(1 << i for i in cell) for cell in vals]
        for want in cover:
            for c in range(1, 4):
                total += 1
                assert f.intervals(vals, set(want), c) == oracle.scan(
                    bits, set(want), c
                )
    assert total == 12288


def test_overlapping_larger_planes():
    rng = np.random.default_rng(31389)
    for _ in range(150):
        arr = rng.uniform(size=(103, 85)) < 0.076
        r = [tuple(np.flatnonzero(x).tolist()) for x in arr]
        bits = [sum(1 << i for i in cell) for cell in r]
        own = set(rng.choice(85, size=int(rng.integers(85)), replace=False).tolist())
        c = int(rng.integers(1, 97))
        assert f.intervals(r, own, c) == oracle.scan(bits, own, c)


def test_reaches_fails_recovers():
    windows = [tuple(range(20)) + tuple(range(31, 36)), (36,), tuple(range(20, 24))]
    same = f.intervals(windows, set(range(24)), 96)
    assert (0, 1) in same and (0, 2) not in same and (0, 3) in same


def test_ownership():
    for n in (1, 96, 412, 1780, 4096):
        for q in (1, 112, 256):
            assert len(oracle.legal(n, q)) == n
