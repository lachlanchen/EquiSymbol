from itertools import permutations
import numpy as np
import pytest

from research.matched_gaze.rotation import certificate, check, donors


def test_cycle_is_full_and_page_local():
    pages = ["x", "x", "z", "x", "u", "z"]
    p = donors(pages)
    assert donors(pages) == p and p[4] == 4
    assert check(pages, p)["x"] == 3
    assert len({0, p[0], p[p[0]]}) == 3
    for bad in (p[:-1], [1, 0, 5, 3, 4, 2], [1, 4, 5, 0, 3, 2]):
        with pytest.raises(ValueError):
            check(pages, bad)


def test_normalization_attains_the_bound_on_every_assignment():
    addr = (0, 0, 1, 2)
    counts = np.bincount(addr)
    for other in permutations(addr):
        score = np.fromfunction(lambda i, j: 0.08 * i + 0.12 * j, (4, 3))
        flow = np.eye(3)[list(addr)] - np.eye(3)[list(other)]
        idx = np.arange(4)
        base = certificate(addr, other, score[idx, addr] - score[idx, other])
        assert abs(base["raw_sum"]) < 1e-15
        table = score + flow * 0.1 / counts
        trial = certificate(addr, other, table[idx, addr] - table[idx, other])
        target = np.sum((table - score) ** 2 * counts) / 16
        assert trial["squared"] == pytest.approx(target)
        assert trial["scaled_sum"] == pytest.approx(trial["raw_sum"] * 0.75)
    with pytest.raises(ValueError):
        certificate(addr, addr, [1, 0, 0, 0])
