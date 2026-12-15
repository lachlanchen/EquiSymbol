from itertools import product
from functools import lru_cache
from research.line_eye.align import feasible, placement


def brute(x, y, pos):
    @lru_cache(None)
    def path(i, j):
        if i == len(x) and j == len(y):
            return [(0, None)]
        v = []
        for a, b, price in ((1, 0, 1), (0, 1, 1), (1, 1, int(x[i : i + 1] != y[j : j + 1]))):
            if i + a <= len(x) and j + b <= len(y):
                for t, site in path(i + a, j + b):
                    edge = (j if b else None) if a and i == pos else site
                    v.append((price + t, edge))
        return v

    paths = path(0, 0)
    n = min(p for p, _ in paths)
    slots = {k for v, k in paths if v == n}
    return n, sorted(k for k in slots if k is not None), None in slots


def test_every_small_tie():
    words = [t for n in range(5) for t in product("xy", repeat=n)]
    for x in words:
        for y in words:
            for i in range(len(x)):
                assert feasible(x, y, i) == brute(x, y, i)


def test_unique_named_shapes_do_not_guarantee_locations():
    assert placement("ab", "ba", 0, (1, 2))["case"] == "ambiguous"
    assert placement("xy", "zxy", 1, (0, 1))["joint"] == "missed_correct"
    assert placement("xy", "xz", 1, (1, 2))["joint"] == "chosen_wrong"
    assert placement("xy", "x", 1, (0, 1))["case"] == "deleted"
    assert feasible("ab" * 100, "ab" * 100, 139) == (0, [139], False)
