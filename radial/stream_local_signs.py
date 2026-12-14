"""One pass of local hysteresis on fixed region scores.

A weak region may join an original anchor but cannot authorize the next region.
All accepted candidates retain their initial rectangle, order and score.
"""

from __future__ import annotations

from collections import defaultdict
from math import isfinite

from .stream_regions import Regions


def adjacent(a, b):
    x, y, r, s = a
    u, v, q, t = b
    return (
        abs(y + s - v - t) < 30
        and max(x - q, u - r) <= 12
        and 4 * max(0, min(q, r) - max(x, u)) <= min(r - x, q - u)
        and (t - v) <= 2 * (s - y)
        and (s - y) <= 2 * (t - v)
    )


def choose(proposals, threshold, mode="local"):
    if not 0 <= threshold <= 1 or mode not in ("ordinary", "global", "local"):
        raise ValueError("Expected a detector threshold and a known policy")
    marks = tuple(proposals)
    buckets = defaultdict(list)
    for m in marks:
        x, y, r, s = m.box
        if (
            not 0 <= m.probability <= 1
            or not all(map(isfinite, m.box))
            or not (0 <= x < r and 0 <= y < s)
        ):
            raise ValueError("Invalid region")
        if m.probability >= threshold:
            buckets[int((y + s) // 30)].append(m.box)

    def keep(m):
        p = m.probability
        if p >= threshold:
            return True
        if mode == "ordinary" or 4 * p < threshold * (1 + 3 * p):
            return False
        if mode == "global":
            return True
        _, a, _, b = m.box
        row = int((a + b) // 30)
        return any(adjacent(m.box, z) for k in (row - 1, row, row + 1) for z in buckets.get(k, ()))

    return tuple(m for m in marks if keep(m))


class LocalSigns(Regions):
    def candidates(self, image, *, floor=None):
        return choose(self.propose(image), self.threshold if floor is None else floor)
