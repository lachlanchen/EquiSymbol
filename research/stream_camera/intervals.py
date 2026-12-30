"""Exact interval sweep for the physical reach of a reading.

A box can cover any number of centers. Several boxes can cover the same
center. Once indexed, even an answer crossing a line break needs no layout
assumption. The caller supplies external annotations only during evaluation.
"""

from collections import Counter

import numpy as np


def memberships(layout, text, rectangles):
    """One tuple of distinct nonspace character indices per detector proposal."""
    if len(layout) != len(text):
        raise ValueError("Misaligned reference")
    x, y = np.asarray(layout, dtype="f8")[:, :2].T
    visible = np.array([not c.isspace() for c in text])
    mask = visible[None, :]
    a, b, u, v = np.asarray(rectangles, dtype="i4").T
    box = (a[:, None] <= x) & (x < u[:, None]) & (b[:, None] <= y) & (y < v[:, None])
    return [tuple(x.nonzero()[0].tolist()) for x in box & mask]


def boundaries(slices, limit):
    """Least exclusive end reaching the quota at each possible start.

    Return n+1 for no such end. Membership multiplicity is needed to know
    whether removing one overlapping cut really removes an occurrence.
    """
    if limit <= 0:
        raise ValueError("The quota must be positive")
    n = len(slices)
    live = Counter()
    right = 0
    for left in range(n):
        while right < n and len(live) < limit:
            live.update(slices[right])
            right += 1
        if len(live) < limit:
            yield from [n + 1] * (n - left)
            return
        yield right
        for j in slices[left]:
            live[j] -= 1
            if not live[j]:
                del live[j]


def bands(slices, gold, capacity):
    """Inclusive bands of exclusive ends. The union is exact, not disjoint."""
    n = len(gold)
    if not n or capacity < 1:
        return
    goal = (4 * n + 4) // 5
    inside = [tuple(i for i in z if i in gold) for z in slices]
    exterior = [tuple(i for i in z if i not in gold) for z in slices]
    for b in range(goal // 4, n // 4 + 1):
        left = boundaries(inside, max(goal, 4 * b))
        stop = boundaries(exterior, b + 1)
        for i, (lo, after) in enumerate(zip(left, stop, strict=True)):
            hi = min(i + capacity, after - 1)
            if lo <= hi:
                yield i, lo, hi


def intervals(slices, gold, capacity):
    return {
        (i, j) for i, a, b in bands(slices, gold, capacity) for j in range(a, b + 1)
    }
