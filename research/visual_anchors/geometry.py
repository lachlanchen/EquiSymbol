"""Decide whether any interval of the proposed cuts could cover exactly the target ink."""

import numpy as np


def arrivals(positions, boxes):
    """First covering stop for each start and visible glyph, in exclusive indices.

    For a fixed glyph, most crops cannot affect coverage at all. Starting
    between two possibly relevant crops is equivalent to starting at the
    second one. Cover from that crop until reaching half of the actual ink.
    """
    n = len(boxes)
    if not 0 <= n <= 960:
        raise ValueError("Only score pages the reader can accept")
    a = np.full((n, len(positions)), n + 1, dtype=np.int32)
    coords = np.asarray(boxes, dtype=np.int32).reshape(-1, 4)
    left, top, right, bottom = coords.T
    for j, mark in enumerate(positions):
        if not mark.visible:
            continue
        x, y = mark.x, mark.y
        hh, ww = mark.ink.shape
        candidates = np.flatnonzero((left < x + ww) & (right > x) & (top < y + hh) & (bottom > y))
        if not len(candidates):
            continue
        total = mark.ink.sum(dtype=np.int64)
        assert total > 0
        regions = [
            (
                slice(max(top[c] - y, 0), min(bottom[c] - y, hh)),
                slice(max(left[c] - x, 0), min(right[c] - x, ww)),
            )
            for c in candidates
        ]
        from_start = 0
        covered = np.empty_like(mark.ink)
        for f, c in enumerate(candidates):
            covered.fill(0)
            for i in range(f, len(candidates)):
                focus = regions[i]
                covered[focus] = mark.ink[focus]
                if 2 * covered.sum(dtype=np.int64) >= total:
                    a[from_start : c + 1, j] = candidates[i] + 1
                    break
            else:
                break
            from_start = c + 1
    return a


def reachable(a, visible, spans, limit=96):
    """Return one physical witness or None. Check every accepted occurrence."""
    n, m = a.shape
    if n == 0:
        return None
    printed = np.zeros(m, bool)
    printed[list(visible)] = True
    largest = np.minimum(n, np.arange(n) + limit)
    for lo, hi in spans:
        if not 0 <= lo < hi <= m:
            raise ValueError("Reference exceeds the printed page")
        target = printed.copy()
        target[:lo] = False
        target[hi:] = False
        if not target.any():
            raise ValueError("Target has no visible ink")
        complete = a[:, target].max(1)
        first_other = a[:, printed & ~target].min(1, initial=n + 1)
        ok = np.flatnonzero((complete <= largest) & (complete < first_other))
        if len(ok):
            i = int(ok[0])
            return [i, int(complete[i]), int(lo), int(hi)]
    return None


def sole_center(positions, boxes):
    """Printed site for each crop enclosing a single typesetter centre."""
    if not boxes:
        return []
    x, y = np.asarray([p.center for p in positions]).T
    left, top, right, bottom = np.asarray(boxes)[:, :, None].transpose(1, 0, 2)
    take = (left <= x) & (top <= y) & (x < right) & (y < bottom)
    return np.where(take.sum(1) == 1, take.argmax(1), -1).tolist()
