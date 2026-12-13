"""Assignment of physical rectangles, with an optimality witness for order.

Do not first pick an unordered assignment. In the presence of ties
that can discard a longer feasible reading even at IoU exactly 1/2.
"""

from __future__ import annotations

from bisect import bisect_left

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def rectangles(values):
    if not len(values):
        return np.empty((0, 4), dtype=np.int64)
    r = np.asarray(values)
    if r.shape != (len(values), 4) or r.dtype.kind not in "iu" or r.max() > 1_000_000 or r.min() < 0:
        raise ValueError("Expected bounded integer pixel rectangles")
    r = r.astype(np.int64, copy=False)
    if (r[:, 2:] <= r[:, :2]).any():
        raise ValueError("Reversed or empty rectangle")
    return r


def xyxy(raw):
    r = np.asarray(raw).copy().reshape(-1, 4)
    r[:, 2:] += r[:, :2]
    return rectangles(r)


def possible(truth, out):
    """Sorted by true index, then by DECREASING emitted index within each row."""
    t = rectangles(truth)
    q = rectangles(out)
    if not len(t) or not len(q):
        return []
    u, v, r, s = q[::-1].T
    a = (r - u) * (s - v)
    edges = []
    for begin in range(0, len(t), 128):
        x, y, w, h = t[begin : begin + 128].T[:, :, None]
        dx = np.maximum(0, np.minimum(w, r) - np.maximum(u, x))
        dy = np.maximum(0, np.minimum(h, s) - np.maximum(v, y))
        # 2I >= A+B-I. Include equality exactly.
        i, j = np.nonzero((3 * dx) * dy >= (w - x) * (h - y) + a)
        edges.extend(zip((i + begin).tolist(), (len(q) - 1 - j).tolist(), strict=True))
    return edges


def reading(edges):
    """Return a longest strict chain and antichain cover of the same size.

    An existing top at output coordinate >= j cannot precede this edge.
    Piling incoming edges onto the first such top makes every pile an
    antichain. The top of the previous pile was a strict predecessor.
    """
    levels = []
    tops = []
    locations = []
    back = []
    for k, (i, j) in enumerate(edges):
        if k and not (edges[k - 1][0] < i or (edges[k - 1][0] == i and edges[k - 1][1] > j)):
            raise ValueError("Edges out of canonical order")
        h = bisect_left(tops, j)
        levels.append(h)
        back.append(locations[h - 1] if h else None)
        if h == len(tops):
            tops.append(j)
            locations.append(k)
        else:
            tops[h] = j
            locations[h] = k
    walk = []
    p = locations[-1] if locations else None
    while p is not None:
        walk.append(edges[p])
        p = back[p]
    return walk[::-1], levels


def certify(edges, walk, levels):
    if len(edges) != len(levels):
        raise ValueError("Missing dual witness")
    before = {}
    lower = set(walk)
    for e, h in zip(edges, levels, strict=True):
        if not 0 <= h < len(walk):
            raise ValueError("Out of range")
        if h in before:
            i, j = before[h]
            if i > e[0] or j < e[1]:
                raise ValueError("Comparable edges in a pile")
        before[h] = e
        lower.discard(e)
    if lower or any(a >= c or b >= d for (a, b), (c, d) in zip(walk, walk[1:])):
        raise ValueError("Invalid ordered assignment")
    return len(walk)


def spatial(edges, m, n):
    if not edges:
        return []
    left, right = zip(*edges)
    matrix = csr_matrix((np.ones(len(edges), dtype=np.int8), (left, right)), shape=(m, n))
    result = maximum_bipartite_matching(matrix, perm_type="column")
    return [(i, int(j)) for i, j in enumerate(result) if j >= 0]


def measure(truth, out, ordered_only=False):
    edges = possible(truth, out)
    seq, levels = reading(edges)
    assert certify(edges, seq, levels) == len(seq)
    scores = dict(labels=len(truth), returned=len(out), ordered=len(seq))
    if ordered_only:
        return scores
    loc = spatial(edges, len(truth), len(out))
    assert len(seq) <= len(loc) <= min(len(truth), len(out))
    scores.update(spatial=len(loc), edges=len(edges))
    return dict(counts=scores, chain=seq, cover=levels, spatial=loc)


def f1(hits, total, given):
    if not 0 <= hits <= min(total, given):
        raise ValueError("Impossible count")
    return 2 * hits / (total + given) if total + given else 1.0
