"""Align two tilings in a common physical coordinate, with no character classes.

Offsets refer to original pixels along the reading direction. Matched boundary
indices are exclusive cell ends, directly usable by radial.ilm.views.Pair.
"""

from __future__ import annotations


def _integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def axis(boxes, vertical=False):
    """Return the shared edges of nonoverlapping consecutive cells, or () for a gap."""
    lo = int(vertical)
    edges = []
    for box in boxes:
        if len(box) != 4 or not all(_integer(x) for x in box):
            raise ValueError("Expected integer crop coordinates")
        if min(box) < 0 or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Invalid crop rectangle")
        if not edges:
            edges.append(box[lo])
        if edges[-1] != box[lo]:
            return ()
        edges.append(box[lo + 2])
    return tuple(edges)


def widths(edges):
    if not edges:
        return ()
    if len(edges) < 2 or any(not _integer(x) for x in edges) or edges[0] < 0:
        raise ValueError("Expected at least two nonnegative integer edges")
    delta = tuple(v - u for u, v in zip(edges, edges[1:]))
    if min(delta) <= 0:
        raise ValueError("Edges must increase")
    return (delta[0], *(min(a, b) for a, b in zip(delta, delta[1:])), delta[-1])


def align(left, right, *, exact=False):
    """Find every admissible boundary in linear time. An empty result omits this band.

    D = 4 times the displacement must fit in each adjacent cell, on both sides.
    Each resulting corresponding interval has IoU >= 3/5 on the shared axis.
    When exact is true we require D = 0. Alternative cut counts are allowed.
    """
    a, b = widths(left), widths(right)
    if not a or not b:
        return ()

    def admissible(i, j):
        d = abs(left[i] - right[j])
        return d == 0 if exact else 4 * d <= min(a[i], b[j])

    if not admissible(0, 0) or not admissible(-1, -1):
        return ()
    pairs = []
    i = j = 1
    while i < len(left) - 1 and j < len(right) - 1:
        if admissible(i, j):
            pairs.append((i, j))
            i += 1
            j += 1
        elif left[i] < right[j]:
            i += 1
        else:
            j += 1
    return (*pairs, (len(left) - 1, len(right) - 1))


def ends(first, second, vertical=False, *, exact=False):
    return align(axis(first, vertical), axis(second, vertical), exact=exact)


def groups(endpoints):
    """Yield corresponding half-open intervals in cell coordinates."""
    a = b = 0
    for u, v in endpoints:
        if u <= a or v <= b:
            raise ValueError("Endpoints must increase in each view")
        yield (a, u), (b, v)
        a, b = u, v
