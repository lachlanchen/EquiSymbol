"""Exact expectations of the shared visual runs in one uncertain page.

A question is a fixed sequence of physical keys. At each page position
independently choose one of two impressions. The keys need not have names.
"""

from __future__ import annotations

from collections import deque
import math
import numpy as np

LENGTHS = (1, 2, 4, 8, 16)
TOL = 1e-10


def bounded(x):
    if not -TOL <= x <= 1 + TOL:
        raise ArithmeticError("First-hit probability outside the unit interval")
    return max(0.0, min(1.0, x))


def _hits(query, mass, target, hit):
    """Return exact and product-of-misses occurrence scores for one pattern.

    hit[i] is the product for an occurrence starting at i. Disjoint
    earlier first hits get a single cumulative multiplier. A first hit
    d steps back with d<k forces the overlap, leaving only d probabilities.
    """
    sites = np.flatnonzero(hit)
    if not len(sites):
        return 0.0, 0.0
    if len(sites) == 1:
        p = float(hit[sites[0]])
        return p, p
    if np.max(hit) == 1.0:
        return 1.0, 1.0
    naive = bounded(float(-np.expm1(np.log1p(-hit[sites]).sum(dtype=np.float64))))
    length = len(target)
    if length == 1 or (np.diff(sites) >= length).all():
        return naive, naive
    periods = {d for d in range(1, length) if target[:-d] == target[d:]}
    first = deque()
    settled = 0.0
    for pos in sites.tolist():
        while first and pos - first[0][0] >= length:
            settled += first.popleft()[1]
        p = (1.0 - settled) * float(hit[pos])
        # The old event is measurable through its last position, including
        # absence at all earlier starts. Subsequent positions are independent.
        for old, amount in first:
            d = pos - old
            if d in periods:
                suffix = amount
                for j in range(length - d, length):
                    suffix *= float(mass[query + j, pos + j])
                p -= suffix
        if (p := bounded(p)) > 0:
            first.append((pos, p))
    return bounded(settled + math.fsum(v for _, v in first)), naive


def expected(question, original, proposed, chance):
    """Two (Q+P,10) arrays. Only the independent approximation differs.

    Repeated identical patterns on the question side MUST share a single
    page event. Different patterns at a fixed page start are disjoint.
    """
    q, x, y = (tuple(side) for side in (question, original, proposed))
    p = np.asarray(chance, dtype=np.float64)
    if not (
        0 < len(x) == len(y)
        and len(q) > 0
        and len(q) + len(x) <= 960
        and p.shape == (len(x),)
        and np.isfinite(p).all()
        and np.all((p >= 0) & (p <= 1))
    ):
        raise ValueError("Require two nonempty fields with aligned probabilities")
    index = {}

    def code(items):
        return np.fromiter((index.setdefault(i, len(index)) for i in items), np.int32, len(items))

    a = code(q)
    b = code(x)
    c = code(y)
    n = len(q)
    mass = (a[:, None] == b) * (1.0 - p) + (a[:, None] == c) * p
    joint = mass
    complete = np.zeros((n + len(x), 10), np.float64)
    approximate = np.zeros_like(complete)
    for e, length in enumerate(LENGTHS):
        if length > min(len(x), n):
            break
        if length > 1:
            step = length // 2
            joint = joint[:-step, :-step] * joint[step:, step:]
        q_count, p_count = joint.shape
        values = np.zeros((q_count, 2), np.float64)
        distinct = {}
        for i in range(q_count):
            word = q[i : i + length]
            if word not in distinct:
                distinct[word] = i
                values[i] = _hits(i, mass, word, joint[i])
            else:
                values[i] = values[distinct[word]]
        page = joint[list(distinct.values())].sum(0)
        if np.any(page > 1 + TOL):
            raise ArithmeticError("A page window matches disjoint question patterns")
        page = np.minimum(page, 1.0)
        for dest, results in ((complete, values[:, 0]), (approximate, values[:, 1])):
            for offset, col in ((0, 2 * e), (length - 1, 2 * e + 1)):
                dest[offset : offset + q_count, col] = results
                dest[n + offset : n + offset + p_count, col] = page
    return complete, approximate
