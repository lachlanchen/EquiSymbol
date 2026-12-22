"""Joint quotation from two visual score fields, with no recognition required."""

from __future__ import annotations
from fractions import Fraction
import numpy as np

MODES = ("question", "corrected", "blank", "answer", "exchanged")


def fields(first, second, mode):
    """The scene contribution enters once. The exchanged mode crosses replies only."""
    if mode not in MODES:
        raise ValueError(mode)
    out = []
    for own, other in ((first, second), (second, first)):
        values = np.array(own["blank"], dtype=np.float64, copy=True)
        if mode in ("question", "corrected", "exchanged"):
            values += own["question"]
        if mode in ("answer", "corrected", "exchanged"):
            values += (other if mode == "exchanged" else own)["answer"]
        out.append(values)
    return tuple(out)


def separate(a, b):
    return bool(a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _checked(boxes, weights):
    b = np.asarray(boxes)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or not np.isfinite(w).all():
        raise ValueError("Expected one finite log weight per site")
    if b.shape != (len(w), 4) or b.dtype.kind not in "iu":
        raise ValueError("Provide integer [left,top,right,bottom] edges per site")
    if b.size and (
        b.min() < 0
        or int(b.max()) > np.iinfo(np.int64).max
        or (b[:, :2] >= b[:, 2:]).any()
    ):
        raise ValueError("Invalid image rectangle")
    return b.astype(np.int64, copy=False), w


def _partners(left, right, y):
    rank = np.argsort(-y, kind="stable")
    place = np.empty_like(rank)
    place[rank] = np.arange(len(y))
    answer = np.full(len(left), len(y), dtype=rank.dtype)
    for i, j, s in ((0, 2, 1), (2, 0, -1), (1, 3, 1), (3, 1, -1)):
        stop = s * right[:, j]
        order = np.argsort(stop, kind="stable")
        end = np.searchsorted(stop[order], s * left[:, i], side="right")
        partial = np.minimum.accumulate(place[order])
        answer = np.minimum(answer, np.where(end, partial[end - 1], len(y)))
    sites = np.flatnonzero(answer != len(y))
    return sites, rank[answer[sites]]


def best(left, x, right, y):
    """Highest exact dyadic sum. Break ties by first site then second site.

    Lists may differ. Return None only if the disjoint set is empty.
    """
    left, x = _checked(left, x)
    right, y = _checked(right, y)
    if not x.size or not y.size:
        return None
    a, b = int(x.argmax()), int(y.argmax())
    if separate(left[a], right[b]):
        return a, b
    i, j = _partners(left, right, y)
    if not i.size:
        return None
    with np.errstate(over="ignore", under="ignore"):
        total = x[i] + y[j]
    top = np.flatnonzero(total == total.max())
    if top.size > 1:

        def exact(k):
            return Fraction(float(x[i[k]])) + Fraction(float(y[j[k]]))

        k = max(top, key=exact)  # i is increasing, first exact tie wins
    else:
        k = top[0]
    return int(i[k]), int(j[k])


def decide(boxes, first, second):
    """Keep the independent reading visible, even when separation is requested."""
    return dict(
        independent=(int(np.argmax(first)), int(np.argmax(second))),
        separated=best(boxes, first, boxes, second),
    )
