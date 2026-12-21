"""Spend a fixed second image on the region with greatest expected log resolution.

This module uses only the question-conditioned field. It never reads writing,
answers, typography or class labels. Coordinates refer to the source photograph.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np

UNITS = 1 << 32
LOG = 1 << 20
LIMIT = 384


def apportion(distribution):
    """Largest remainders in exact integer arithmetic on the binary64 weights."""
    p = np.asarray(distribution, dtype=np.float64)
    if (
        p.ndim != 2
        or not 1 <= p.size <= LIMIT
        or not np.isfinite(p).all()
        or np.any(p < 0)
        or not np.any(p)
    ):
        raise ValueError(
            "Require one finite, nonnegative, nonzero field of at most 384 sites"
        )
    pairs = [float(x).as_integer_ratio() for x in p.flat]
    # Denominators are powers of two.
    base = max(d for n, d in pairs)
    v = [n * (base // d) for n, d in pairs]
    total = sum(v)
    q, r = zip(*(divmod(n * UNITS, total) for n in v))
    mass = np.asarray(q, dtype=np.int64)
    missing = UNITS - sum(q)
    if missing:
        # Python's sort retains the row-major ordering of equal remainders.
        pref = sorted(range(len(r)), key=r.__getitem__, reverse=True)
        mass[pref[:missing]] += 1
    if mass.sum() != UNITS or (mass < 0).any():
        raise ArithmeticError("Invalid mass allocation")
    return mass.reshape(p.shape)


@lru_cache(maxsize=65536)
def factor(n, k):
    """Floor of 2^20 log(1 + (512/384) n/k), using directed enclosures."""
    if not 1 <= k <= n <= LIMIT:
        raise ValueError("Invalid area")
    with localcontext() as ctx:
        ctx.prec = 50
        # Widen the correctly rounded division and natural logarithm by one
        # unit on both sides. Widen the final positive scaling in the same way.
        x = Decimal(3 * k + 4 * n) / Decimal(3 * k)
        lo = int((x.next_minus().ln().next_minus() * LOG).next_minus())
        hi = int((x.next_plus().ln().next_plus() * LOG).next_plus())
    if hi != lo or not 0 < lo < (1 << 23):
        raise ArithmeticError("Ambiguous logarithm")
    return lo


@lru_cache(maxsize=LIMIT)
def factors(n):
    result = np.array([0] + [factor(n, k) for k in range(1, n + 1)], np.int64)
    result.flags.writeable = False
    return result


def choose(mass):
    """Return integer (left,top,right,bottom), utility numerator and mass."""
    if (
        mass.dtype != np.int64
        or mass.ndim != 2
        or not 1 <= mass.size <= LIMIT
        or (mass < 0).any()
        or (mass > UNITS).any()
        or mass.sum() != UNITS
    ):
        raise ValueError("Expected an apportioned field")
    h, w = mass.shape
    y, t = np.triu_indices(h + 1, k=min(h, 2))
    x, s = np.triu_indices(w + 1, k=min(w, 2))
    area = (t - y)[:, None] * (s - x)[None, :]
    table = np.pad(mass.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    stripes = table[t] - table[y]
    weights = stripes[:, s] - stripes[:, x]
    scores = weights * factors(h * w)[area]
    best = scores.max()
    i, j = np.nonzero(scores == best)
    p = np.lexsort((x[j] - s[j], x[j], y[i], -area[i, j]))[0]
    r, c = i[p], j[p]
    return (int(x[c]), int(y[r]), int(s[c]), int(t[r])), int(best), int(weights[r, c])


def rectangle(distribution, size):
    """Project a half-open grid rectangle to outward-rounded original RGB pixels."""
    width, height = size
    if (
        not isinstance(width, int)
        or not isinstance(height, int)
        or min(width, height) < 1
    ):
        raise ValueError("Use original integer image dimensions")
    mass = apportion(distribution)
    h, w = mass.shape
    (left, top, right, bottom), score, captured = choose(mass)
    box = (
        left * width // w,
        top * height // h,
        (right * width + w - 1) // w,
        (bottom * height + h - 1) // h,
    )
    return dict(
        box=box,
        cell_box=(left, top, right, bottom),
        mass=captured,
        score=score,
        area=(right - left) * (bottom - top),
        sites=h * w,
        utility=score / (UNITS * LOG),
    )
