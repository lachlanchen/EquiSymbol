"""Check a change of print using the two distributions over all possible excerpts.

The decision is conservative for the mathematical softmax of finite binary32
logits. Neither the exp function nor rounding to an approximate posterior enters
the decision. Reported descriptive distances use float64 separately.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np

N = 1 << 27
BASE = 1 << 16
PROD = 1 << 30
UNIT = 1 << 23
WORK = 1 << 80
MAX = 960 * 96
assert MAX * UNIT**2 < 1 << 63 and PROD**2 < 1 << 63
LIM = N * 32
assert BASE**2 == LIM


@lru_cache(1)
def tables():
    """For z=1/N use 1-z <= exp(-z) <= 1/(1+z), then multiply outwards.

    The high table advances by 65536 steps of the low table. All intermediate
    products here are Python integers. Endpoints are rounded out to 30 bits.
    """

    def make(a, b):
        lo = hi = WORK
        x, y = [], []
        for _ in range(BASE):
            x.append(lo // (WORK // PROD))
            y.append(-(-hi // (WORK // PROD)))
            lo = lo * a // WORK
            hi = -(-hi * b // WORK)
        v = np.array([x, y], np.int64)
        assert v.min() >= 0 and v.max() <= PROD
        v.setflags(write=False)
        return v, (lo, hi)

    fine, step = make(WORK - WORK // N, -(-(WORK * N) // (N + 1)))
    wide, _ = make(*step)
    return wide, fine


def bucket(i, up):
    high, low = tables()
    k = int(up)
    scale = PROD**2 // UNIT
    v = high[k, i >> 16] * low[k, i & 65535]
    return (v + (scale - 1 if up else 0)) // scale


def bounds(s):
    """Bounds on UNIT * exp((s - max(s))/2) for the common nonempty support."""
    if s.ndim != 1 or not 0 < len(s) <= MAX or s.dtype != np.float32 or not np.isfinite(s).all():
        raise ValueError("A nonempty supported vector of finite binary32 scores is required")
    if np.max(np.abs(s)) > 2.0**30:
        raise ValueError("Outside fixed-point range")
    # Multiplication by this power of two is exact in binary64 for binary32 inputs.
    a = np.floor(s.astype(np.float64) * (N // 2)).astype(np.int64)
    d = a.max() - a
    # True grid address lies in (d-1, d+1). At t >= 32 we can use zero
    # below, and the last tabulated upper bound by monotonicity.
    lo = bucket(np.minimum(d + 1, LIM - 1), False)
    lo[d + 1 >= LIM] = 0
    hi = bucket(np.clip(d - 1, 0, LIM - 1), True)
    top = s == s.max()
    lo[top] = hi[top] = UNIT
    assert 0 <= lo.min() and hi.max() <= UNIT and (lo <= hi).all()
    return lo, hi


def mass(x):
    a = x.astype("f8")
    v = np.exp((a - a.max()) * 0.5)
    return v / np.sqrt((v * v).sum())


def compare(x, y):
    if x.ndim != 1 or x.shape != y.shape or x.dtype != np.float32 or y.dtype != np.float32:
        raise ValueError("Aligned binary32 logits required")
    legal = x != -np.inf
    if not np.array_equal(legal, y != -np.inf):
        raise ValueError("Different answer spaces")
    a, b = x[legal], y[legal]
    xl, xh = bounds(a)
    yl, yh = bounds(b)
    n = len(a)
    j = int(a.argmax())
    win = bool(j == b.argmax())
    ax = int(xh @ xh)
    by = int(yh @ yh)
    cross = int(xl @ yl)
    if n > 1:
        xh[j] = 0
        gap = UNIT - int(xh.max())
    else:
        gap = UNIT
    assert gap >= 0
    # 2 C^2 > B (2 A - g^2) for unnormalized square-root vectors.
    # The left side uses a lower endpoint and the right uses upper endpoints.
    lower = 2 * cross**2
    upper = by * (2 * ax - gap**2)
    certified = lower > upper
    if certified and not win:
        raise ArithmeticError("Inconsistent winner")
    u, v = mass(a), mass(b)
    d = float(u[j] - np.partition(u, -2)[-2]) if n > 1 else 1.0
    h2 = float(0.5 * ((u - v) ** 2).sum())
    return dict(
        n=n,
        same=win,
        unique=bool((a == a[j]).sum() == 1),
        gap=d,
        hellinger_squared=h2,
        certified=certified,
        ceiling=upper,
        floor=lower,
        ideal_threshold=float(0.5 * d * d / (1 + (1 - 0.5 * d * d) ** 0.5)),
    )
