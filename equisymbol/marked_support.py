"""Select a checkable sequence of original visual marks for a response.

The weights describe a proposed supporting passage, independently of the
answer action. They do not measure the probability that the answer is true.
"""

from dataclasses import dataclass
from math import sqrt

import numpy as np

LIMIT = 256
PAGE = 4096


@dataclass(frozen=True)
class Suggestion:
    start: int
    stop: int
    mass: float
    utility: float
    gap: float | None


def select(weights, limit=LIMIT):
    """Maximize attention mass per square root of length, with lexical ties.

    Work in binary64. Zero padding of the cumulative sums makes every
    overhanging difference nonpositive. An admissible single mark has
    positive mass, so none of the padded cells can win.
    """
    p = np.asarray(weights, dtype=np.float64)
    if (
        p.ndim != 1
        or not 1 <= p.size <= PAGE
        or not np.isfinite(p).all()
        or p.min() < 0
        or abs(p.sum() - 1) > 1e-7
    ):
        raise ValueError(
            "Expected normalized, nonnegative attention on the observed page"
        )
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= LIMIT:
        raise ValueError("Invalid highlight budget")
    n = p.size
    w = min(n, limit)
    prefix = np.zeros(n + w, np.float64)
    np.cumsum(p, out=prefix[1 : n + 1])
    ends = np.lib.stride_tricks.sliding_window_view(prefix[1:], w)
    score = ends - prefix[:n, None]
    np.maximum(score, 0, out=score)
    np.square(score, out=score)
    score /= np.arange(1, w + 1, dtype=np.float64)
    i, k = divmod(int(score.argmax()), w)
    j = i + k + 1
    if not (0 <= i < j <= n and score[i, k] > 0):
        raise ArithmeticError("Invalid highlight interval")
    mass = float(prefix[j] - prefix[i])
    best = sqrt(float(score[i, k]))
    score[i, k] = 0.0
    gap = best - sqrt(float(score.max())) if n > 1 else None
    return Suggestion(i, j, mass, best, gap)
