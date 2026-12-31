"""Exact weighted-mode stability boundary in a finite probability simplex.

Prices are multipliers on class probabilities. They have to stay fixed.
The radius measures forward relative entropy in nats. It is a sensitivity
of the decision, not a prediction of factual correctness.
"""

from __future__ import annotations
from typing import NamedTuple
import numpy as np


class Boundary(NamedTuple):
    winner: int
    rival: int
    nats: float
    tied: tuple[float, float]


def law(probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if (
        p.ndim != 1
        or not (np.isfinite(p) & (p > 0)).all()
        or abs(float(p.sum()) - 1) > 1e-10
    ):
        raise ValueError("Provide one normalized vector on its active support")
    return p


def relative(p, q):
    p, q = law(p), law(q)
    if p.shape != q.shape:
        raise ValueError("Use the same positive classes in the same order")
    return float(np.sum(p * (np.log(p) - np.log(q))))


def boundary(probabilities, prices, *, winner=None):
    """Least forward KL needed to tie the winner with a rival.

    This function compares all alternatives. Call on a law after pooling
    equivalent routes. Vertices with permanent zero mass should be removed
    from both the probability and price arrays first.
    """
    p = law(probabilities)
    w = np.asarray(prices, dtype=np.float64)
    if p.size < 2 or w.shape != p.shape or not (np.isfinite(w) & (w > 0)).all():
        raise ValueError(
            "Expected positive finite multipliers for at least two outcomes"
        )
    score = p * w
    if not ((score > 0) & np.isfinite(score)).all():
        raise ArithmeticError("Unrepresentable price")
    k = int(score.argmax()) if winner is None else int(winner)
    if not 0 <= k < len(p) or score[k] < score.max():
        raise ValueError("Expected a current winner")
    x = p[k]
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        r = w / w[k]
        v = (x + p) / (1 + r)
        u = r * v
        cost = x * (np.log(x) - np.log(u)) + p * (np.log(p) - np.log(v))
    cost[score == score[k]] = 0.0
    cost[k] = np.inf
    j = int(cost.argmin())
    if cost[j] < -1e-12 or not np.isfinite(cost[j]):
        raise ArithmeticError("Inconsistent probability boundary")
    return Boundary(k, j, max(0.0, float(cost[j])), (float(u[j]), float(v[j])))
