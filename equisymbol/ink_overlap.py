"""Select a continuous quotation for expected F1 of *physical positions*.

Input [start, length - 1] is the full answer posterior, without the decline
mass. No character labels, answers, tokenizer or product vocabulary.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Action:
    start: int
    stop: int
    utility: float
    mass: float


def coverage(law):
    """Probability that the true answer has length h AND covers position i."""
    x = np.asarray(law, dtype=np.float64)
    if (
        x.ndim != 2
        or min(x.shape) == 0
        or not np.isfinite(x).all()
        or x.min() < 0
        or abs(x.sum() - 1) > 1e-10
    ):
        raise ValueError("Expected a normalized interval distribution")
    n, h = x.shape
    if h > n or any(x[n - j :, j].any() for j in range(1, h)):
        raise ValueError("Interval extends beyond the observed page")
    # Column j contributes x[a,j] at a,...,a+j. No clipping to the window.
    diff = x.copy()
    for j in range(h):
        diff[j + 1 :, j] -= x[: n - j - 1, j]
    out = np.cumsum(diff, axis=0)
    if out.min() < -1e-11 or out.max() > 1 + 1e-11:
        raise ArithmeticError("Inconsistent coverage")
    return out.clip(0.0, 1.0)


def utilities(law):
    """O(n h²) time, O(n h) storage. Pad illegal choices with -inf."""
    occ = coverage(law)
    n, h = occ.shape
    lengths = np.arange(1, h + 1, dtype=np.float64)
    reward = occ @ (2.0 / (lengths[:, None] + lengths[None, :]))
    sums = np.empty((n + 1, h))
    sums[0] = 0.0
    np.cumsum(reward, axis=0, out=sums[1:])
    result = np.full_like(occ, -np.inf)
    for j in range(h):
        result[: n - j, j] = sums[j + 1 :, j] - sums[: n - j, j]
    return result


def select(law):
    """Resolve equal computed utilities in (start, length) order."""
    mass = np.asarray(law, dtype=np.float64)
    utility = utilities(mass)

    def action(scores):
        i, j = map(int, np.unravel_index(scores.argmax(), scores.shape))
        u = float(utility[i, j])
        if not math.isfinite(u) or not -1e-10 <= u <= 1 + 1e-10:
            raise ArithmeticError("Invalid expected overlap")
        return Action(i, i + j + 1, min(1.0, max(0.0, u)), float(mass[i, j]))

    return action(mass), action(utility)


def normalize(logits):
    a = np.asarray(logits, dtype=np.float64)
    if not a.size or not math.isfinite(top := float(a.max())):
        raise ArithmeticError("No finite winner")
    x = np.exp(a - top)
    den = float(x.sum())
    return x / den, top + math.log(den)


def conditional(plan, question, views, band):
    """Pool conditional interval probabilities once at their unique physical starts.

    For view k the unnormalized odds of some answer are exp(s_k) times
    the proportion of start positions owned by that view. Take a distinct
    conditional softmax inside each view. Return odds in log space.
    """
    n = plan[-1].stop
    law = np.zeros((n, min(band, n)), np.float64)
    start = 0
    parts = []
    for w, (strength, flat) in zip(plan, views, strict=True):
        if w.first != start or w.stop <= start:
            raise ValueError("Window ownership")
        rows = w.stop - w.first
        left = question + w.first - w.origin
        values = np.asarray(flat).reshape(-1, band)[left : left + rows]
        if len(values) != rows:
            raise ValueError("Missing interval scores")
        lengths = np.arange(1, band + 1)
        legal = np.arange(start, w.stop)[:, None] + lengths <= n
        if not np.isfinite(values[legal]).all() or not (values[~legal] < -1e15).all():
            raise ArithmeticError("Model and page support differ")
        p, _ = normalize(np.where(legal, values, -np.inf))
        law[start : w.stop, :] = p[:, : law.shape[1]]
        start = w.stop
        parts.append(float(strength) + math.log(rows / n))
    weights, total = normalize(parts)
    for w, q in zip(plan, weights, strict=True):
        law[w.first : w.stop] *= q
    return law, total
