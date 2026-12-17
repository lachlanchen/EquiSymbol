"""Put local answers on a common probability scale, without fitting a bias.

Intervals are half open. An array entry [i, j] refers to [i, i+j+1).
A value at an invalid address is never a candidate, even in a shared strip.
All interpolation and normalization use log weights.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import log
import numpy as np

LIMIT = 960
SEAM = 192
SPAN = 96
METHODS = ("first", "raw", "local", "overlap")


def windows(n: int, question: int):
    if not 1 <= question <= 256 or n <= 0:
        raise ValueError("Need at least one mark and a question of 1–256 marks")
    available = LIMIT - question
    if n <= available:
        return ((0, n),)
    stride = available - SEAM
    k = (n - SEAM + stride - 1) // stride
    cuts = [i * (n - SEAM) // k for i in range(k + 1)]
    return tuple((i, j + SEAM) for i, j in zip(cuts, cuts[1:]))


def support(n):
    """This mask also identifies the complete shared events in a seam of length n."""
    return np.arange(n, 0, -1)[:, None] > np.arange(SPAN)


SHARED = support(SEAM)


def _weight(scores):
    largest = scores.max()
    if not np.isfinite(largest):
        raise ArithmeticError("No finite probability mass")
    return float(largest + np.log(np.exp(scores - largest).sum()))


def _logits(array, size):
    if np.shape(array) != (size, SPAN):
        raise ValueError("Wrong number of mark or width addresses")
    y = np.array(array, dtype=np.float64, copy=True)
    ok = support(size)
    y[~ok] = -np.inf
    if not np.isfinite(y[ok]).all():
        raise ArithmeticError("Missing mass on a legal address")
    return y


@dataclass
class Projection:
    cuts: tuple[tuple[int, int], ...]
    log_scales: tuple[float, ...]
    shared: tuple[tuple[float, float], ...]
    fields: dict[str, np.ndarray]

    def top(self, method):
        weights = self.fields[method]
        i, width = divmod(int(weights.argmax()), SPAN)
        return i, i + width + 1, float(np.exp(weights[i, width] - _weight(weights)))

    def distribution(self, method):
        z = self.fields[method]
        return np.exp(z - _weight(z))


def reconcile(arrays, n, question, *, methods=METHODS):
    """Project each interval once. Only neighbouring windows can intersect.

    If log p and log q are two normalized log fields, let a, b be their
    log masses on the shared intervals. A left scale s makes the right
    scale s+a-b. Use that shared mass once. Within it the optimum is
    (p+q)/(exp(a)+exp(b)). Each exclusive region keeps its own proportions.
    """
    cuts = windows(n, question)
    if len(arrays) != len(cuts) or not methods or set(methods) - set(METHODS):
        raise ValueError("Expected one complete score matrix per window and a named reduction")
    fields = {k: np.full((n, SPAN), -np.inf) for k in methods}
    scale = 0.0
    scales, seams = [], []
    previous = None
    need_probs = "overlap" in fields or "local" in fields
    for (i, j), scores in zip(cuts, arrays, strict=True):
        x = _logits(scores, j - i)
        p = x - _weight(x) if need_probs else None
        if not i and "first" in fields:
            fields["first"][:j] = x
        if "raw" in fields:
            fields["raw"][i:j] = x
        if "local" in fields:
            fields["local"][i:j] = p

        # The current field includes intervals starting in the seam and
        # ending beyond it. Only overwrite those contained in both windows.
        if i:
            old, prior = previous
            if "raw" in fields:
                y = old[SHARED]
                z = x[:SEAM][SHARED]
                # Stable mean that preserves exactly identical scores.
                fields["raw"][i : i + SEAM][SHARED] = np.maximum(y, z) + (
                    np.log1p(np.exp(-np.abs(y - z))) - log(2)
                )
            if need_probs:
                left = prior[SHARED]
                right = p[:SEAM][SHARED]
                pool = np.logaddexp(left, right)
                if "local" in fields:
                    fields["local"][i : i + SEAM][SHARED] = pool - log(2)
                if "overlap" in fields:
                    a, b = _weight(left), _weight(right)
                    seams.append((a, b))
                    common = (pool - np.logaddexp(a, b)) + (scale + a)
                    scale += a - b
        if "overlap" in fields:
            fields["overlap"][i:j] = p + scale
            if i:
                fields["overlap"][i : i + SEAM][SHARED] = common
            scales.append(scale)
        previous = (x[-SEAM:], p[-SEAM:] if need_probs else None)

    return Projection(cuts, tuple(scales), tuple(seams), fields)
