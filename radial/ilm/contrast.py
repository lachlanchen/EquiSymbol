"""Rerank all visual intervals by agreement with a requested appearance.

All computations after the frozen question and mark encoders use binary64.
The candidate mean is relative to the visible page. No output label enters.
"""

from __future__ import annotations

import numpy as np

GAIN = 4.0
LIMIT = 96
WIDTH = 64


def addresses(n):
    if not isinstance(n, int) or not 1 <= n <= 960:
        raise ValueError("Expected a nonempty document within the reader limit")
    return np.nonzero(np.arange(n)[:, None] + np.arange(LIMIT) < n)


def adjustments(features, valid, scale, predictions):
    """One value per legal interval per direction in row-major start, length order."""
    h = np.asarray(features, np.float64)
    d = np.asarray(predictions, np.float64)
    w = np.asarray(scale, np.float64)
    mask = np.asarray(valid, bool)
    n = len(h)
    if (
        h.shape != (n, WIDTH)
        or mask.shape != (n,)
        or w.shape != (WIDTH, WIDTH)
        or d.ndim != 2
        or d.shape[-1] != WIDTH
        or not len(d)
        or not all(np.isfinite(v).all() for v in (d, h, w))
        or np.any(np.linalg.norm(d, axis=1) > 1.000001)
    ):
        raise ValueError("Invalid frozen geometry")
    i, k = addresses(n)
    j = i + k + 1
    c = np.r_[0, mask.cumsum()]
    t = np.vstack([np.zeros(WIDTH), np.cumsum(h * mask[:, None], axis=0, dtype=np.float64)])
    baseline = t[-1] / max(c[-1], 1)
    score = np.empty((len(i), len(d)), dtype=np.float64)
    for a in range(0, len(i), 4096):
        sl = slice(a, a + 4096)
        lft, r = i[sl], j[sl]
        diff = (t[r] - t[lft]) / np.maximum(1, c[r] - c[lft])[:, None] - baseline
        vectors = diff @ w
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1), 1.0e-12)[:, None]
        score[sl] = (vectors @ d.T) * GAIN
    if not np.isfinite(score).all() or np.abs(score).max() > GAIN + 1e-5:
        raise ArithmeticError("Unexpected change in evidence")
    return score


def statistics(scores):
    z = np.asarray(scores, np.float64)
    if z.ndim != 1 or not np.isfinite(z).all() or not len(z):
        raise ValueError("Expected one finite likelihood per interval")
    first = int(z.argmax())
    high = float(z[first])
    tail = np.exp(z - high)
    norm = float(tail.sum())
    return dict(
        index=first,
        peak=high,
        probability=1.0 / norm,
        runner_up=float(np.partition(tail, -2)[-2] / norm) if len(z) > 1 else None,
        normalizer=high + float(np.log(norm)),
    )


def select(original, extra):
    b = np.asarray(original, dtype=np.float64)
    if b.ndim != 2 or b.shape[1] != LIMIT:
        raise ValueError("Invalid interval dimensions")
    i, k = addresses(len(b))
    if np.shape(extra) != (len(i),):
        raise ValueError("Wrong number of candidates")
    if np.any(~np.isneginf(b[np.arange(len(b))[:, None] + np.arange(LIMIT) >= len(b)])):
        raise ValueError("Invalid support")
    row = statistics(b[i, k] + extra)
    index = row["index"]
    return dict(left=int(i[index]), right=int(i[index] + k[index] + 1), **row)
