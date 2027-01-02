"""Recognize the print family from the ink profiles, without a transcript."""

import numpy as np
from equisymbol.visual_dialogue import ink_slots as slots

Q = (0.05, 0.15, 0.25, 0.50, 0.75, 0.85, 0.95)
N = 14 * (2 + len(Q))


def bands(a):
    """Collect extent, occupancy and changes along both axes of every line."""
    accum = [[] for _ in range(14)]

    def add(i, values):
        v = np.ravel(values)
        if len(v):
            accum[i].append(v)

    for row in slots.lines(a):
        x = a[row.top : row.bottom]
        left, right = np.flatnonzero(x.any(0))[[0, -1]]
        x = x[:, left : right + 1]
        h = len(x)
        runs = slots.runs(x.any(0))
        add(0, [h])
        add(1, [float(np.count_nonzero(x)) / x.size])
        add(2, np.asarray([j - i for i, j in runs]) / h)
        add(3, np.asarray([u[0] - v[1] for v, u in zip(runs, runs[1:])]) / h)
        for k, v in ((4, x), (9, x.T)):
            inside = v > 0
            keep = inside.any(axis=1)
            z = np.diff(np.pad(inside.astype(np.int8), ((0, 0), (1, 1))), axis=1)
            count = (z == 1).sum(axis=1)
            occ = inside.sum(axis=1)
            add(k, (occ / v.shape[1])[keep])
            add(k + 1, (count * h / v.shape[1])[keep])
            add(k + 2, (occ[keep] / count[keep]) / h)
            add(k + 3, np.mean(v, axis=1)[keep] / 255)
            add(k + 4, np.mean(v[keep] >= 128, axis=1))
    return accum


def features(image):
    a = slots.foreground(slots.grey(image))
    values = []
    for sets in bands(a):
        if sets:
            row = np.concatenate(sets)
            values.extend((row.mean(), row.std(), *np.quantile(row, Q)))
        else:
            values.extend([0.0] * (2 + len(Q)))
    if len(values) != N or not np.isfinite(values).all():
        raise ValueError("Invalid image profiles")
    return np.asarray(values, dtype=float)


def select(state, image):
    z = float(state.raw(features(image)[None])[0])
    return ("zh" if z > 0 else "latin"), z
