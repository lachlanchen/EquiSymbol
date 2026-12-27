"""One-to-one comparisons on the original page coordinate grid."""

import numpy as np
from scipy.spatial import cKDTree


def align(predicted, references):
    """Candidate cost is squared Euclidean distance after axiswise scaling.
    The admissible region is a rectangular tolerance, including its boundary.
    """
    match = np.full(len(predicted), -1, dtype=np.int64)
    if not len(predicted) or not len(references):
        return match
    from_xy = np.asarray(predicted[:, :2], dtype=np.float64)
    to_xy = np.asarray(references[:, :2], dtype=np.float64)
    tolerance = np.maximum(2, references[:, 2:4] * 0.5).astype(np.float64)
    candidates = cKDTree(from_xy).query_ball_point(
        to_xy, tolerance.max(axis=1), p=np.inf, workers=1, return_sorted=True
    )
    target = np.repeat(np.arange(len(candidates)), [len(v) for v in candidates])
    if not len(target):
        return match
    proposal = np.concatenate(candidates).astype(np.int64)
    error = (from_xy[proposal] - to_xy[target]) / tolerance[target]
    close = np.all(np.abs(error) <= 1, axis=1)
    target, proposal = target[close], proposal[close]
    distances = (error[close] ** 2).sum(axis=1)
    order = np.lexsort((target, proposal, distances))
    used = set()
    for p, t in zip(proposal[order].tolist(), target[order].tolist()):
        if match[p] < 0 and t not in used:
            match[p] = t
            used.add(t)
    assert len(set(match[match >= 0].tolist())) == (match >= 0).sum()
    return match


def assess(detected, truth):
    matched = align(detected, truth)
    count = int((matched >= 0).sum())
    return dict(
        predicted=len(detected),
        reference=len(truth),
        matches=count,
        f1=f1(count, len(detected), len(truth)),
    )


def f1(matches, predicted, reference):
    return 2 * matches / max(1, predicted + reference)
