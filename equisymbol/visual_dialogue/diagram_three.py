"""Recover centred option evidence from any three readings of the crossed sheet."""

import numpy as np
from . import diagram_coupling as d


def remaining(view):
    if view not in d.ORDER:
        raise ValueError("Choose the omitted view")
    return tuple(i for i in d.ORDER if i != view)


def fourth(r):
    return d.CYCLE[d.CYCLE[r]]


def estimate(scores, absent=3):
    """Three supplied rows in reading order. No fourth-row access."""
    ids = remaining(absent)
    z = d.shifted(scores, tuple(d.CROSSED[r] for r in ids))
    # A companion visits a different answer, letter and place in every view.
    others = np.column_stack(
        [
            [row[i ^ fourth(absent) ^ fourth(r)] for row, r in zip(z, ids, strict=True)]
            for i in d.ORDER
        ]
    )
    return (z - others).sum(0) / 4


def check(scores):
    z = d.shifted(scores)
    recovered = d.decompose(scores)
    e = np.array(recovered["evidence"])
    u = np.array([np.mean([z[r, j ^ fourth(r)] for r in d.ORDER]) for j in d.ORDER])
    got = np.array(recovered["residual"])
    want = np.array([[u[i ^ fourth(r)] for i in d.ORDER] for r in d.ORDER])
    assert np.allclose(got, want, atol=1e-10, rtol=1e-10)
    first = int(np.argmax(e))
    gap = float(e[first] - np.sort(e)[-2])
    spread = float(np.ptp(u))
    stable = gap > spread + 1e-10
    predicted = []
    for offset in d.ORDER:
        trial = estimate([scores[r] for r in remaining(offset)], offset)
        predicted.append(trial.tolist())
        if not np.allclose(trial, e - want[offset], atol=1e-10, rtol=1e-10):
            raise ArithmeticError("Wrong reconstruction")
        if stable and int(trial.argmax()) != first:
            raise ArithmeticError("Changed a stable decision")
    return dict(
        e=e.tolist(),
        unused=u.tolist(),
        estimates=predicted,
        stable=stable,
        gap=gap,
        spread=spread,
    )
