"""Full-rank primal ridge with a free intercept, using only paired fit outcomes."""

import numpy as np


def estimate(states, utility):
    states = np.asarray(states, np.float64)
    y = np.asarray(utility, np.float64)
    if (
        states.ndim != 2
        or min(states.shape) < 1
        or y.shape != (len(states),)
        or not np.isfinite(states).all()
        or not (np.abs(y) <= 1).all()
    ):
        raise ValueError("Unusable observations")
    x = states / np.linalg.norm(states, axis=1, keepdims=True).clip(1e-12)
    mean = x.mean(axis=0)
    center = x - mean
    a = center.T @ center
    a.flat[:: 1 + len(a)] += 1
    beta = np.linalg.solve(a, center.T @ (y - y.mean()))
    intercept = y.mean() - mean @ beta
    predicted = x @ beta + intercept
    error = predicted - y
    residual = max(abs(error.sum()), np.abs(x.T @ error + beta).max())
    if not residual < 1e-8:
        raise ArithmeticError("Failed first order conditions")
    return np.r_[beta, intercept].astype("<f8"), dict(
        max_normal_residual=float(residual),
        objective=float(error @ error + beta @ beta),
        constant_objective=float(((y - y.mean()) ** 2).sum()),
    )
