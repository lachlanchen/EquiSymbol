"""A small convex learner for supplied visual regions, with no vocabulary parameters."""

from __future__ import annotations

import numpy as np

from .neighbourhood import Ranker, columns


def design(obs, widths, labels):
    x = np.asarray(obs, np.float64)
    n = np.asarray(widths)
    y = np.asarray(labels)
    if x.ndim != 2 or len(x) == 0 or x.shape[1] != len(columns("ordered")) or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty table of visual observations")
    if n.dtype.kind not in "iu" or y.dtype.kind not in "iu" or n.ndim != 1 or y.shape != n.shape:
        raise ValueError("Use integer group widths and target positions")
    if not len(n) or (n < 1).any() or (n > len(x)).any() or (y < 0).any() or (y >= n).any():
        raise ValueError("Invalid region or target index")
    n = n.astype(np.int64)
    if n.sum() != len(x):
        raise ValueError("Groups must partition the candidate rows")
    return x, n, y.astype(np.int64)


class Loss:
    """Mean listwise log loss plus ridge on standardized (not raw) weights."""

    def __init__(self, observations, widths, labels, *, mode="ordered", ridge=0.001):
        x, n, y = design(observations, widths, labels)
        k = len(columns(mode))
        self.mode = mode
        a = x[:, :k]
        self.scale = a.std(axis=0)
        self.scale[self.scale <= 1e-12] = 1.0
        self.x = np.ascontiguousarray((a - a.mean(axis=0)) / self.scale)
        self.row = np.repeat(np.arange(len(n)), n)
        self.start = n.cumsum() - n
        self.target = self.start + y
        self.ridge = float(ridge)
        if not 0 < self.ridge < np.inf:
            raise ValueError("A strictly positive finite ridge is required")

    def evaluate(self, w):
        scores = self.x @ w
        scores -= np.maximum.reduceat(scores, self.start)[self.row]
        wgt = np.exp(scores)
        d = np.add.reduceat(wgt, self.start)
        objective = float(np.mean(np.log(d) - scores[self.target]) + self.ridge * (w @ w) * 0.5)
        prob = wgt / d[self.row]
        prob[self.target] -= 1
        grad = self.x.T @ prob / len(self.start) + self.ridge * w
        return objective, grad

    def fit(self, max_iter=256):
        """Fit with SciPy, then fold column scales into the deployment weights.

        The common offset drops from every softmax, so normalization never needs
        to inspect a new page population.
        """
        from scipy.optimize import minimize

        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter <= 0:
            raise ValueError("Specify a positive iteration budget")
        zero = np.zeros(self.x.shape[1], np.float64)
        initial = self.evaluate(zero)[0]
        result = minimize(
            self.evaluate,
            zero,
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=max_iter, gtol=1e-9, ftol=1e-13, maxcor=32),
        )
        current, grad = self.evaluate(result.x)
        if not np.isfinite(current) or current > initial + 1e-10 or not np.isfinite(grad).all():
            raise ArithmeticError("Invalid learning trajectory")
        learner = Ranker(self.mode, tuple(map(float, result.x / self.scale)))
        info = dict(
            iterations=int(result.nit),
            success=bool(result.success),
            reason=str(result.message),
            initial=initial,
            objective=current,
            gradient_linf=float(abs(grad).max()),
            ridge=self.ridge,
            standard_coefficient=list(map(float, result.x)),
            scale=list(map(float, self.scale)),
        )
        return learner, info
