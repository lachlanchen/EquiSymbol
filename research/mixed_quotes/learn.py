"""A variable-size list of occurrences competes against one score fixed at zero."""

import numpy as np
from scipy.optimize import minimize
from equisymbol.mixed_quotes.choice import Weight


class Fit:
    def __init__(self, segments, labels, floor=0.1, penalty=0.005):
        self.length = np.asarray([len(v) for v in segments])
        self.label = np.asarray(labels)
        if (
            not len(segments)
            or self.label.shape != self.length.shape
            or self.label.dtype.kind not in "iu"
            or np.any(self.length <= 0)
            or np.any(self.label < 0)
            or np.any(self.label > self.length)
            or floor <= 0
            or penalty <= 0
        ):
            raise ValueError("Invalid teacher decisions")
        features = np.concatenate(segments).astype(float)
        if not np.isfinite(features).all():
            raise ValueError("Invalid observations")
        self.mean = features.mean(0)
        self.scale = np.maximum(features.std(0), floor)
        z = (features - self.mean) / self.scale
        self.z = np.c_[z, np.ones(len(z))]
        self.penalty = penalty
        self.ranges = self.length.cumsum() - self.length
        self.group = np.repeat(np.arange(len(segments)), self.length)
        select = self.label > 0
        self.true = self.ranges[select] + self.label[select] - 1

    def objective(self, w):
        scores = self.z @ w
        maxs = np.maximum(np.maximum.reduceat(scores, self.ranges), 0.0)
        exp = np.exp(scores - maxs[self.group])
        norm = np.exp(-maxs) + np.add.reduceat(exp, self.ranges)
        loss = (np.log(norm) + maxs).sum() - scores[self.true].sum()
        delta = exp / norm[self.group]
        delta[self.true] -= 1
        n = len(self.length)
        return loss / n + self.penalty * (w @ w), (
            delta @ self.z
        ) / n + 2 * self.penalty * w

    def fit(self):
        history = []

        def step(w):
            loss, grad = self.objective(w)
            history.append(float(loss))
            return loss, grad

        m = minimize(
            step,
            np.zeros(self.z.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=180, maxcor=20, gtol=1e-8, ftol=1e-13),
        )
        if (
            not np.isfinite(history).all()
            or m.status not in (0, 1)
            or m.fun >= history[0]
        ):
            raise ValueError("Fit failed", m.message)
        radius = float(np.linalg.norm(m.jac))
        report = dict(
            rows=len(self.label),
            occurrences=len(self.group),
            trainable=len(m.x),
            stored=len(m.x) + 2 * len(self.mean),
            history=history,
            iterations=m.nit,
            converged=bool(m.success),
            reason=str(m.message),
            gradient=radius,
            maximum_excess=radius**2 / (4 * self.penalty),
        )
        return Weight(self.mean, self.scale, m.x), report
