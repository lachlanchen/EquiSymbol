"""Convex multiclass fitting with an optional question–answer swap contrast."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from equisymbol.marked_paragraphs.measure import Measure, contrasts


def stack(pages, key):
    segments = []
    gold = []
    for items in pages:
        if len(items) != 2:
            raise ValueError("A pair needs two questions")
        if (
            len(items[0][0].scores) != len(items[1][0].scores)
            or items[0][1] == items[1][1]
        ):
            raise ValueError("Check the drawing assignments")
        for sample, target in items:
            z = contrasts(sample.heads, key)
            if len(z) < 2 or not 0 <= target < len(z):
                raise ValueError("Bad training sample")
            segments.append(z - z.mean(0))
            gold.append(target)
    return segments, np.array(gold)


class Fit:
    def __init__(self, segments, gold, swap):
        size = np.array([len(z) for z in segments])
        if (
            len(gold) % 2
            or not len(gold)
            or (size[::2] != size[1::2]).any()
            or not (
                np.logical_and(gold >= 0, gold < size).all()
                and (gold[::2] != gold[1::2]).all()
            )
        ):
            raise ValueError("Repeated or out-of-range assignment")
        matrix = np.concatenate(segments)
        self.n = len(gold)
        self.scale = np.sqrt(np.einsum("ij,ij->j", matrix, matrix) / len(matrix)).clip(
            min=0.1
        )
        self.z = matrix / self.scale
        self.starts = size.cumsum() - size
        self.group = np.repeat(np.arange(len(size)), size)
        self.correct = self.starts + gold
        self.swapped = self.starts + gold.reshape(-1, 2)[:, ::-1].ravel()
        self.swap = swap

    def objective(self, w):
        raw = self.z @ w
        high = np.maximum.reduceat(raw, self.starts)
        unscaled = np.exp(raw - high[self.group])
        total = np.add.reduceat(unscaled, self.starts)
        loss = float((high + np.log(total) - raw[self.correct]).mean())
        residual = unscaled / total[self.group]
        residual[self.correct] -= 1
        residual /= self.n
        if self.swap:
            d = (raw[self.correct] - raw[self.swapped]).reshape(-1, 2).sum(1)
            loss += float(np.logaddexp(0, -d).mean())
            change = np.repeat(expit(-d) / len(d), 2)
            residual[self.correct] -= change
            residual[self.swapped] += change
        return loss + 0.005 * float(w @ w), self.z.T @ residual + 0.01 * w

    def learn(self, key):
        history = []

        def current(w):
            value, grad = self.objective(w)
            history.append([float(value), float(np.linalg.norm(grad))])
            return value, grad

        result = minimize(
            current,
            np.zeros(self.z.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options=dict(maxiter=150, ftol=1e-13, gtol=1e-8, maxcor=20),
        )
        if (
            not np.isfinite(history).all()
            or result.fun >= history[0][0]
            or result.status not in (0, 1)
        ):
            raise ArithmeticError(result.message)
        grad = float(np.linalg.norm(result.jac))
        info = dict(
            objective=float(result.fun),
            iterations=int(result.nit),
            gradient=grad,
            converged=bool(result.success),
            message=str(result.message),
            gap_bound=grad**2 / 0.02,
            weights=len(result.x),
            norm=float(np.linalg.norm(result.x)),
            function_calls=history,
        )
        return Measure(key, result.x, self.scale), info
