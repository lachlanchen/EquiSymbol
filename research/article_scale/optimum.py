"""Strictly convex maximum likelihood for a finite collection of window gates."""

from dataclasses import dataclass
import numpy as np


@dataclass
class Objective:
    x: np.ndarray
    starts: np.ndarray
    log_density: np.ndarray
    targets: np.ndarray

    def __post_init__(self):
        self.sizes = np.diff(np.r_[self.starts, len(self.x)])
        if (
            self.starts[0] != 0
            or self.sizes.min() <= 0
            or self.x.ndim != 2
            or self.x.dtype != np.float64
            or self.log_density.shape != self.targets.shape
            or self.targets.shape != (len(self.x),)
            or np.any(self.targets < 0)
            or np.max(np.abs(np.add.reduceat(self.targets, self.starts) - 1)) > 1e-12
        ):
            raise ValueError("Inconsistent supervised event weights")

    def __call__(self, v):
        logits = self.log_density + self.x @ v
        logits -= np.repeat(np.maximum.reduceat(logits, self.starts), self.sizes)
        mass = np.exp(logits)
        den = np.add.reduceat(mass, self.starts)
        k = len(self.starts)
        loss = (np.log(den).sum() - logits @ self.targets) / k
        gradient = self.x.T @ (mass / np.repeat(den, self.sizes) - self.targets) / k
        return loss + 0.005 * (v @ v), gradient + 0.01 * v
