"""Complement the ordinary quotation action with local drawing addresses."""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

POLICIES = ("before", "after", "change")
BASE = "writer"


def contrast(pair, kind):
    pair = np.asarray(pair, dtype=float)
    if pair.ndim != 3 or len(pair) != 2 or not np.isfinite(pair).all():
        raise ValueError("Expected two sets of attention products")
    if kind == "before":
        return pair[0]
    if kind == "after":
        return pair[1]
    if kind == "change":
        return pair[1] - pair[0]
    raise ValueError("Unknown decision rule")


def choose(v):
    """Writer first. Return the zero-based position in the detected array, if any."""
    logits = np.r_[0.0, np.asarray(v, dtype=float)]
    if logits.ndim != 1 or not np.isfinite(logits).all():
        raise ValueError("Use one finite score per occurrence")
    j = int(logits.argmax())
    p = np.exp(logits - logits[j])
    p /= p.sum()
    return dict(
        index=j - 1 if j else None,
        probability=float(p[j]),
        distribution=p.tolist(),
        values=logits.tolist(),
    )


@dataclass(frozen=True)
class Weight:
    mean: np.ndarray
    scale: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        if (
            self.mean.ndim != 1
            or not self.mean.size
            or self.scale.shape != self.mean.shape
            or self.w.shape != (self.mean.size + 1,)
            or np.any(self.scale <= 0)
            or not all(np.isfinite(a).all() for a in (self.w, self.scale, self.mean))
        ):
            raise ValueError("Invalid decision parameters")

    def raw(self, x):
        v = np.asarray(x, float)
        if v.ndim != 2 or v.shape[1:] != self.mean.shape or not np.isfinite(v).all():
            raise ValueError("Invalid feature vectors")
        return ((v - self.mean) / self.scale) @ self.w[:-1] + self.w[-1]

    def decision(self, heads, policy="change"):
        return choose(self.raw(contrast(heads, policy)))

    @classmethod
    def load(cls, path, expected):
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("Wrong state for mixed reading")
        with np.load(BytesIO(data), allow_pickle=False) as sample:
            return cls(*(sample[k] for k in ("mean", "scale", "weight")))

    def save(self, f):
        np.savez(f, mean=self.mean, scale=self.scale, weight=self.w)
