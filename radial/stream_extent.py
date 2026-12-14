"""Recalibrate a band of visual answers from visible spacing and probability only.

All interval indices are (left, length - 1). No model or text library is needed.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import numpy as np


def spacing(passage):
    """Interpolation weight from exactly blank RGBA-on-white cells."""
    if not 0 < len(passage) <= 960:
        raise ValueError("Need a passage in the reader's visual range")
    count = 0
    known = {}
    for g in passage.cells:
        if g.rgba not in known:
            px = np.frombuffer(g.rgba, np.uint8).reshape(-1, 4)
            known[g.rgba] = bool(not np.any((px[:, 3:4] > 0) & (px[:, :3] != 255)))
        count += int(known[g.rgba])
    return min(1.0, 5.0 * count / len(passage))


def probability(logits):
    x = np.asarray(logits, np.float64)
    if x.ndim != 2 or not 1 <= x.shape[0] <= 960 or not 1 <= x.shape[1] <= 96:
        raise ValueError("Expected a bounded matrix of interval scores")
    m, w = x.shape
    valid = np.arange(m)[:, None] + np.arange(w)[None] < m
    # Finiteness alone is insufficient: +inf or NaN must never pass as masked logits.
    if not np.array_equal(np.isfinite(x), valid) or not np.all(np.isneginf(x[~valid])):
        raise ValueError("Invalid support for a band of legal intervals")
    z = x - x.max()
    p = np.exp(z)
    return valid, z, p / p.sum()


def _log(p):
    return np.log(np.maximum(p, np.exp(-80)))


def neighborhood(p):
    """Two nonnegative triangular scans. Entries off the band are ignored."""
    n, w = p.shape
    end = np.arange(n)[:, None] + np.arange(w)[None, :]
    right = np.bincount(end.ravel(), weights=p.ravel(), minlength=n + w - 1)
    above = np.cumsum(p[:, ::-1], axis=1)[:, ::-1]
    below = np.cumsum(p, axis=1)
    endpoints = 0.5 * (_log(above[:, :1]) + _log(right)[end])
    for k in range(1, w):
        above[1:, w - 1 - k] += above[:-1, w - k]
        below[:-1, k] += below[1:, k - 1]
    return endpoints, above, below


def features(logits, full=True):
    legal, raw, p = probability(logits)
    length = np.broadcast_to(np.log1p(np.arange(raw.shape[1])), raw.shape)
    columns = [_log(p), length]
    if full:
        ends, covering, covered = neighborhood(p)
        columns += [ends, _log(covering), _log(covered)]
    return raw, np.stack(columns, axis=-1)


@dataclass(frozen=True)
class Correction:
    coefficients: tuple[float, ...]

    def __post_init__(self):
        values = tuple(map(float, self.coefficients))
        if len(values) not in (4, 10) or not all(np.isfinite(v) and abs(v) < 100 for v in values):
            raise ValueError("Expected four or ten finite correction coefficients")
        object.__setattr__(self, "coefficients", values)

    @classmethod
    def load(cls, path, pin, arm="nested"):
        if arm not in ("nested", "length"):
            raise ValueError("Unknown extent rule")
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("Calibration release changed")
        table = json.loads(raw)
        values = table["models"][arm]["coefficients"]
        if len(values) != (10 if arm == "nested" else 4):
            raise ValueError("Wrong coefficient count for this rule")
        return cls(tuple(values))

    def direction(self, u):
        if not np.isscalar(u) or not 0 <= u <= 1:
            raise ValueError("Spacing must lie in [0,1]")
        a, b = np.asarray(self.coefficients).reshape(2, -1)
        return (1 - u) * a + u * b

    def adjust(self, logits, u):
        raw, feats = features(logits, len(self.coefficients) == 10)
        return raw + feats @ self.direction(u)

    def select(self, logits, passage):
        z = self.adjust(logits, spacing(passage))
        if len(z) != len(passage):
            raise ValueError("Mismatched image and interval coordinates")
        i, j = divmod(int(np.argmax(z)), z.shape[1])
        p = np.exp(z - z[i, j])
        return i, i + j + 1, passage.take(range(i, i + j + 1)).strip_labels(), float(1 / p.sum())
