"""Posterior of the intact-question channel, at each possible picture address."""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import NamedTuple
import numpy as np


class Choice(NamedTuple):
    left: int
    right: int
    probability: float
    runner_up: float


@dataclass(frozen=True)
class Contrast:
    bounded: Choice
    ratio: Choice
    certified: bool
    normalizer: float
    triangular: float
    tv: float


def distribution(scores):
    """Row = left column. Column = length minus one. No padding in the result."""
    a = np.asarray(scores, dtype=np.float64)
    if a.ndim != 2 or not a.size:
        raise ValueError("A non-empty address band is required")
    n, w = a.shape
    valid = np.arange(n)[:, None] + np.arange(w)[None, :] < n
    if not np.isneginf(a[~valid]).all() or not np.isfinite(a[valid]).all():
        raise ValueError("Expected a finite score for every legal interval and only there")
    b = a[valid]
    b -= b.max()
    return b - math.log(np.exp(b).sum()), np.flatnonzero(valid)


def dominates(p, runner_up):
    """A conservative implementation of the real-arithmetic sufficient condition."""
    if not 0 <= runner_up <= p <= 1:
        raise ValueError("Expected the top two probabilities")
    return p * p > runner_up * (1 + p) + 32 * np.finfo(float).eps


def choose(scores, index, width):
    peak = int(scores.argmax())
    i, w = divmod(int(index[peak]), width)
    v = np.exp(scores - scores[peak])
    total = v.sum()
    v[peak] = 0
    return Choice(i, i + w + 1, 1.0 / float(total), float(v.max() / total))


def compare(first, control):
    """One normalization per view, performed before any address comparison."""
    if np.shape(first) != np.shape(control):
        raise ValueError("Control has a different set of addresses")
    p, index = distribution(first)
    q, _ = distribution(control)
    width = np.shape(first)[1]
    original = choose(p, index, width)
    loga = p - np.logaddexp(0.0, q - p)
    alt = choose(loga, index, width)
    unbounded = choose(p + (p - q), index, width)
    safe = dominates(original.probability, original.runner_up)
    if safe and alt[:2] != original[:2]:
        raise ArithmeticError("Unexpected reversal")
    mass = np.exp(loga)
    den = float(mass.sum())
    u, v = np.exp(p), np.exp(q)
    gap = np.abs(u - v)
    tri = float((gap * np.divide(gap, u + v, out=np.zeros_like(gap), where=u + v > 0)).sum())
    tv = float(np.abs(mass / den - u).sum() / 2)
    if not math.isclose(den, 0.5 + 0.25 * tri, abs_tol=4e-14, rel_tol=0):
        raise ArithmeticError("Disagreement in retained posterior mass")
    return Contrast(alt, unbounded, bool(safe), den, tri, tv)
