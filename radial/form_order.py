"""Exact inference for all partial orders on six pictured addresses."""

from __future__ import annotations
from dataclasses import dataclass
from itertools import permutations
import math

import numpy as np

STOP = 6
S = STOP + 1
PLANS = tuple(p for n in range(S) for p in permutations(range(STOP), n))
RANK = {p: j for j, p in enumerate(PLANS)}
assert len(PLANS) == 1957


def incidence():
    """Training-only matrix. No trainable rows correspond to plans."""
    x = np.zeros((len(PLANS), S, S), np.float32)
    for i, p in enumerate(PLANS):
        for j, k in enumerate(p + (STOP,)):
            x[i, j, k] = 1
    return x.reshape(len(PLANS), S * S)


def orient(keys):
    """Resolve ties by visible bits, independent of slot position."""
    if len(keys) != STOP or len(set(keys)) != STOP:
        raise ValueError("Require six distinguishable pictured keys")
    return tuple(sorted(range(STOP), key=keys.__getitem__))


def log_probs(y):
    # The centred logs are the regular simplex readout before softmax.
    y = np.asarray(y, dtype=np.float64)
    if y.shape[-2:] != (S, S) or not np.isfinite(y).all():
        raise ValueError("Expected seven finite decisions over seven alternatives")
    y = y - y.max(-1, keepdims=True)
    return y - np.log(np.exp(y).sum(-1, keepdims=True))


@dataclass(frozen=True)
class Choice:
    plan: tuple[int, ...]
    stop: bool
    log_mass: float

    @property
    def valid(self):
        return self.stop and len(set(self.plan)) == len(self.plan)

    def addresses(self, order):
        return [order[i] for i in self.plan]


def greedy(logp):
    p = []
    s = 0.0
    for a in logp:
        k = int(np.argmax(a))
        s += float(a[k])
        if k == STOP:
            return Choice(tuple(p), True, s)
        p.append(k)
    return Choice(tuple(p), False, s)


def relaxed(logp):
    """All possible lengths, no distinctness constraint."""
    lead = logp[:STOP, :STOP].argmax(-1)
    best = Choice((), True, float(logp[0, STOP]))
    acc = 0.0
    for i, key in enumerate(lead):
        acc += float(logp[i, key])
        w = acc + float(logp[i + 1, STOP])
        if w > best.log_mass:
            best = Choice(tuple(map(int, lead[: i + 1])), True, w)
    return best


def _indices():
    return tuple(
        np.array(
            [[a, k] for a, p in enumerate(PLANS) if len(p) >= j for k in [(p + (STOP,))[j]]], np.int64
        ).T.copy()
        for j in range(S)
    )


IDX = _indices()


def exhaustive(logp):
    scores = np.zeros(len(PLANS), np.float64)
    for j, (rows, keys) in enumerate(IDX):
        scores[rows] += logp[j, keys]
    i = int(scores.argmax())
    best = float(scores[i])
    partition = best + math.log(float(np.exp(scores - best).sum()))
    return Choice(PLANS[i], True, best), partition


def solve(logp):
    """An exact maximum under the product conditioned on a legal stop."""
    top = relaxed(logp)
    if top.valid:
        return top, True
    return exhaustive(logp)[0], False
