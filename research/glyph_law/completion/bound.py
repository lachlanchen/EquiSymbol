"""Reference-aware bounds for append-only continuations of a printed translation.

The scored units are normalized Unicode code points. Do not use references at
inference. No assumptions about a model's vocabulary, rate or stopping rule.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import fsum


def normalize(value: str):
    return " ".join(value.casefold().split())


@dataclass(frozen=True)
class Order:
    target: int
    offset: int
    losses: tuple[int, ...]

    def ceiling(self, n):
        out = max(0, self.offset + n)
        wasted = self.losses[min(n, len(self.losses) - 1)]
        hit = min(self.target, out - wasted)
        assert 0 <= hit <= self.target
        return 5 * hit / (out + 4 * self.target)

    @property
    def horizon(self):
        return max(len(self.losses) - 1, self.target + self.losses[-1] - self.offset)

    @property
    def loose(self):
        return (5 * self.target) / (5 * self.target + self.losses[0])


def profile(prefix, target, k):
    """One order of a normalized string. Every forced excess counts occurrences."""
    if not 1 <= k <= len(target):
        raise ValueError("The reference needs at least one window")
    remaining = Counter(target[i : i + k] for i in range(len(target) - k + 1))
    lost = 0
    for j in range(len(prefix) - k + 1):
        g = prefix[j : j + k]
        if remaining[g]:
            remaining[g] -= 1
        else:
            lost += 1
    # Changing any previously emitted character is outside this experiment.
    # Each of the next k-1 characters may finish one crossing window. Even
    # with every remaining reference occurrence available, some cannot match.
    losses = [lost]
    for extra in range(1, k):
        n = k - extra
        if n <= len(prefix):
            fixed = prefix[-n:]
            if not any(c > 0 and word.startswith(fixed) for word, c in remaining.items()):
                lost += 1
        losses.append(lost)
    return Order(len(target) - k + 1, len(prefix) - k + 1, tuple(losses))


@dataclass(frozen=True)
class Ceiling:
    immediate: float
    upper: float
    loose: float
    maximizing_length: int
    horizon: int
    crossing: bool


def ceiling(text: str, reference: str) -> Ceiling:
    """Upper bound over every finite Unicode continuation under the registered chrF2."""
    prefix, target = map(normalize, (text, reference))
    if not target:
        return Ceiling(0.0, 0.0, 0.0, 0, 0, False)
    orders = [profile(prefix, target, k) for k in range(1, min(len(target), 6) + 1)]

    def evaluate(n):
        return fsum(x.ceiling(n) for x in orders) / len(orders)

    last = max(x.horizon for x in orders)
    first = evaluate(0)
    where, best = 0, first
    for n in range(1, last + 1):
        bound = evaluate(n)
        if bound > best:
            where, best = n, bound
    loose = fsum(x.loose for x in orders) / len(orders)
    assert 0 <= first <= best <= loose + 1e-14 and loose <= 1
    return Ceiling(first, best, loose, where, last, any(x.losses[0] != x.losses[-1] for x in orders))
