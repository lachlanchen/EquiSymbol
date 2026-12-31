"""Change the implicit prior used by a visual question classifier."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
import math


@dataclass(frozen=True)
class Prefix:
    """Binary64 running evidence for this page. No text or answer state."""

    total: float = 0.0
    size: int = 0

    def see(self, value):
        x = float(value)
        if not math.isfinite(self.total + x):
            raise ValueError("Invalid evidence")
        return Prefix(self.total + x, self.size + 1)

    @property
    def mean(self):
        if not self.size:
            raise ValueError("A question is required")
        return self.total / self.size

    def conversation(self, threshold):
        if not math.isfinite(threshold):
            raise ValueError("Invalid threshold")
        return self.mean > threshold


def thresholds(observations):
    """Optimize both objectives in O(n log n), with arbitrary ties and exact risks.

    Each observation is (mean, stratum, wants_conversation). A stratum must
    consistently use one reader. A score exactly at the boundary chooses Joint.
    """
    data = sorted((float(v), str(s), float(y)) for v, s, y in observations)
    if not data or not math.isfinite(data[0][0]) or not math.isfinite(data[-1][0]):
        raise ValueError("Scores must be finite and nonempty")
    sizes = {}
    target = {}
    for x, k, y in data:
        if not math.isfinite(x) or y not in (0, 1) or target.setdefault(k, int(y)) != y:
            raise ValueError("Invalid score or inconsistent roles")
        sizes[k] = sizes.get(k, 0) + 1
    if set(target.values()) != {0, 1}:
        raise ValueError("Both policies are required")
    # Begin just below all observations, then cross a full tie block at a time.
    low = math.nextafter(data[0][0], -math.inf)
    if not math.isfinite(low):
        raise ValueError("Scores must come from float32 logits")
    errors = {k: 0 if target[k] else n for k, n in sizes.items()}
    choices = {}

    def consider(t):
        risk = max(Fraction(v, sizes[k]) for k, v in errors.items())
        cost = sum(errors.values())
        for name, primary in (("balanced", (risk, cost)), ("pooled", (cost, risk))):
            key = (*primary, abs(t), t)
            if name not in choices or key < choices[name][0]:
                choices[name] = (
                    key,
                    dict(
                        threshold=t,
                        errors=dict(errors),
                        total=cost,
                        worst=[risk.numerator, risk.denominator],
                    ),
                )

    consider(low)
    # Place zero in its correct tie block even when it is not observed.
    from bisect import insort

    insort(data, (0.0, "", -1))
    for x, rows in groupby(data, lambda row: row[0]):
        for _, k, y in rows:
            if y >= 0:
                errors[k] += 1 if y else -1
        consider(x)
    return dict(counts=sizes, roles=target, **{k: v for k, (_, v) in choices.items()})
