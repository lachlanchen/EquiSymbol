"""Evidence for the style of a sequence of visual questions."""

from dataclasses import dataclass
import math

from torch import nn
from .question_policy import QuestionPolicy


class Sources(QuestionPolicy):
    """Split the retrieval task into three styles without adding inputs."""

    def __init__(self):
        super().__init__()
        self.select[-1] = nn.Linear(self.select[-1].in_features, 4)


def pooled(values):
    peak = max(values)
    return peak + math.log(math.fsum(math.exp(x - peak) for x in values))


def relative(logits):
    a, b, c, d = map(float, logits)
    return b - a, c - a, d - a


@dataclass(frozen=True)
class Evidence:
    """Retain exactly three log odds across turns, resetting on a new page."""

    prior: tuple
    odds: tuple | None = None
    independent: float = 0.0
    size: int = 0

    @classmethod
    def start(cls, counts):
        x, y, z = terms = tuple(map(float, counts))
        norm = math.fsum(terms)
        if not all(t > 0 for t in (x, y, z)) or not math.isfinite(norm):
            raise ValueError("Every source must occur in training")
        return cls(tuple(math.log(t) - math.log(norm) for t in terms))

    def see(self, logits):
        b = relative(logits)
        # The first turn contributes conditional source prior odds once.
        out = (
            b
            if not self.size
            else tuple(
                old + (new - w)
                for old, new, w in zip(self.odds, b, self.prior, strict=True)
            )
        )
        if not all(math.isfinite(t) for t in (*b, *out)):
            raise ValueError("A style score is outside the supported range")
        cost = self.independent + pooled(b)
        if not math.isfinite(cost) or not math.isfinite(pooled(out)):
            raise ArithmeticError("Evidence overflow")
        return Evidence(self.prior, out, cost, self.size + 1)

    @property
    def persistent(self):
        return pooled(self.odds) if self.size else 0.0
