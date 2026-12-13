"""One extra outcome for a dictionary of pictured signs. The image can stand for itself."""

from __future__ import annotations
from dataclasses import dataclass, replace
import math

from .stream_open_sign import Match, Dictionary, SCALE
from .stream_example_bank import observe, Result


@dataclass(frozen=True)
class Confidence:
    """The best slot is still the best slot. It competes with retaining the original."""

    conditional: float
    known_top: float
    absent: float


def probabilities(best: Match, positions: int, offset: float) -> Confidence:
    if not (
        2 <= positions <= 32
        and -2 <= offset <= 2
        and -1.001 <= best.cosine <= 1.001
        and 0 < best.probability <= 1
    ):
        raise ValueError("Invalid measured direction or offset")
    conditional = best.probability
    rest = positions * math.exp(SCALE * (offset - best.cosine))
    total = 1 / conditional + rest
    return Confidence(conditional, 1 / total, rest / total)


@dataclass(frozen=True)
class Keep:
    offset: float
    minimum: float | None

    def __post_init__(self):
        if not (-2 <= self.offset <= 2 and (self.minimum is None or 0 <= self.minimum <= 1)):
            raise ValueError("Cutoff or extra mass is outside its domain")

    def decide(self, best, positions):
        law = probabilities(best, positions, self.offset)
        if self.minimum is None:
            reason = "no_cutoff"
        elif best.cosine <= best.next_cosine:
            reason = "ambiguous"
        elif law.known_top < self.minimum:
            reason = "preserved"
        else:
            reason = "matched"
        return reason, law

    def apply(self, reader, bank, query, *, joint=None):
        """Both original strokes and returned strokes are retained in the result."""
        reader._agree(bank)
        n = len(bank.samples)
        if n < 2:
            return reader.apply(bank, query, joint=joint), None
        obs = observe(reader.eye, query, joint)
        if obs.feature is None:
            return Result(obs, None, False, obs.original, "blank"), None
        best = Dictionary(bank.code).read(obs.feature, 0.0)
        reason, law = self.decide(best, n)
        accept = reason == "matched"
        reply = bank.samples.cells[best.slot].anonymous() if accept else obs.original
        return Result(obs, replace(best, qualified=accept), accept, reply, reason), law
