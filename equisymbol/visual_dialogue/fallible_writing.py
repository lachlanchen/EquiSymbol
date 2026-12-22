"""Two explanations of visible ink, with an exact decision at a fitted mixing weight.

One candidate can be written as a glyph cut directly from the input. Its identity
is the address of those pixels. No transcript enters the primary location rule.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
import unicodedata
from collections.abc import Sequence

LEVELS = 1 << 60


def first(values):
    return max(range(len(values)), key=values.__getitem__)


def _masses(evidence):
    ratios = [x.as_integer_ratio() for x in evidence]
    common = max(b for _, b in ratios)  # Every denominator is a power of two.
    return tuple(a * (common // b) for a, b in ratios)


@dataclass(frozen=True)
class Channels:
    clue: tuple[int, ...]
    unrelated: tuple[int, ...]

    def __post_init__(self):
        if (
            not self.clue
            or len(self.clue) != len(self.unrelated)
            or any(
                not isinstance(n, int) or isinstance(n, bool) or n <= 0
                for x in (self.clue, self.unrelated)
                for n in x
            )
        ):
            raise ValueError("Paired, positive integer masses required")

    @classmethod
    def observe(cls, location: Sequence[float], affinity: Sequence[float]):
        """Use the frozen map and raw cosine. Round only when creating the two fields."""
        q = tuple(map(float, location))
        c = tuple(map(float, affinity))
        if (
            not q
            or len(q) != len(c)
            or not all(isfinite(z) for z in q)
            or not all(abs(z) <= 1.0001 for z in c)
        ):
            raise ValueError("A finite map and matching cosine values are required")
        origin = max(q)
        a = tuple(exp(((m + 16 * z) - origin) - 16) for m, z in zip(q, c))
        b = tuple(exp(m - origin) for m in q)
        p = _masses(a + b)
        return cls(p[: len(q)], p[len(q) :])

    def constant(self):
        """A separate control with equal total mass on the two branches."""
        na, nb = sum(self.clue), sum(self.unrelated)
        return Channels(
            tuple(a * nb for a in self.clue), tuple(b * na for b in self.unrelated)
        )

    def pieces(self, k: int):
        if not isinstance(k, int) or isinstance(k, bool) or not (0 <= k <= LEVELS):
            raise ValueError("Parameter outside fitted lattice")
        for a, b in zip(self.clue, self.unrelated, strict=True):
            yield (LEVELS - k) * a, k * b

    def locate(self, k: int):
        return first([a + b for a, b in self.pieces(k)])

    def trust(self, k: int):
        """Effective mass on the outgoing marks, for display only."""
        a, b = zip(*self.pieces(k))
        return sum(a) / (sum(a) + sum(b))


def fold(text: str):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def alternative(writer, ended, readout):
    """Call only with complete legal variants of an eligible writer or with None."""
    if readout is None or not readout["end"]:
        return False
    key = fold(readout["text"])
    return bool(key and (not ended or key != fold(writer)))


def compose(
    fields: Channels, k: int, writer: str, ended: bool, local: Sequence[dict] | None
):
    """Maximise expected site credit plus expected joint credit.

    This optional decision uses independent site readings. When the first
    answer has no legal spelling variant the caller passes None for all sites.
    """
    n = len(fields.clue)
    if local is not None and len(local) != n:
        raise ValueError("Every site needs one reading")
    scores = []
    changes = []
    for i, (a, b) in enumerate(fields.pieces(k)):
        differs = alternative(writer, ended, None if local is None else local[i])
        scores.append(a + b + (max(a, b) if differs else a + b))
        changes.append(differs and b > a)
    j = first(scores)
    return j, changes[j]
