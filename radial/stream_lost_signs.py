"""Send either a reference picture or a verbatim occurrence through a local factor code.

The optical proposal and the returned object are separate. A rejection never
synthesizes a generic missing-symbol marker and never imports a text label.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from hashlib import sha256
from typing import Iterable

from radial.stream_factor_code import Factors
from radial.stream_folio import Folio

MODES = ("cosine", "ratio")


@dataclass(frozen=True, slots=True)
class Proposal:
    index: int
    cosine: float
    lead: float

    def __post_init__(self):
        if (
            not isinstance(self.index, int)
            or isinstance(self.index, bool)
            or self.index < 0
            or not math.isfinite(self.cosine)
            or not math.isfinite(self.lead)
            or self.lead < 0
            or self.cosine > 1.001
            or self.cosine - self.lead < -1.001
        ):
            raise ValueError("Need the first two similarities to a gallery of at least two pictures")

    def confidence(self, rule: str):
        if rule == "cosine":
            return self.cosine
        if rule == "ratio":
            return self.lead / (self.lead + max(1 - self.cosine, 2**-20))
        raise ValueError("Unknown confidence rule")

    def action(self, size: int, rule: str, cutoff: float | None):
        if not 2 <= size < 2**20 or not 0 <= self.index < size:
            raise ValueError("Bad gallery or index")
        if rule == "forced" and cutoff is None:
            return self.index
        if cutoff is None or not math.isfinite(cutoff):
            raise ValueError("Missing or invalid cutoff")
        accepted = self.confidence(rule) > cutoff and self.lead > 0
        return self.index if accepted else size


def proposals(decision):
    return tuple(
        Proposal(i, c, g)
        for i, c, g in zip(decision.addresses, decision.scores, decision.leads, strict=True)
    )


def threshold(groups: Iterable[Iterable[Proposal]], rule: str, rank: int):
    """One vote per omitted identity. A high score on any view makes the group risky."""
    strengths = [max(v.confidence(rule) for v in group) for group in groups]
    if not isinstance(rank, int) or isinstance(rank, bool) or not 1 <= rank <= len(strengths):
        raise ValueError("Rank outside calibration sample")
    strengths.sort(reverse=True)
    return strengths[rank - 1]


@dataclass(frozen=True, slots=True)
class Wire:
    bank: str
    query: str
    packet: bytes
    canonical: str


def read(bank: Folio, query: Folio, wire: Wire):
    """Resolve only after verifying the ordered bank, the original ink and the canonical address bytes."""
    if (
        not len(query)
        or len(bank) < 2
        or bank.fingerprint != wire.bank
        or query.fingerprint != wire.query
    ):
        raise ValueError("The bank or question has changed")
    code = Factors(len(bank) + 1)
    decoded = code.recover(wire.packet)
    ids = decoded.ids
    if len(ids) != len(query) or sha256(code.pack(ids)).hexdigest() != wire.canonical:
        raise ValueError("Broken or misaligned factor stream")
    cells = tuple(
        (bank.cells[a] if a < len(bank) else query.cells[i]).anonymous() for i, a in enumerate(ids)
    )
    if sum(g.width * g.height for g in cells) > 64_000_000:
        raise ValueError("Split large replies before framing")
    return Folio(cells), decoded


@dataclass(frozen=True, slots=True)
class Reply:
    answer: Folio
    wire: Wire
    ids: tuple[int, ...]


def send(bank: Folio, query: Folio, points: Iterable[Proposal], rule: str, cutoff: float | None = None):
    if len(bank) < 2 or len(query) == 0:
        raise ValueError("A nonempty query and a gallery are required")
    code = Factors(len(bank) + 1)
    attempts = tuple(q.action(len(bank), rule, cutoff) for q in points)
    if len(attempts) != len(query):
        raise ValueError("Mismatched proposals")
    raw = code.pack(attempts)
    wire = Wire(bank.fingerprint, query.fingerprint, raw, sha256(raw).hexdigest())
    answer, got = read(bank, query, wire)
    if got.ids != attempts or any(a or b for a, b in got.errors):
        raise ArithmeticError("Address disagreement")
    return Reply(answer, wire, got.ids)
