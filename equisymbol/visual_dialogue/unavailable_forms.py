"""Check for unanswered requests from the contrast between caption images.

The classroom exercise of naming which script is present is reversed here.
Given an image of a question and a visible entry, decide if an answer can
be quoted. No question text is decoded or compared with the label names.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import exp, fsum, isfinite, log
from PIL import Image
from radial.stream_folio import Glyph
from . import visual_quotation as q, volume

POLICIES = ("raw", "strongest", "pooled")


def key(cell):
    return sha256(cell.tobytes()).hexdigest()


@dataclass(frozen=True)
class Guard:
    top: float
    rival: float | None
    rival_logmass: float | None
    chance_absent: float

    @property
    def strongest(self):
        return self.rival is None or self.top > self.rival

    @property
    def pooled(self):
        return self.rival_logmass is None or self.top > self.rival_logmass


def compare(present, absent):
    if not present or not all(map(isfinite, (*present, *absent))):
        raise ValueError("Use a nonempty page with finite scores")
    top = max(present)
    if not absent:
        return Guard(top, None, None, 0.0)
    rival = max(absent)
    offset = max(rival, top)
    stored = fsum(exp(x - offset) for x in present)
    missing = fsum(exp(x - offset) for x in absent)
    # Stable even when every missing mass underflows at the shared offset.
    rival_logmass = rival + log(fsum(exp(x - rival) for x in absent))
    total = missing + stored
    if not 0 <= missing <= total or not isfinite(total) or total <= 0:
        raise ArithmeticError("Invalid softmax mass")
    d = Guard(top, rival, rival_logmass, missing / total)
    if d.pooled and not d.strongest:
        raise ArithmeticError("Unexpected reversal")
    return d


@dataclass(frozen=True)
class Check:
    visible: tuple
    outside: tuple
    logits: tuple
    guard: Guard | None
    reason: str

    def returnable(self, policy):
        if policy not in POLICIES:
            raise ValueError(policy)
        if policy == "raw":
            return self.reason != "no_reply"
        return self.guard is not None and getattr(self.guard, policy)

    def status(self, policy):
        if self.returnable(policy):
            return "quoted"
        return self.reason if self.guard is None else "declined"

    def record(self):
        return dict(**asdict(self), decision={p: self.status(p) for p in POLICIES})


@dataclass(frozen=True)
class Inventory:
    picture: Image.Image
    keys: tuple

    @classmethod
    def from_labels(cls, labels):
        """Produce ordinary caption cells. The marker area is opaque to the classifier."""
        if not 1 <= len(labels) <= 9:
            raise ValueError("Use one to nine distinct field labels")
        rows = []
        for i, name in enumerate(labels):
            # Vary only the unused slot width to keep all the printer's rows distinct.
            placeholder = Glyph.from_image(Image.new("RGB", (i + 1, 2), "white"))
            rows.append(volume.Slot(str(i), name, placeholder, ()))
        pic, _ = volume.Table("Fields", tuple(rows)).render()
        cells = q.printed(pic)
        if cells is None:
            raise ValueError("The catalogue cannot be read")
        names = tuple(map(key, cells))
        if len(set(names)) != len(rows):
            raise ValueError("Ambiguous caption images")
        return cls(pic, names)

    def inspect(self, selector, question, answer):
        if answer.reply is None:
            return Check((), (), (), None, "no_reply")
        observed = q.printed(answer.sheet.picture)
        if observed is None:
            raise ValueError("An unrecognised layout produced a field")
        ids = tuple(map(key, observed))
        if len(ids) != len(answer.decision.scores):
            raise ValueError("Unexpected page length")
        hidden = tuple(x for x in self.keys if x not in ids)
        if not set(ids).issubset(self.keys) or len(set(ids)) != len(ids):
            return Check(ids, hidden, (), None, "unknown_caption")
        logits = ()
        if hidden:
            result = q.find(selector, question, self.picture)
            if result.address is None:
                raise ValueError("The edition index is unreadable")
            # Only absent captions supply new evidence. All on-page scores stay fixed.
            population = dict(zip(self.keys, result.scores, strict=True))
            logits = tuple(population[k] for k in hidden)
        return Check(
            ids, hidden, logits, compare(answer.decision.scores, logits), "available"
        )


def reference():
    from .atlas_book import STAGES

    return Inventory.from_labels([volume.STAGES[k] for k in STAGES])
