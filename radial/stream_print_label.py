"""A book label can be read as one string or as independently recognized glyphs."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path

from .stream_imprint import vertical
from .stream_letter import LetterReader, bounded
from .stream_folio import Folio, Glyph
from .stream_caption import Caption


@dataclass(frozen=True)
class PrintReading:
    index: int
    label: str | None
    origin: str
    whole: Caption
    strip: Glyph | None
    letters: Folio
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    groups: tuple[int, ...]

    @property
    def open(self):
        return self.letters.project(suggestions=True) or None


def decide(word, letters, probs, minimum):
    """Only cross a disagreement with a strong reading at *every* position."""
    if not letters:
        return word, "whole" if word else "unread"
    if not len(letters) == len(probs):
        raise ValueError("Unexpected character count")
    if word == letters:
        return word, "agreement"
    if min(probs) >= minimum:
        return letters, "spelling"
    if (
        word is None
        or len(word) != len(letters)
        or any(p >= minimum and a != b for p, a, b in zip(probs, word, letters, strict=True))
    ):
        return None, "unread"
    return word, "whole"


class PrintLabels:
    def __init__(self, camera, caption, threshold, stretch):
        if not 0.5 <= threshold <= 1 or not 0.5 <= stretch <= 1.5:
            raise ValueError("Expected calibrated label parameters")
        self.eye = LetterReader(camera)
        self.caption = caption
        self.threshold = threshold
        self.stretch = stretch

    @classmethod
    def load(cls, camera, caption, path, expected):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified print settings")
        c = json.loads(raw)["choice"]
        return cls(camera, caption, c["threshold"], c["stretch"])

    def __call__(self, page):
        labels = self.caption(page)
        return self.read(page.plane, page.items, labels)

    def read(self, frame, items, labels):
        columns = vertical(frame, items, (a.index for a in labels))
        records = iter(
            bounded(self.eye, (g for s in columns for g in s.letters.cells), stretch=self.stretch)
        )
        linked = []
        for ref, col in zip(labels, columns, strict=True):
            if ref.index != col.index:
                raise ValueError("Crossed label binding")
            scores = [next(records) for g in col.letters.cells]
            lower = tuple(r.low for _, r in scores)
            upper = tuple(r.high for _, r in scores)
            groups = tuple(r.groups for _, r in scores)
            letters = Folio(
                tuple(
                    replace(g, suggested=a, confidence=p.low)
                    for g, (a, p) in zip(col.letters.cells, scores, strict=True)
                )
            )
            text = letters.project(suggestions=True) or None
            choice, route = decide(ref.label, text, lower, self.threshold)
            linked.append(
                PrintReading(ref.index, choice, route, ref, col.evidence, letters, lower, upper, groups)
            )
        assert next(records, None) is None
        return tuple(linked)
