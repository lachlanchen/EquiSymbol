"""Read a subject from pixels and ask a collection for one original page.

A title is a visual interval. The collection decides how to store it.
The default in-memory collection does not decode characters.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from ..stream_folio import Folio
from ..stream_scroll import Address
from .language import Copy, Tape
from .workbench import ILM


@dataclass(frozen=True)
class Entry:
    page: Folio
    identity: str

    def __post_init__(self):
        if (
            not isinstance(self.identity, str)
            or not self.identity
            or not isinstance(self.page, Folio)
            or not len(self.page)
            or self.page != self.page.strip_labels()
        ):
            raise ValueError("Use a nonempty, anonymous page and an external identity")


class Collection:
    """A visual index. Reject inconsistent entries on identical input pixels."""

    def __init__(self, pairs):
        self._rows = {}
        for title, body in pairs:
            if not isinstance(title, Folio) or not len(title) or not isinstance(body, Folio):
                raise ValueError("Use two nonempty visual sequences")
            pixels = title.strip_labels()
            v = body.strip_labels()
            row = (pixels, Entry(v, v.fingerprint))
            if row != self._rows.setdefault(pixels.fingerprint, row):
                raise ValueError("Two different records on the same visible title")

    def __len__(self):
        return len(self._rows)

    def __call__(self, pictures):
        found = self._rows.get(pictures.fingerprint)
        if found is None:
            return None
        if pictures.strip_labels() != found[0]:
            raise ValueError("Visual digest mismatch")
        return found[1]


@dataclass(frozen=True)
class Reference:
    question: Folio
    copy: Copy
    probability: float
    second: float

    def __post_init__(self):
        address = self.address
        if (
            self.copy.source != self.question.fingerprint
            or self.title.fingerprint != self.copy.expected
            or self.question.strip_labels() != self.question
            or address.right > len(self.question)
            or not 0 <= self.second <= self.probability <= 1
            or not isfinite(self.probability)
        ):
            raise ValueError("Question and selected title must agree")

    @property
    def address(self):
        spot, repairs = Address.receive(self.copy.packet)
        if any(repairs) or spot.pack() != self.copy.packet:
            raise ValueError("Use the original interval")
        return spot

    @property
    def title(self):
        return self.address.cells(self.question)

    def record(self):
        return dict(
            question=self.copy.source,
            left=int(self.address.left),
            right=int(self.address.right),
            address=self.copy.packet.hex(),
            title=self.copy.expected,
            probability=self.probability,
            second=self.second,
        )


@dataclass(frozen=True)
class Visit:
    reference: Reference
    entry: Entry | None

    def __post_init__(self):
        if self.entry is not None and not isinstance(self.entry, Entry):
            raise ValueError("A visit must return an original page or no page")

    def prompt(self, gap):
        """Keep both the displayed page and the actual question. No selected answer enters."""
        if self.entry is None:
            raise LookupError("The selected title has no page")
        if not isinstance(gap, Folio) or not len(gap):
            raise ValueError("Provide a visual separator")
        return Folio(self.entry.page.cells + gap.strip_labels().cells + self.reference.question.cells)

    def write(self, model, **options):
        gap = model.stream("\n\n").visual
        return model.write(self.prompt(gap), **options)


class Library:
    """One predicted span, one lookup. Custom collections receive no question metadata."""

    def __init__(self, pointer, collection, *, model=None):
        self.pointer = pointer
        self.collection = collection
        self.model = model if model is not None else ILM()

    @classmethod
    def load(cls, file, sha256, collection, *, device="cpu", model=None):
        from ..stream_deictic import Pointer

        return cls(Pointer.load(file, sha256, device=device), collection, model=model)

    def select(self, question):
        if isinstance(question, Folio):
            image = question.strip_labels()
        elif isinstance(question, Tape):
            image = question.visual
        else:
            image = self.model.stream(question).visual
        if not len(image):
            raise ValueError("Provide a visible question")
        answer = self.pointer.select(image)
        addr = Address(answer.begin, answer.end - answer.begin)
        if answer.field != "question" or answer.chosen != addr.cells(image):
            raise ValueError("Selection changed the original question")
        return Reference(
            image,
            Copy(image.fingerprint, addr.pack(), answer.chosen.fingerprint),
            float(answer.probability),
            float(answer.next_probability),
        )

    def visit(self, question):
        key = self.select(question)
        return Visit(key, self.collection(key.title))

    def write(self, question, **options):
        return self.visit(question).write(self.model, **options)
