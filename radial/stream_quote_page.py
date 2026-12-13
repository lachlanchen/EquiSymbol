"""Point to an answer in the image stream and return its original cells.

The language model can supply attention before an answer. No generated string,
Unicode projection or guessed reading is a substitute for a selected image.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256

from .stream_edges import Edges
from .stream_exchange import dumps, loads
from .stream_folio import Folio
from .stream_image_pointer import CELLS, INTERVAL


@dataclass(frozen=True)
class Page:
    original: Folio
    positions: tuple[int, ...]
    cells: Folio

    @classmethod
    def prepare(cls, original, positions=None):
        if not isinstance(original, Folio) or not len(original):
            raise ValueError("Empty page")
        if positions is None:
            positions = tuple(range(len(original)))
        index = tuple(positions)
        if (
            not index
            or any(
                isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < len(original)
                for i in index
            )
            or any(i >= j for i, j in zip(index, index[1:]))
        ):
            raise ValueError("Reading order must preserve distinct source addresses")
        return cls(original, index, original.take(index))

    def check(self):
        raw = self.original.take(self.positions)
        if raw.strip_labels() != self.cells.strip_labels():
            raise ValueError("Different input pixels at the source addresses")

    def locate(self, code):
        self.check()
        instruction, errors = Edges.receive(code)
        if (
            any(errors)
            or code != instruction.pack()
            or instruction.length > INTERVAL
            or instruction.left + instruction.length > len(self.cells)
        ):
            raise ValueError("Damaged or out of range address")
        where = self.positions[instruction.left : instruction.left + instruction.length]
        response = self.original.take(where)
        if response.strip_labels() != instruction.subset(self.cells).strip_labels():
            raise ValueError("Different answer at original addresses")
        return response, where


@dataclass(frozen=True)
class Reply:
    marks: object
    positions: tuple[int, ...]
    question_guess: str
    document_guess: str
    windows: int
    source: str
    question: str

    @property
    def reading(self):
        i = self.marks.left
        return self.document_guess[i : i + len(self.positions)]

    def trace(self):
        return dict(
            **self.marks.receipt(),
            original=self.source,
            question_pixels=self.question,
            original_positions=self.positions,
            estimates=dict(question=self.question_guess, page=self.document_guess, answer=self.reading),
            windows=self.windows,
        )


def restore(joint, question, page, mark, reading, windows):
    """Check the co-ordinates against the pre-recognition rectangles and the saved reply."""
    if mark.source != page.cells.fingerprint:
        raise ValueError("Position was predicted on a different page")
    cells, addresses = page.locate(mark.edges)
    ink = joint.read(loads(mark.packet, joint)).cells
    if (
        cells.strip_labels() != mark.visual.strip_labels()
        or ink.strip_labels() != cells.strip_labels()
        or mark.left != page.positions.index(addresses[0])
        or dumps(joint.encode(ink)) != mark.packet
    ):
        raise ValueError("Response pixels differ from the requested source")
    q, p = reading
    if len(q) != len(question.cells) or len(p) != len(page.cells):
        raise ValueError("Reading shifted cells")
    return Reply(mark, addresses, q, p, windows, page.original.fingerprint, question.cells.fingerprint)


def answer(model, question: Page, source: Page, *, compare=False):
    """Read the images directly. Estimates are diagnostics, and can be wrong."""
    question.check()
    source.check()
    if len(question.cells) + len(source.cells) > CELLS:
        raise ValueError(f"Keep the entire question and passage within {CELLS} glyphs")
    seen = {}

    def observe(evidence, scores, suppressed):
        if len(evidence.reading) != 1 or evidence.missing:
            raise ValueError("Question exceeds the available attention window")
        seen[suppressed] = (evidence.reading[0], int(evidence.windows[0]))

    if compare and model.arm == "image":
        raise ValueError("The image reader has no language attention")
    chosen = model.predict([(question.cells, source.cells)], suppress=compare, observe=observe)
    out = {}
    for suppressed in [False, True] if compare else [False]:
        key = model.arm + ("-suppressed" if suppressed else "")
        mark = chosen[key][0]
        if mark is None or mark.arm != key:
            raise ValueError("No valid selection")
        out[key] = restore(model.joint, question, source, mark, *seen[suppressed])
    return out


def transport(joint, source: Page, code: bytes, record: dict):
    """Reopen a saved selection from the exact pixels without loading any learned weights."""
    if not all(
        (
            source.original.fingerprint == record.get("original"),
            source.cells.fingerprint == record.get("source"),
            sha256(code).hexdigest() == record.get("coordinate"),
        )
    ):
        raise ValueError("Different source or address")
    cells, i = source.locate(code)
    packet = dumps(joint.encode(cells))
    if (
        tuple(record["original_positions"]) != i
        or record["left"] != source.positions.index(i[0])
        or record["cells"] != len(cells)
        or record["right"] != record["left"] + len(cells)
        or cells.fingerprint != record["sha256"]
        or sha256(packet).hexdigest() != record["surface"]
    ):
        raise ValueError("Changed reply address or ink")
    return packet
