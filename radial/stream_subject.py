"""Locate one headword in the question and read one article, keeping the evidence visible."""

from __future__ import annotations
from base64 import b64encode, b64decode
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from .stream_visual_answer import Reader
from .stream_edges import Edges
from .stream_illustrated_writer import Consultation, camera_pieces
from .stream_exchange import dumps, loads
from .stream_folio import Folio

LEXICAL = "1b56f4d3d66f21a1127cc55cf00bb636a89f2b953efefd903320a3f621e7dcd9"


def identified(joint, value):
    """Accept native type or an addressed glyph stream with an exact reading."""
    if isinstance(value, str):
        if len(value) > 1024:
            raise ValueError("Question too long")
        value = joint.alphabet.spelling.render(value.encode())
    if not isinstance(value, Folio) or not len(value):
        raise ValueError("Ask about a subject in the question")
    clean = joint.read(loads(dumps(joint.encode(value.strip_labels())), joint)).cells
    if (
        any(g.text is None for g in clean.cells)
        or value.strip_labels() != clean.strip_labels()
        or not clean.project().strip()
    ):
        raise ValueError("The subject locator requires an exact reading of the question")
    return clean


def record(mark):
    return dict(**mark.receipt(), code=b64encode(mark.edges).decode("ascii"))


def decode(joint, question, note):
    """Restore the search key from pixels and the address, checking the accompanying receipt."""
    if (
        note.get("source") != question.fingerprint
        or note.get("arm") != "lexical"
        or note.get("stop") != "edge"
    ):
        raise ValueError("Different question or rule")
    edge = b64decode(note["code"], validate=True)
    loc, diffs = Edges.receive(edge)
    if any(diffs) or edge != loc.pack() or sha256(edge).hexdigest() != note["coordinate"]:
        raise ValueError("Changed address")
    span = loc.subset(question)
    encoded = dumps(joint.encode(span))
    key = joint.read(loads(encoded, joint)).cells
    if (
        key.strip_labels() != span.strip_labels()
        or any(g.text is None for g in key.cells)
        or note["anonymous"]
        or note["projection"] != key.project()
        or (loc.left, len(key), loc.left + len(key)) != (note["left"], note["cells"], note["right"])
        or note["sha256"] != key.fingerprint
        or note["surface"] != sha256(encoded).hexdigest()
    ):
        raise ValueError("Altered subject or spelling")
    p, second = note["probability"], note["runner_up"]
    if not isfinite(p) or not 0 < p <= 1 or (second is not None and not 0 <= second <= p):
        raise ValueError("Invalid location probability")
    return key


@dataclass(frozen=True)
class Selection:
    question: Folio
    visual: Folio
    note: dict

    def trace(self, full=False):
        return dict(
            selection=self.note,
            method="interval",
            raw=self.visual.project(),
            source=self.question.fingerprint,
        )


class Subject:
    def __init__(self, reader):
        if reader.arm != "lexical":
            raise ValueError("Expected the lexical locator")
        self.reader = reader

    @classmethod
    def load(cls, agent, card):
        return cls(
            Reader.load(
                "lexical",
                LEXICAL,
                device=next(agent.model.language.parameters()).device,
                shared=(agent, card),
            )
        )

    def select(self, question):
        joint = self.reader.joint
        source = identified(joint, question)
        mark = self.reader.select(source, None)
        note = record(mark)
        return Selection(source, decode(joint, source, note), note)

    def visit(self, agent, q):
        text, other = camera_pieces(q)
        if other is not None:
            raise ValueError("Type the subject and the request together")
        selection = self.select(text)
        literal = selection.visual.project()
        page = agent.model.shelf.lookup(literal)
        return Consultation(selection, literal, page)

    def answer(self, writer, q, *, edit=None, notify=None):
        with writer.agent.guard:
            return writer.write(q, self.visit(writer.agent, q), edit=edit, notify=notify)
