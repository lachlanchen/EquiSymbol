"""Single literal lookup with a replaceable drawing layer in the illustrated reader."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .stream_folio import Folio
from .stream_illustrated_writer import ANSWERS, HERE, Response, Consultation, camera_pieces, image
from .stream_edition import entry, portfolio
from .stream_local_words import prepare
from .stream_subject import Subject
from .stream_shared_editor import ILLUSTRATED


VERIFY = "9fb82b94564903810a80320f0a28e92d4e5b1ec47eb871f71db77103c126843f"
OUTCOME = "e827f8e39cf57353cfb1fa2bcb1d4a7476e84294c4c6ab2065aee1d0be693af3"
CASE = "evidence/stream-v1/excerpts/address"


def checked(digest, root=HERE):
    """Restore only the assessed, optional method. Do not depend on private exam questions."""
    if digest != VERIFY:
        raise ValueError("Use the reviewed subject locator")

    def read(file, sha):
        raw = (Path(root) / CASE / file).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError("Changed subject evaluation")
        return json.loads(raw)

    receipt = read("recount.json", digest)
    grade = read("result.json", OUTCOME)
    if (
        receipt["score"] != OUTCOME
        or receipt["freeze"] != grade["subjects"]
        or receipt["questions"] != 4608
        or not grade["decision"]["eligible_for_browser"]
    ):
        raise ValueError("Subject lookup unavailable")


@dataclass(frozen=True)
class Drawings:
    original: str
    pictures: Folio

    @classmethod
    def parse(cls, agent, change):
        from .stream_desk import mark, bounded

        if (
            not isinstance(change, dict)
            or set(change) != {"original", "eqg"}
            or not isinstance(change["original"], str)
            or not isinstance(change["eqg"], str)
        ):
            raise ValueError("Supply the original fingerprint and edited drawing stream")
        tape = mark(agent, {"eqg": change["eqg"]})
        current = bounded(agent.joint.read(tape).cells)
        if not len(current) or any(g.text is not None for g in current.cells):
            raise ValueError("Use unlabelled drawings only")
        return cls(change["original"], current)

    def changed(self, before):
        after = self.pictures
        if self.original != before.fingerprint or len(after) != len(before):
            raise ValueError("Keep one picture per position in the current entry")
        if not len(after) or any(g.text is not None for g in after.cells):
            raise ValueError("Expected anonymous drawings")
        changes = tuple(
            i
            for i, (x, y) in enumerate(zip(before.cells, after.cells, strict=True))
            if (x.width, x.height, x.rgba) != (y.width, y.height, y.rgba)
        )
        if not changes:
            raise ValueError("No drawing changed")
        return changes


@dataclass(frozen=True)
class Illustrated(Response):
    original: str | None
    drawings: Folio
    changed: tuple[int, ...]

    def trace(self, full=False):
        trace = super().trace(full)
        trace["drawing_layer"] = dict(
            original=self.original, current=self.drawings.fingerprint, changed=list(self.changed)
        )
        for i in self.changed:
            r = trace["illustrations"][i]
            r["replaces"] = dict(sha=r["sha"], stage=r["stage"], source=r["source"])
            r.update(sha=None, stage=None, source="user")
        return trace


class Reader:
    def __init__(self, locator, writer):
        self.agent = writer.agent
        self.locator = locator
        self.writer = writer

    def answer(self, q, *, edit=None, notify=None, drawings=None):
        """One request, one literal span, at most one read from the local edition."""
        with self.agent.guard:
            text, other = camera_pieces(q)
            if other is not None:
                raise ValueError("Enter one complete question about a written subject")
            title = self.locator.select(q.query.folio)
            if title.question.project() != text:
                raise ValueError("Reading disagrees with the question")
            word = title.visual.project()
            shelf = self.agent.model.shelf
            page = shelf.lookup(word)
            visit = Consultation(title, word, page)
            writer = self.writer
            if drawings is None:
                result = writer.write(q, visit, edit=edit, notify=notify)
                answer, items = result.answer, result.items
                bank = Folio(
                    tuple(
                        answer.bank.cells[answer.prompt[p] - writer.joint.start]
                        for p in answer.positions
                    )
                )
                return Illustrated(
                    writer.arm,
                    visit,
                    answer,
                    items,
                    edit is not None,
                    bank.fingerprint if len(bank) else None,
                    bank,
                    (),
                )
            if page is None:
                raise ValueError("No entry to change")
            items = portfolio(page)
            before = Folio(tuple(image(shelf, x) for x in items))
            changed = drawings.changed(before)
            bank = drawings.pictures
            source = entry(page, items).render(writer.joint.alphabet.spelling, lambda i: bank.cells[i])
            data = prepare(writer.joint, source, text)
            bound = data.bind(writer.joint)
            prompt = bound.prompt
            actual = Folio(
                tuple(data.images.cells[prompt[p] - writer.joint.start] for p in bound.positions)
            )
            if actual.strip_labels() != bank.strip_labels():
                raise ValueError("Input drawings changed on readback")
            answer = writer.generate(
                bound, data.images, ANSWERS, data.inputs, source, edit=edit, notify=notify
            )
            return Illustrated(writer.arm, visit, answer, items, True, before.fingerprint, bank, changed)


def install(desk, digest, *, illustrated=None):
    from .stream_desk_precision import Checked
    from .stream_quotation_choice import share
    from .stream_placement_reader import attach

    checked(digest)
    writer = illustrated
    if writer is None:
        writer = attach(desk.agent, desk.card, "early", ILLUSTRATED)
        base = desk.writers["reference"]
        writer.reader, writer.table = base.reader, base.table
    if writer.agent is not desk.agent or writer.arm != "early":
        raise ValueError("The subject locator requires the illustrated continuation")
    if not isinstance(writer.module, Checked):
        writer.module = Checked(writer.module)
    locator = Subject.load(desk.agent, desk.card)
    author = Reader(locator, writer)
    desk.choices["subject"] = share(desk, author, digest, name="subject", typed=True)
