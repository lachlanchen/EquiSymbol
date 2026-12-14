"""Optional live reader for the assessed one-consultation, two-stage decision."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import torch

from .stream_article_signal import Guided, displayed, ROOT, ARTIFACT
from .stream_dispatch import Choice
from .stream_subject_desk import Illustrated
from .stream_folio import Folio
from .stream_edition import entry, portfolio
from .stream_illustrated_writer import camera_pieces, image, ANSWERS
from .stream_local_words import prepare

CHECK = "836c89182172f1101b53c313d22e6561ad8d58784c4926ccd4720c2241cfa2b8"
RESULT = "683f01286199d3edaeb234297e693f5d66f7dac7ce58e4d26edce6203d3eef8d"
LEARNED = "c4bf1731f4941ff70f1cef5c0afcae0efd0acf9681d0978ac6f590128df03cf6"


def verify(pin, root=ROOT):
    if pin != CHECK:
        raise ValueError("Use the assessed illustrated editor")

    def record(name, expected):
        buf = (Path(root) / ARTIFACT.parent / name).read_bytes()
        if sha256(buf).hexdigest() != expected:
            raise ValueError("Different evaluation")
        return json.loads(buf)

    audit = record("verification.json", pin)
    grade = record("result.json", RESULT)
    if (
        audit["result"] != RESULT
        or audit["freeze"] != grade["freeze"]
        or not audit["meets_criteria"]
        or audit["questions"] != 4608
        or not grade["decision"]["approved_for_browser"]
        or grade["fit"] != LEARNED
    ):
        raise ValueError("Require matched retrieval and writing controls")


@dataclass(frozen=True)
class Article(Illustrated):
    initial: Choice
    selected: Choice
    count: int | None

    def trace(self, full=False):
        return super().trace(full) | dict(
            dispatch=self.selected.report(), lookup_route=self.initial.report(), drawing_count=self.count
        )


class Reader(Guided):
    @torch.inference_mode()
    def answer(self, q, *, edit=None, notify=None, drawings=None):
        text, other = camera_pieces(q)
        if other is not None:
            raise ValueError("Use one question")
        if drawings is None:
            r = super().answer(q, edit=edit, notify=notify)
            bank = Folio(
                tuple(
                    r.answer.bank.cells[r.answer.prompt[i] - self.shared.joint.start]
                    for i in r.answer.positions
                )
            )
            return Article(
                self.arm,
                r.visit,
                r.answer,
                r.items,
                r.edited,
                bank.fingerprint if len(bank) else None,
                bank,
                (),
                r.initial,
                r.choice,
                r.count,
            )
        with self.agent.guard:
            initial, first = self.shared.choose(q.query.folio)
            visit = first.consult(q)
            p = visit.page
            if p is None:
                raise ValueError("No entry to change")
            count = displayed(p)
            revised = self.art.update(initial, count)
            writer = self.shared.members[revised.arm]
            items = portfolio(p)
            original = Folio(tuple(image(self.agent.model.shelf, r) for r in items))
            changed = drawings.changed(original)
            bank = drawings.pictures
            source = entry(p, items).render(writer.joint.alphabet.spelling, lambda i: bank.cells[i])
            request = prepare(writer.joint, source, text)
            bound = request.bind(writer.joint)
            seen = Folio(
                tuple(
                    request.images.cells[bound.prompt[i] - writer.joint.start] for i in bound.positions
                )
            )
            if seen.strip_labels() != bank.strip_labels():
                raise ValueError("Drawing identity changed before answering")
            reply = writer.generate(
                bound, request.images, ANSWERS, request.inputs, source, edit=edit, notify=notify
            )
            return Article(
                self.arm,
                visit,
                reply,
                items,
                True,
                original.fingerprint,
                bank,
                changed,
                initial,
                revised,
                count,
            )


def install(desk, digest):
    from .stream_desk_precision import Checked
    from .stream_quotation_choice import share

    verify(digest)
    field = desk.choices["excerpts"].writers["reference"] if "excerpts" in desk.choices else None
    writer = Reader.attach(
        desk.agent, desk.card, LEARNED, picture=desk.writers["reference"], field=field
    )
    for member in writer.shared.members.values():
        if not isinstance(member.module, Checked):
            member.module = Checked(member.module)
    desk.choices["guided"] = share(desk, writer, digest, name="guided", typed=True)
    return writer.shared.members["illustrated"]
