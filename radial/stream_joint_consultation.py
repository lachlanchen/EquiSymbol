"""Use a native visual language model to ask the catalogue and a glyph writer to answer.

Passing a document bypasses search. A miss is an explicit event. The original
rectangles and the text projection remain separately accessible.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import argparse
import json

from .stream_book_camera import Plate
from .stream_dialogue_binding import display
from .stream_exchange import dumps, loads
from .stream_folio import Folio
from .stream_illustrated_writer import Consultation
from .stream_reference import BASE, CARD, Model, Illustrator, input_file
from .stream_source_evidence import examine
from .stream_visible_decode import Reply, Writer, WRITER, export


@dataclass(frozen=True)
class Answer:
    visit: Consultation | None
    document: Folio | None
    reply: Reply | None
    evidence: dict | None

    @property
    def title(self):
        return None if self.visit is None else self.visit.literal

    def trace(self):
        page = self.visit.page if self.visit else None
        return dict(
            lookup=self.visit.title.trace() if self.visit else None,
            title=self.title,
            status=("miss" if self.reply is None else "document" if self.visit is None else "consulted"),
            document=self.document.fingerprint if self.document is not None else None,
            citations=page.citations() if page else [],
            source_comparison=self.evidence,
        )


class ConsultationWriter:
    """An explicit reference request can use either writer, with a shared catalogue and camera."""

    def __init__(self, seeker, writer):
        if writer.agent is not seeker.agent:
            raise ValueError("The title model and writer must share the input camera")
        if not writer.native and writer.writer.arm not in ("small", "direct"):
            raise ValueError("Use an illustrated writer")
        self.seeker = seeker
        self.writer = writer
        self.agent = seeker.agent
        self.joint = writer.joint

    @classmethod
    def load(cls, arm="native", fit=None, *, device="cpu", books=False):
        agent, card = Model.load(CARD, device=device, expected=BASE, books=books)
        try:
            return cls.attach(agent, card, arm, fit, device=device)
        except BaseException:
            agent.close()
            raise

    @classmethod
    def attach(cls, agent, card, arm, fit=None, *, device="cpu"):
        if arm not in ("native", "small", "direct"):
            raise ValueError("Expected native, small or direct")
        if arm == "native" and fit not in (None, WRITER):
            raise ValueError("Unrecognized native model")
        seek = Illustrator.attach(agent, card, WRITER)
        if arm == "native":
            return cls(seek, Writer(seek))
        from .stream_dialogue_room import Room

        return cls(seek, Writer(Room.attach(agent, arm, fit, device=device)))

    def consult(self, q):
        """Infer a literal title only from the present question, never from history or object labels."""
        if q.question is not None or isinstance(q.seen, Plate):
            raise ValueError("Use one text or canonical glyph question to search the catalogue")
        if self.agent.model.shelf is None:
            raise ValueError("No catalogue installed")
        with self.agent.guard:
            seen = self.joint.transfer(q.seen.folio)[0].cells
            if any(g.text is None for g in seen.cells):
                raise ValueError("Unencoded input requires document reading")
            # Recreate the unassisted view from measured glyph pixels, ignoring
            # supplied readings and caller-provided routing metadata.
            clean = self.agent.see(seen.project())
            if clean.seen.folio.fingerprint != seen.fingerprint:
                raise ValueError("A projected title query cannot replace the observed marks")
            return self.seeker.consult(clean)

    def answer(self, q, *, limit=256, policy="path", visit=None, output=None):
        kwargs = dict(limit=limit, policy=policy, visit=visit, output=output)
        with self.agent.guard:
            shelf = self.agent.model.shelf
            if (
                q.question is not None
                or isinstance(q.seen, Plate)
                or any(self.joint.known(g) is None for g in q.seen.folio.cells)
            ):
                reply = self.writer.answer(q, consult=False, **kwargs)
                if isinstance(q.seen, Plate):
                    from .stream_mixed_writer import plate_source

                    source = plate_source(q.seen, self.joint.alphabet.spelling, None)
                else:
                    source = q.seen.folio
                return Answer(None, source, reply, examine(self.joint, shelf, source, reply.visual))
            hand = self.consult(q)
            if hand.page is None:
                return Answer(hand, None, None, None)
            page = display(self.joint, shelf, hand.page).surface
            prior = () if self.writer.native else q.history
            reply = self.writer.render(page, q.seen.folio, history=prior, **kwargs)
            reply = replace(reply, route="native catalogue", title=hand.literal)
            return Answer(hand, page, reply, examine(self.joint, shelf, page, reply.visual))

    def __call__(self, source, question=None, *, history=(), **kwargs):
        return self.answer(self.agent.see(source, question, history=history), **kwargs)


def save(model, answer, folder):
    if answer.reply is None:
        folder.mkdir(parents=True, exist_ok=False)
        item = {}
    else:
        item = export(model.writer, answer.reply, folder)
    record = answer.trace()
    if answer.document:
        wire = dumps(model.joint.encode(answer.document))
        actual = model.joint.read(loads(wire, model.joint)).cells
        if actual.fingerprint != record["document"]:
            raise ValueError("Export would change the image")
        (folder / "document.eqg").write_bytes(wire)
        record["packet"] = sha256(wire).hexdigest()
        for j, png in enumerate(answer.document.pages(), 1):
            (folder / f"document-{j}.png").write_bytes(png)
    (folder / "reference.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return dict(
        status=record["status"],
        title=record["title"],
        answer=item.get("raw"),
        stop=item.get("stop"),
        pictures=item.get("addresses", []),
        output=str(folder),
    )


def cli():
    import torch
    import cv2

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question")
    p.add_argument("--document", type=Path, help="A page image or editable .eqg stream")
    p.add_argument("--writer", choices=("native", "small", "direct"), default="native")
    p.add_argument("--fit", help="Training manifest SHA-256 for the selected partner adapter")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--policy", choices=("ordinary", "path", "mass"), default="path")
    p.add_argument("--books", action="store_true", help="Enable the optical book-page detector")
    p.add_argument("--reading-room", help="SHA-256 of an expanded interactive catalogue")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a new output folder")
    if not a.fit and a.writer != "native":
        p.error("Supply the training manifest hash using --fit")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = ConsultationWriter.load(a.writer, a.fit, device=a.device, books=a.books)
    try:
        if a.reading_room:
            from .stream_unified import HERE
            from .stream_reading_room import ReadingRoom

            model.agent.model.shelf = ReadingRoom.extend(model.agent.model.shelf, HERE, a.reading_room)
        request = (input_file(a.document, model), a.question) if a.document else (a.question,)
        result = model(*request, policy=a.policy)
        print(json.dumps(save(model, result, a.out), ensure_ascii=False))
    finally:
        model.agent.close()


if __name__ == "__main__":
    cli()
