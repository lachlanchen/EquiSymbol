"""Read one untranscribed picture and, when supported, ask the language model about its record."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import torch

from .stream_codec import V
from .stream_dialogue_binding import display
from .stream_drawing_book import Book, Suggestion
from .stream_example_bank import one, NBYTES
from .stream_exchange import dumps, loads
from .stream_folio import Folio, png
from .stream_local_words import prepare
from .stream_reference import BASE, CARD, Illustrator, Model

WRITER = "a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9"


@dataclass(frozen=True)
class Answer:
    kind: str
    hypothesis: Suggestion
    question: Folio
    article: Folio | None
    turn: object | None

    @property
    def input(self):
        return Folio((self.hypothesis.source.original,))

    @property
    def visual(self):
        # No narration, fabricated name or guessed spelling on a rejected image.
        return self.turn.result.visual if self.turn is not None else self.input

    @property
    def status(self):
        return self.turn.result.stop if self.turn is not None else self.hypothesis.status

    @property
    def bank(self):
        if self.turn is None:
            return Folio(())
        return self.turn.bank if self.kind == "native" else self.turn.source

    def report(self, full=False):
        name = "EquiSymbol · unencoded glyph"
        steps = []
        if self.turn is None:
            reply = dict(
                generator=name,
                key=None,
                found=False,
                valid_utf8=None,
                raw=None,
                reading=None,
                selections=[],
                addresses=[],
                images=[],
            )
        else:
            t = self.turn
            record = self.hypothesis.page
            if not self.hypothesis.accepted or record is None:
                raise ValueError("Missing record")
            if self.kind == "native":
                steps = t.steps
                pictures = [
                    dict(
                        id=V + i,
                        sha=g.digest,
                        size=(g.width, g.height),
                        references=[k for k, p in enumerate(t.positions) if t.prompt[p] == V + i],
                    )
                    for i, g in enumerate(self.bank.cells)
                ]
                reply = dict(
                    generator="EquiSymbol · native",
                    prompt=t.prompt,
                    occurrences=t.positions,
                    images=pictures,
                    inputs=t.inputs,
                )
                if full:
                    reply["steps"] = [asdict(s) for s in steps]
            else:
                steps = t.steps
                reply = t.receipt(full=full)
            result = t.result
            source_map = {x["id"]: x for x in reply["images"]}
            selected = [
                dict(step=s.index, **source_map[s.action]) for s in steps if s.action in source_map
            ]
            expected = [self.bank.cells[j].digest for j in result.addresses]
            shown = {g.digest for g in self.bank.cells}
            if (
                tuple(s.action for s in steps) != result.actions
                or [r["sha"] for r in selected] != expected
                or [g.digest for g in self.visual.cells if g.digest in shown] != expected
            ):
                raise RuntimeError("Actual and rendered image positions disagree")
            reply.update(
                key=record.head,
                found=True,
                selections=selected,
                valid_utf8=result.valid_utf8,
                raw=result.raw,
                reading=result.projection,
                addresses=list(result.addresses),
            )
        reply.update(
            route="visual_index",
            writer=self.kind,
            stop=self.status,
            consultation=self.hypothesis.report(),
            projected=self.turn is not None,
            rendered=self.visual.fingerprint,
            record=self.article.fingerprint if self.article is not None else None,
        )
        return reply


class Library:
    """Only pixels select the document. Only the writer decides which marks to emit."""

    def __init__(self, book, writer, *, kind="native"):
        if kind not in {"native", "small", "direct"}:
            raise ValueError("A direct image channel is required")
        self.writer = writer
        self.agent = writer.agent
        self.book = book
        self.kind = kind

    @classmethod
    def load(cls, release, *, kind="native", fit=None, device="cpu"):
        if kind == "native":
            agent, card = Model.load(CARD, device=device, expected=BASE)
        else:
            from .stream_dialogue_room import Room

            writer = Room.load(kind, fit, device=device)
            agent = writer.agent
        try:
            if kind == "native":
                writer = Illustrator.attach(agent, card, WRITER)
            return cls(Book.load(agent.model.shelf, release), writer, kind=kind)
        except BaseException:
            agent.close()
            raise

    def identify(self, image):
        return self.book.read(image, joint=self.agent.joint)

    @torch.inference_mode()
    def answer(self, image, question, *, limit=256, notify=None, edit=None, history=()):
        with self.agent.guard:
            return self._compose(
                self.identify(image), question, limit=limit, notify=notify, edit=edit, history=history
            )

    @torch.inference_mode()
    def _compose(self, hyp, question, *, limit=256, notify=None, edit=None, history=()):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
            raise ValueError("Use an output limit between 1 and 512")
        with self.agent.guard:
            joint = self.agent.joint
            if isinstance(question, str):
                if not question.strip() or len(question.encode()) > 4096:
                    raise ValueError("Enter a short question")
                question = joint.alphabet.spelling.render(question.encode())
            if not isinstance(question, Folio) or not len(question):
                raise ValueError("Supply a question")
            question = joint.transfer(question)[0].cells
            if not hyp.accepted:
                return Answer(self.kind, hyp, question, None, None)
            page = display(joint, self.agent.model.shelf, hyp.page).surface
            surface = joint.transfer(page)[0].cells
            if self.kind == "native":
                if history:
                    raise ValueError("This writer uses one turn")
                envelope = prepare(joint, surface, question)
                bound = envelope.bind(joint)
                budget = min(limit, self.writer.network.cfg.context - len(bound.prompt) + 1)
                if budget <= 0:
                    raise ValueError("Question and article exceed the writer context")
                turn = self.writer.generate(
                    bound, envelope.images, budget, envelope.inputs, surface, edit=edit, notify=notify
                )
            else:
                turn = self.writer.render(
                    surface, question, limit=limit, edit=edit, notify=notify, history=history
                )
            return Answer(self.kind, hyp, question, surface, turn)


def export(answer, joint, folder):
    report = answer.report(full=True)
    files = {}

    def put(k, raw):
        (folder / k).write_bytes(raw)
        files[k] = sha256(raw).hexdigest()

    folder.mkdir(parents=True, exist_ok=False)
    put("query.png", png(answer.hypothesis.source.original.original()))
    for name, stream in [
        ("query", answer.input),
        ("question", answer.question),
        ("article", answer.article),
        ("answer", answer.visual),
    ]:
        if stream is None:
            continue
        raw = dumps(joint.encode(stream))
        again = joint.read(loads(raw, joint)).cells
        if again.fingerprint != stream.fingerprint:
            raise ValueError("Stream transport failed")
        put(name + ".eqg", raw)
        if name == "answer" and answer.turn is not None:
            for i, page in enumerate(stream.pages(), 1):
                put(f"answer-{i:03d}.png", page)
    for i, g in enumerate(report["addresses"], 1):
        payload = answer.bank.cells[g]
        raw = png(payload.original())
        if one(raw).digest != payload.digest:
            raise ValueError("Raster export failed")
        put(f"figure-{i:03d}.png", raw)
    report.update(files=files)
    return report


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("question")
    p.add_argument("--release", required=True)
    p.add_argument("--writer", choices=("native", "small", "direct"), default="native")
    p.add_argument("--fit", help="Required for the partner models")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.source.stat().st_size > NBYTES:
        p.error("Supply one sign and a fresh destination")
    start = perf_counter()
    torch.set_num_threads(1)
    library = Library.load(args.release, kind=args.writer, fit=args.fit, device=args.device)
    try:
        ready = perf_counter()
        answer = library.answer(args.source.read_bytes(), args.question)
        if args.device == "cuda":
            torch.cuda.synchronize()
        end = perf_counter()
        d = export(answer, library.agent.joint, args.out)
        d.update(
            release=args.release,
            fit=WRITER if args.writer == "native" else args.fit,
            load=ready - start,
            process=end - ready,
        )
        (args.out / "answer.json").write_text(
            json.dumps(d, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
        )
        print(
            json.dumps(
                {q: d[q] for q in ("key", "found", "raw", "stop", "addresses", "load", "process")},
                ensure_ascii=False,
            )
        )
    finally:
        library.agent.close()


if __name__ == "__main__":
    cli()
