"""Generate the visible reply before resolving language feedback addresses.

Run with a supplied page, a question that asks for a record, or direct
text. The same pixel index and decision functions serve the compact
language network and the bilingual partner.
"""

from __future__ import annotations

import argparse
from copy import copy
from dataclasses import dataclass, asdict
import json
from pathlib import Path

import torch

from .stream_book_camera import Plate
from .stream_codec import END
from .stream_dialogue_binding import display
from .stream_exchange import dumps
from .stream_folio import Folio
from .stream_local_words import prepare, Realization
from .stream_mixed_writer import plate_source
from .stream_reference import BASE, CARD, Model, Illustrator, input_file
from .stream_visible_law import Index, Edge, Impression

WRITER = "a4822c8f270e44cafa6f514e857f2e55f4c19e31e44ae0319aaca3f7395167b9"


@dataclass(frozen=True)
class Reply:
    result: Realization
    prompt: tuple[int, ...]
    source: Folio
    ink: tuple[Impression, ...]
    route: str
    title: str | None = None

    @property
    def visual(self):
        return self.result.visual

    def physical(self):
        return Folio(tuple(g for y in self.ink for g in y.surface.cells))

    def certificate(self):
        # Hash and boundary of every emitted mark including byte fragments.
        return [
            dict(
                end=y.boundary,
                visual=y.surface.fingerprint,
                marks=len(y.surface),
                logp=y.logp,
                branches=[asdict(i) for i in y.steps],
            )
            for y in self.ink
        ]


def original_at(step, cell):
    """An experimental intervention. The cell must really be available."""
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError("Use a nonnegative decision index")

    def condition(t, prefix, menu):
        if t == step:
            return Edge(cell.anonymous()) if not prefix else Edge(boundary="picture")

    return condition


class Pen:
    """One request. Receivers of the mark callback see pixels before coding."""

    def __init__(self, book, policy="path", visit=None, output=None):
        if policy not in ("path", "mass"):
            raise ValueError("Expected path or mass")
        self.book = book
        self.policy = policy
        self.visit = visit
        self.output = output
        self.ink = []
        self.feedback = []

    def choose(self, step):
        words = getattr(step, "logits", None)
        if words is None:
            words = step.words
        if words.ndim != 2 or words.size(0) != 1:
            raise ValueError("The interactive path accepts one state")
        if step.gate is None:
            law = self.book.law(words[0].detach().float().cpu().numpy())
        else:
            occ = getattr(step, "objects", None)
            if occ is None:
                occ = step.ids
            # One host transfer for the lexical scores and image law.
            # The occurrence identifiers are local and bounded by 127.
            flat = (
                torch.cat(
                    (
                        words[0].float(),
                        step.gate.reshape(1).float(),
                        step.slots[0].float(),
                        occ[0].float(),
                    )
                )
                .detach()
                .cpu()
                .numpy()
            )
            k = words.size(1)
            n = occ.size(1)
            law = self.book.law(
                flat[:k], float(flat[k]), flat[k + 1 : k + 1 + n], flat[k + 1 + n :].astype("int32")
            )
        t = len(self.ink)
        ask = None if self.visit is None else lambda prefix, menu: self.visit(t, prefix, menu)
        impression = self.book.walk(law, self.policy, ask)
        self.ink.append(impression)
        if self.output is not None:
            self.output(t, impression)
        # No action ID has been selected. Derive it from the exact pixels
        # and a segmentation boundary. Verify every equal-distance factor.
        key = self.book.receive(impression)
        self.feedback.append(key)
        return words.new_tensor([key], dtype=torch.long), words.new_tensor(
            [impression.logp], dtype=torch.float32
        )

    def verify(self, result):
        if tuple(self.feedback) != tuple(result.actions):
            raise ArithmeticError("Feedback diverged from physical trace")
        surface = self.book.render(self.ink)
        if surface.fingerprint != result.visual.fingerprint:
            raise ArithmeticError("Display differs from generated ink")


class Decision:
    """Delegate tensor access, replace the original token argmax."""

    def __init__(self, source, pen):
        self.source = source
        self.pen = pen

    def __getattr__(self, key):
        return getattr(self.source, key)

    def best(self):
        return self.pen.choose(self.source)


class Project:
    def __init__(self, adapter, pen):
        self.adapter = adapter
        self.pen = pen

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def score(self, *args, **kwargs):
        return Decision(self.adapter.score(*args, **kwargs), self.pen)


class Native:
    def __init__(self, module, pen):
        self.module = module
        self.pen = pen

    def decoder(self, *args):
        # The session and its recurrent cache are new on every call.
        x = self.module.decoder(*args)
        x.adapter = Project(x.adapter, self.pen)
        return x


class Writer:
    def __init__(self, writer):
        self.writer = writer
        self.native = isinstance(writer, Illustrator)
        self.agent = writer.agent
        self.joint = writer.joint
        if self.native:
            self.index = Index(writer.joint, (END,))
        else:
            from .stream_partner import STOPS

            if writer.arm not in ("small", "direct"):
                raise ValueError("Use a direct glyph model")
            self.index = Index(writer.channel, STOPS)

    @classmethod
    def load(cls, mode="native", fit=None, device="cpu", books=False):
        if mode == "native":
            agent, meta = Model.load(CARD, device=device, expected=BASE, books=books)
            try:
                return cls(Illustrator.attach(agent, meta, WRITER))
            except BaseException:
                agent.close()
                raise
        from .stream_dialogue_room import Room

        room = Room.load(mode, fit, device=device, books=books)
        try:
            return cls(room)
        except BaseException:
            room.agent.close()
            raise

    def _view(self, pen):
        if pen is None:
            return self.writer
        w = copy(self.writer)
        if self.native:
            w.module = Native(w.module, pen)
        else:
            w.decoder = copy(self.writer.decoder)
            w.decoder.reader = Project(w.decoder.reader, pen)
        return w

    def _chat(self, text, history, pen, limit):
        """Use only content and the two stop outcomes on a plain chat turn."""
        from .stream_foreign import Probabilities
        from .stream_partner import CLOSE, OPEN, STOPS

        p = self.agent.partner
        q = p.make((text,), history=history)
        state = p._inputs(q)
        for i in range(limit):
            out = p.net.model(return_dict=True, use_cache=True, **state)
            logits = p.net.lm_head(out.last_hidden_state[:, -1])[:, : CLOSE + 1].float()
            logits[:, OPEN] = -torch.inf
            word, _ = pen.choose(Probabilities(logits))
            if int(word.item()) in STOPS:
                break
            state = dict(
                input_ids=word[:, None],
                cache_position=state["cache_position"][-1:] + 1,
                attention_mask=state["attention_mask"].new_ones(1, len(q.ids) + i + 1),
                past_key_values=out.past_key_values,
            )
        status = "eos" if pen.feedback[-1] in STOPS else "cap"
        visual = pen.book.render(pen.ink)
        plain = None
        try:
            plain = self.index.joint.alphabet.spelling.bytes(visual).decode("utf-8")
        except UnicodeDecodeError:
            pass
        restored, receipt = self.joint.transfer(visual)
        result = Realization(
            restored.cells, tuple(pen.feedback), (), plain is not None, status, plain, receipt
        )
        pen.verify(result)
        return Reply(result, q.ids, Folio(()), tuple(pen.ink), "text")

    @torch.inference_mode()
    def render(
        self, document, question=None, *, limit=256, policy="path", visit=None, output=None, history=()
    ):
        """Generate on a supplied image stream. The optional flat control
        runs the original illustrated decoder without the instrument.
        """
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 512:
            raise ValueError("Use between 1 and 512 language steps")
        with self.agent.guard:
            env = prepare(self.joint, document, question)
            if policy == "ordinary" and (visit is not None or output is not None):
                raise ValueError("The original decoder has no prefix interface")
            pen = (
                None if policy == "ordinary" else Pen(self.index.book(env.images), policy, visit, output)
            )
            w = self._view(pen)
            if self.native:
                if history:
                    raise ValueError("This adapter accepts a single turn")
                bound = env.bind(self.joint)
                n = min(limit, w.network.cfg.context - len(bound.prompt) + 1)
                if n < 1:
                    raise ValueError("No output space after the complete question")
                result = w.generate(bound, env.images, n, env.inputs, document)
            elif env.images:
                result = w.render(document, question, limit=limit, history=history)
            else:
                if pen is None:
                    raise ValueError("The flat control is defined on illustrated inputs")

                def plain(x):
                    if hasattr(x, "vocab"):
                        return self.joint.read(x).cells.project()
                    return self.joint.transfer(x)[0].cells.project() if isinstance(x, Folio) else x

                text = plain(document)
                if question is not None:
                    text += "\n\n" + plain(question)
                return self._chat(text, history, pen, limit)
            if pen is not None:
                pen.verify(result.result)
            return Reply(
                result.result,
                tuple(result.prompt),
                env.images,
                tuple(pen.ink) if pen else (),
                "supplied",
            )

    @torch.inference_mode()
    def answer(self, q, *, consult=False, **kwargs):
        with self.agent.guard:
            source = q.seen.folio
            if isinstance(q.seen, Plate):
                source = plate_source(q.seen, self.joint.alphabet.spelling, None)
            ask = None if q.question is None else q.question.folio
            if consult:
                if ask is not None or any(self.joint.known(g) is None for g in source.cells):
                    raise ValueError("A consultation takes one complete textual question")
                if self.native:
                    v = self.writer.consult(q)
                    title = v.literal
                else:
                    from .stream_consult import look, visual

                    model = self.agent.model
                    v = look(
                        self.agent.partner,
                        visual(
                            model,
                            self.agent.see(self.joint.transfer(source)[0].cells.project()),
                            show_slots=False,
                        ),
                        q,
                        model.shelf,
                    )
                    title = v.head
                if v.page is not None:
                    article = display(self.joint, self.agent.model.shelf, v.page).surface
                    turn = self.render(article, source, history=q.history, **kwargs)
                    return Reply(turn.result, turn.prompt, turn.source, turn.ink, "library", title)
                if self.native:
                    raise LookupError("No article found for the model's title")
                turn = self.render(source, history=q.history, **kwargs)
                return Reply(
                    turn.result, turn.prompt, turn.source, turn.ink, "text after lookup miss", title
                )
            return self.render(source, ask, history=q.history, **kwargs)

    def __call__(self, source, question=None, *, history=(), **kwargs):
        q = self.agent.see(source, question, history=history)
        return self.answer(q, **kwargs)


def export(writer, reply, folder):
    """Save the pre-code spelling, display and EquiSymbol packet separately."""
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=False)
    for key, folio in (("actions", reply.physical()), ("answer", reply.visual)):
        for i, page in enumerate(folio.pages()):
            (root / f"{key}-{i+1}.png").write_bytes(page)
    if reply.visual:
        (root / "answer.eqg").write_bytes(dumps(writer.joint.encode(reply.visual)))
    data = dict(
        mode="native" if writer.native else writer.writer.arm,
        route=reply.route,
        title=reply.title,
        raw=reply.result.raw,
        stop=reply.result.stop,
        visual=reply.visual.fingerprint,
        source=[g.digest for g in reply.source.cells],
        addresses=reply.result.addresses,
        actions=reply.result.actions,
        decisions=reply.certificate(),
        edited=any(t.edited for item in reply.ink for t in item.steps),
    )
    (root / "reply.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    return data


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question", nargs="?")
    p.add_argument("--file", type=Path)
    p.add_argument("--mode", choices=["native", "small", "direct"], default="native")
    p.add_argument("--fit", help="SHA-256 of the partner adapter fit receipt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--books", action="store_true")
    p.add_argument("--consult", action="store_true")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--policy", choices=["path", "mass"], default="path")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if not a.file and not a.question:
        p.error("Provide a question, an image or a glyph packet")
    writer = Writer.load(a.mode, a.fit, device=a.device, books=a.books)
    try:
        args = (input_file(a.file, writer.agent), a.question) if a.file else (a.question, None)
        result = writer(*args, limit=a.limit, policy=a.policy, consult=a.consult)
        meta = export(writer, result, a.out)
        print(
            json.dumps(
                {k: meta[k] for k in ("mode", "route", "title", "raw", "stop", "addresses")},
                ensure_ascii=False,
            )
        )
    finally:
        writer.agent.close()


if __name__ == "__main__":
    cli()
