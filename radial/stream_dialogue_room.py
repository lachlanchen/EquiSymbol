"""A question, a document or a sequence of unencoded glyphs, with a reply in the same medium."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

from .stream_assisted_words import Generated, Trace
from .stream_atlas import normalize, luminance, Reader
from .stream_book_camera import Plate
from .stream_consult import visual, look
from .stream_dialogue_binding import exchange, display
from .stream_dialogue_camera import Camera
from .stream_dialogue_language import TextPartner
from .stream_dialogue_writer import Dialogue, VARIANTS
from .stream_engine import HERE
from .stream_exchange import loads, dumps
from .stream_folio import Folio
from .stream_foreign_decode import Request, Decoder
from .stream_foreign_words import output, FIRST, CONTEXT
from .stream_local_words import Realization
from .stream_mixed_writer import Step, Offset, plate_source, OPTICS
from .stream_partner import Partner
from .stream_routed_writer import STEM, PRIOR, NATIVE
from .stream_shelf import file_hash
from .stream_tape import Joint
from .stream_unified import Model
from .stream_visual_match import InkStem

DIRECTORY = Path("evidence/stream-v1/glyph-dialogue")
PARAMETERS = Path(".local/stream-v1/glyph-dialogue")
BASE = Path("evidence/stream-v1/assistant/model.json")
EYE = "637237c9f06a8c0780805aa878c46d5c6645ae91b5432c29755426a02f948280"


def number(module):
    if any(p.requires_grad for p in module.parameters()):
        raise ValueError("Use frozen inference weights")
    return sum(p.numel() for p in module.parameters())


def release(arm, expected, root=HERE):
    if arm not in VARIANTS:
        raise ValueError("Unknown dialogue adapter")
    root = Path(root)
    manifest = root / DIRECTORY / (arm + ".json")
    weights = root / PARAMETERS / (arm + ".safetensors")
    if not expected or file_hash(manifest) != expected:
        raise ValueError("Use the SHA-256 of the training receipt")
    data = json.loads(manifest.read_bytes())
    if (
        data["mode"] != arm
        or file_hash(weights) != data["weights"]
        or weights.stat().st_size != data["bytes"]
    ):
        raise ValueError("Incomplete dialogue release")
    for path, sha in data["bindings"].items():
        if path.startswith("radial/") and file_hash(root / path) != sha:
            raise ValueError("Changed runtime at " + path)
    return data, weights


class NumericTrace(Trace):
    """Numbered output is textual. It never observes the direct picture channel."""

    def observe(self, t, keys, scores, picked, logp):
        if t != len(self.steps) or picked.numel() != 1 or scores.gate is not None:
            raise ValueError("Unexpected number decoder")
        self.steps.append(Step(t, int(picked.item()), float(logp.item()), 0.0, (), ()))


@dataclass(frozen=True)
class Answer(Generated):
    arm: str
    route: str
    visit: object | None
    article: Folio | None

    def receipt(self, *, full=False):
        r = super().receipt(full=full)
        r["generator"] = (
            "Qwen3-VL-2B-Instruct · text"
            if self.route == "chat"
            else "EquiSymbol · " + self.arm + " · Qwen3-VL-2B-Instruct"
        )
        r.update(
            mode=self.arm,
            route=self.route,
            valid_utf8=self.result.valid_utf8,
            addresses=self.result.addresses,
            record=self.article.fingerprint if self.article is not None else None,
        )
        if self.visit is not None:
            r.update(
                key=self.visit.head,
                found=self.visit.page is not None,
                lookup=self.visit.call.result.receipt() if full else self.visit.call.result.text,
            )
        return r


class Room:
    """An explicit source takes precedence over consulting the optional library.

    An unrecognized source letter remains visible to the model. A whole
    pictured document is never replaced by OCR text or a retrieved article.
    """

    @classmethod
    def attach(cls, agent, arm, expected, *, root=HERE, device="cuda"):
        root = Path(root)
        meta, path = release(arm, expected, root)
        with agent.guard:
            if agent.partner is None:
                loader = TextPartner if arm == "small" else Partner
                agent.partner = loader.load(agent.model.tiles, device=device, destination=agent.channel)
            p = agent.partner
            if p.basis != "direct":
                raise ValueError("Expected the verified frozen backbone")
            if arm != "small" and not p.visual_parameters:
                raise ValueError("Full model needs the original visual encoder")
            txt = p.net.model.language_model
            tower = None if arm == "small" else p.net.model.visual
            reader = Reader.load(root / OPTICS, expected=EYE, device=p.device)
            stem = InkStem.load(root / PRIOR / "brush.safetensors", STEM, p.device)
            a = Dialogue(txt.config, arm)
            a.load_state_dict(load_file(str(path)), strict=True)
            a.requires_grad_(False).eval().to(p.device)
            sizes = dict(
                atlas=number(reader.model),
                stem=number(stem),
                language=number(txt),
                vision=number(tower) if tower is not None else 0,
                adapter=number(a),
            )
            if (
                any(sizes[k] != meta["encoder"][k] for k in ("atlas", "stem", "language"))
                or meta["adapter"] != sizes["adapter"]
                or meta["total"] != sum(sizes.values())
            ):
                raise ValueError("Changed deployment count")
            return cls(agent, Camera(reader, stem, tower), Decoder(txt, a), arm, sizes)

    @classmethod
    def load(cls, arm, expected, *, root=HERE, device="cuda", consult=True, books=False):
        # The native assistant remains on CPU. Its camera supplies the
        # detected rectangles. Its language transformer never runs here.
        agent, _ = Model.load(
            BASE, root=root, expected=NATIVE, device="cpu", with_shelf=consult, books=books
        )
        try:
            return cls.attach(agent, arm, expected, root=root, device=device)
        except BaseException:
            agent.close()
            raise

    def __init__(self, agent, camera, decoder, arm, sizes):
        self.agent = agent
        self.camera = camera
        self.decoder = decoder
        self.arm = arm
        self.sizes = sizes
        self.joint = agent.joint
        self.channel = Joint(agent.partner.channel.alphabet)

    @torch.inference_mode()
    def render(
        self,
        document,
        question=None,
        *,
        history=(),
        limit=256,
        hide=False,
        edit=None,
        notify=None,
        visit=None,
    ):
        """Accept a picture tape directly, even if no cell has a known spelling."""
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
            raise ValueError("Use 1 to 512 steps")
        numbered = self.arm == "handles"
        if numbered and edit:
            raise ValueError("No continuous address field on the number control")
        with self.agent.guard:
            envelope, b = exchange(
                self.joint, self.channel, document, question, history=history, handles=numbered
            )
            cells = envelope.images
            raw = np.stack([normalize(luminance(g)) for g in cells.cells])
            vector = self.camera(torch.from_numpy(raw).to(self.decoder.device))
            source = Request.batch([b], vector, self.decoder.device)
            trace = (NumericTrace if numbered else Trace)(self.channel, cells, notify)
            (actions,) = self.decoder.generate(
                source,
                limit=min(limit, CONTEXT - len(b.prompt) + 1),
                hide=hide,
                field=True,
                observe=trace.observe,
                edit=edit,
                wire=trace.echo,
            )
            if actions != tuple(s.action for s in trace.steps):
                raise ValueError("Mismatched action trace")
            result = output(self.channel, self.joint, cells, actions, handles=numbered)
            if result.valid_utf8 and not numbered and result.raw != result.projection:
                raise RuntimeError("Literal answer and displayed answer diverged")
            pos = tuple(j for j, k in enumerate(b.prompt) if k >= FIRST)
            return Answer(
                result,
                cells,
                b.prompt,
                pos,
                tuple(trace.steps),
                envelope.inputs,
                tuple(map(bool, raw.max((1, 2)))),
                hide,
                edit is not None,
                self.arm,
                "library" if visit else "supplied",
                visit,
                document if isinstance(document, Folio) else None,
            )

    @torch.inference_mode()
    def chat(self, question, history, limit, visit=None):
        """Ungrounded, plain text branch. A bare textual marker draws nothing."""
        p = self.agent.partner
        call = p.generate(p.make((question,), history=history), steps=limit)
        s = call.result
        opened, stamp = self.joint.transfer(s.visible)
        result = Realization(opened.cells, tuple(s.actions), (), s.valid_utf8, s.stop, s.text, stamp)
        return Answer(
            result,
            Folio(()),
            call.request.ids,
            (),
            (),
            tuple(call.request.traces),
            (),
            False,
            False,
            self.arm,
            "chat",
            visit,
            None,
        )

    @torch.inference_mode()
    def answer(self, q, *, override=None, limit=256, hide=False, edit=None, notify=None, can_read=True):
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 512:
            raise ValueError("Use 1 to 512 steps")
        with self.agent.guard:
            source = q.seen.folio if override is None else override
            if isinstance(q.seen, Plate):
                source = plate_source(q.seen, self.joint.alphabet.spelling, override)
            question = None if q.question is None else q.question.folio
            controls = dict(edit=edit, limit=limit, hide=hide, notify=notify, history=q.history)
            if not isinstance(source, Folio):
                raise ValueError("Use a complete visible source")
            # Respect physical bytes over suggested text, including for
            # imported tapes, manually edited cells and photographed pages.
            source = self.joint.transfer(source)[0].cells
            if question is not None:
                question = self.joint.transfer(question)[0].cells
            if any(g.text is None for f in (source, question) if f for g in f.cells):
                return self.render(source, question, **controls)
            visit = None
            words = source.project()
            if question is not None:
                words += "\n\n" + question.project()
            elif can_read and self.agent.model.shelf is not None:
                view = visual(self.agent.model, self.agent.see(words), show_slots=False)
                visit = look(self.agent.partner, view, q, self.agent.model.shelf)
                if visit.page is not None:
                    shown = display(self.joint, self.agent.model.shelf, visit.page)
                    return self.render(shown.surface, source, visit=visit, **controls)
            if edit or hide:
                raise ValueError("This reply has no source picture positions")
            return self.chat(words, q.history, limit, visit)

    def __call__(self, source, question=None, *, history=(), **kwargs):
        return self.answer(self.agent.see(source, question, history=history), **kwargs)


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question", nargs="?")
    p.add_argument("--source", type=Path, help="Image or .eqg packet")
    p.add_argument("--arm", choices=VARIANTS, default="small")
    p.add_argument("--sha", required=True, help="Expected training receipt digest")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--no-library", action="store_true")
    p.add_argument("--books", action="store_true")
    p.add_argument("--occurrence", type=int)
    p.add_argument("--nats", type=float, default=0.0)
    p.add_argument("--step", type=int)
    args = p.parse_args()
    if not (args.question or args.source):
        p.error("Give a request or a document")
    mark = time.perf_counter()
    room = Room.load(
        args.arm, args.sha, device=args.device, consult=not args.no_library, books=args.books
    )
    try:
        source = args.question
        ask = None
        if args.source:
            raw = args.source.read_bytes()
            source = loads(raw, room.joint) if args.source.suffix.lower() == ".eqg" else raw
            ask = args.question
        edit = Offset(args.occurrence, args.nats, args.step) if args.occurrence is not None else None
        start = time.perf_counter()
        q = room.agent.see(source, ask)
        reply = room.answer(q, edit=edit, limit=args.limit)
        reply.write(args.out, room.joint)

        def save(name, cells):
            (args.out / name).write_bytes(dumps(room.joint.encode(cells)))

        save("source.eqg", q.seen.folio)
        if reply.article is not None:
            save("article.eqg", reply.article)
        print(
            json.dumps(
                dict(
                    route=reply.route,
                    reading=reply.projection,
                    stop=reply.result.stop,
                    drawings=len(reply.result.addresses),
                    parameters=room.sizes,
                    setup=start - mark,
                    seconds=time.perf_counter() - start,
                    folder=str(args.out),
                ),
                ensure_ascii=False,
            )
        )
    finally:
        room.agent.close()


if __name__ == "__main__":
    cli()
