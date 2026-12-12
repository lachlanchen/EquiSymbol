"""Read from an illustrated reference using one backbone and a shared editorial update.

The user can open the evidence stream separately. Only direct source
occurrences can become original drawings. An emitted sequence is never
filled in by the host application.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from io import BytesIO
import json
from pathlib import Path

from PIL import Image
import torch
from safetensors.torch import load_file
from .stream_codec import END, V
from .stream_edition import entry, portfolio, bind_plain, bind_page
from .stream_folio import Folio, Glyph
from .stream_illustrate import Edition
from .stream_interleaved import Adapter
from .stream_local_words import Line, Realization, prepare, realize
from .stream_mix_decode import Prompt
from .stream_mixed_writer import (
    HERE,
    ADAPTER,
    OPTICS,
    Step,
    Replay,
    checked_weights,
    file_hash,
    Reader,
    measure,
)

STUDY = "evidence/stream-v1/illustrated"
ARMS = ("ordinary", "pointer")
TITLES = 96
ANSWERS = 256


def words(joint, s):
    if not isinstance(s, str):
        raise TypeError("Expected the visible reading")
    f = joint.alphabet.spelling.render(s.encode())
    reopened, receipt = joint.transfer(f)
    if reopened.cells.project() != s:
        raise ValueError("Lossy spelling")
    return s, receipt


def camera_pieces(q):
    if q.history:
        raise ValueError("Use one request at a time for the illustrated reader")
    if not q.query.view.text.strip():
        raise ValueError("Empty question")
    return q.query.view.text, None if q.question is None else q.seen.view.text


def image(shelf, item):
    with Image.open(BytesIO(shelf.picture(item))) as im:
        return Glyph.from_image(im)


@dataclass(frozen=True)
class Turn:
    result: Realization
    prompt: tuple[int, ...]
    steps: tuple[Step, ...]
    inputs: tuple[dict, ...]
    bank: Folio
    positions: tuple[int, ...]
    source: Folio | None

    def trace(self, full=False):
        return dict(
            reply=self.result.receipt(),
            raw=self.result.raw,
            source=self.source.fingerprint if self.source is not None else None,
            input_actions=self.prompt,
            ink=self.bank.fingerprint,
            positions=self.positions,
            steps=[asdict(s) for s in self.steps] if full else None,
        )


@dataclass(frozen=True)
class Consultation:
    title: Turn
    literal: str | None
    page: object | None


@dataclass(frozen=True)
class Response:
    arm: str
    visit: Consultation
    answer: Turn
    items: tuple
    edited: bool

    @property
    def visual(self):
        return self.answer.result.visual

    @property
    def projection(self):
        return self.answer.result.projection

    def trace(self, full=False):
        p = self.visit.page
        return dict(
            method=self.arm,
            edited=self.edited,
            call=self.visit.title.trace(full),
            head=self.visit.literal,
            found=p is not None,
            key=p.head if p else None,
            sections=p.citations() if p else [],
            illustrations=[
                dict(
                    stage=v["stage"],
                    sha=v["sha"],
                    source=v["source"],
                    image=g.digest,
                    width=g.width,
                    height=g.height,
                )
                for v, position in zip(self.items, self.answer.positions, strict=True)
                for g in (self.answer.bank.cells[self.answer.prompt[position] - V],)
            ],
            answer=self.answer.trace(full),
        )


class Track(Replay):
    def observe(self, t, keys, scores, picked, logp):
        if scores.field is not None:
            return super().observe(t, keys, scores, picked, logp)
        if scores.gate is not None or t != len(self.state) or picked.numel() != 1 or picked.item() > END:
            raise ValueError("Unexpected control or anonymous position in a plain reply")
        self.state.append(Step(t, int(picked.item()), float(logp.item()), 0.0, (), ()))


class Illustrator:
    def __init__(self, agent, module, reader, arm):
        if agent.model.shelf is None:
            raise ValueError("Install the indexed training library")
        self.agent = agent
        self.joint = agent.joint
        self.network = agent.model.language
        self.table = self.network.dic().detach()
        self.device = self.table.device
        self.module = module.eval().requires_grad_(False)
        self.reader = reader
        self.arm = arm

    @classmethod
    def attach(cls, agent, card, expected, *, arm=None, root=HERE):
        root = Path(root).resolve()

        def read(file, digest):
            path = root / file
            if not digest or file_hash(path) != digest:
                raise ValueError(f"Changed editorial release at {file}")
            return json.loads(path.read_bytes())

        pick = read(STUDY + "/choice.json", expected)
        if arm is None:
            arm = pick["choice"]
        if arm not in ARMS:
            raise ValueError("Unknown comparison")
        summary = read(STUDY + "/" + arm + ".json", pick["arms"][arm])
        if (
            summary["arm"] != arm
            or summary["data"] != pick["data"]
            or summary["loss"] != pick["loss"][arm]
            or arm == pick["choice"]
            and summary["weights"] != pick["selected"]
        ):
            raise ValueError("Wrong selected state")
        net = agent.model.language
        device = next(net.parameters()).device
        base = card["language"]["file"]
        if (
            agent.mode != "dialogue"
            or agent.basis != "direct"
            or card["bindings"][base] != summary["parent"]["weights"]
        ):
            raise ValueError("Use the full precision compact assistant")
        with agent.guard:
            checked_weights(net, root / base, summary["parent"]["weights"])
            old = read(ADAPTER, summary["arts"])
            reader = Reader.load(root / OPTICS, expected=old["descriptors"]["manifest"], device=device)
            path = (root / summary["file"]).resolve()
            if not path.is_relative_to(root) or file_hash(path) != summary["weights"]:
                raise ValueError("Missing trained editor weights")
            a = Edition(net.cfg, Adapter(net.cfg, old["drawing_dim"]), copy=arm == "pointer")
            if a.learned != summary["n"]:
                raise ValueError("Changed number of weights")
            a.load_state_dict(load_file(str(path)), strict=True)
            return cls(agent, a.to(device), reader, arm)

    def generate(self, bound, bank, length, inputs, source, *, edit=None, notify=None):
        if len(bound.prompt) + length - 1 > self.network.cfg.context:
            raise ValueError("The complete question, page and response budget exceed the context")
        if not bank and edit is not None:
            raise ValueError("There are no picture positions to edit here")
        z = None
        if bank:
            z, _ = measure(self.reader.model, bank, self.reader.views)
        prompt = Prompt.from_bound([bound], self.device, z)
        out = Track(self.joint, bank, notify)
        d = self.module.decoder(self.network, self.table, prompt)
        (actions,) = d.generate(
            prompt, limit=length, field=True, wire=out.echo, observe=out.observe, edit=edit
        )
        if actions != tuple(s.action for s in out.state):
            raise ArithmeticError("Inconsistent actions")
        result = realize(self.joint, bank, actions)
        return Turn(result, bound.prompt, tuple(out.state), inputs, bank, bound.positions, source)

    @torch.inference_mode()
    def consult(self, q):
        """One literal title, generated even for an apparently unambiguous query."""
        with self.agent.guard:
            question, subject = camera_pieces(q)
            ask, check = words(self.joint, question)
            inputs = [check]
            if subject is not None:
                subject, check = words(self.joint, subject)
                inputs.append(check)
            b = bind_plain(self.joint.alphabet.encode, ask, subject, title=True)
            call = self.generate(b, Folio(()), TITLES, tuple(inputs), None)
            result = call.result
            accepted = result.raw if result.stop == "eos" and result.valid_utf8 else None
            page = self.agent.model.shelf.lookup(accepted) if accepted is not None else None
            return Consultation(call, accepted, page)

    @torch.inference_mode()
    def write(self, q, visit, *, moved=False, edit=None, notify=None):
        """Use the returned evidence. The two control knobs never change the title."""
        with self.agent.guard:
            question, _ = camera_pieces(q)
            p = visit.page
            items = portfolio(p) if p else ()
            if moved:
                items = items[1:] + items[:1]
            cells = Folio(tuple(image(self.agent.model.shelf, x) for x in items))
            material = entry(p, items)
            page = material.render(self.joint.alphabet.spelling, lambda i: cells.cells[i])
            if items:
                e = prepare(self.joint, page, question)
                # Identical ink at distinct positions has one local spelling.
                aliases = {}
                slots = [
                    aliases.setdefault((g.width, g.height, g.rgba), len(aliases)) for g in cells.cells
                ]
                material = Line(tuple(x if isinstance(x, str) else slots[x] for x in material.pieces))
                for i, g in enumerate(cells.cells):
                    if slots[i] >= len(e.images) or e.images.cells[slots[i]].digest != g.digest:
                        raise ValueError("A drawing is no longer preserved as open ink")
                cells = e.images
                bound = e.bind(self.joint)
                inputs = e.inputs
            else:
                plain, receipt = self.joint.transfer(page)
                ask, other = words(self.joint, question)
                bound = bind_page(self.joint.alphabet.encode, ask, Line((plain.cells.project(),)))
                inputs = (receipt, other)
            if bound != bind_page(self.joint.alphabet.encode, question, material):
                raise ValueError("Input differs after readback")
            answer = self.generate(bound, cells, ANSWERS, inputs, page, edit=edit, notify=notify)
            return Response(self.arm, visit, answer, items, edit is not None)

    def answer(self, q, *, edit=None, notify=None):
        with self.agent.guard:
            return self.write(q, self.consult(q), edit=edit, notify=notify)
