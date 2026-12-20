"""A CPU reader for the visual history of a single pictured subject.

The entry name must come from an optical decision. Any recognised name may
open the book, including the wrong one. Retain the selected photograph and
the original output stream for inspection before attaching source labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
from safetensors.torch import load
import torch

from radial.ilm.tokens import lexicon
from .visible_reply import Carrier
from .visual_dialogue import ink, library, shape_names, visual_order as v, volume

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "evidence/stream-v1"
DATA = ROOT / ".local/stream-v1"


def checked(file, expected):
    raw = Path(file).read_bytes()
    if not expected or sha256(raw).hexdigest() != expected:
        raise ValueError("Different optical model file " + file.name)
    return raw


@dataclass(frozen=True)
class Reading:
    question: v.Question
    state: str
    table: volume.Table | None
    page: Image.Image | None
    boxes: tuple
    order: v.Sheet | None
    response: Carrier | None
    locations: tuple
    seconds: dict

    @property
    def accepted(self):
        return self.state == "opened"

    def record(self):
        return dict(
            photo=self.question.record(),
            state=self.state,
            seconds=self.seconds,
            page=ink.visual_hash(self.page) if self.page is not None else None,
            marks=[g.digest for g in self.response.ink.cells]
            if self.response is not None
            else None,
            packet=sha256(self.response.payload).hexdigest()
            if self.response is not None
            else None,
            rows=self.locations,
            stop="stop" if self.response is not None else self.state,
        )


def materialize(value):
    if isinstance(value, Carrier):
        value = value.ink
    if isinstance(value, Image.Image):
        return value
    return ink.snapshot(value)


def lookup(book, question):
    hit = question.point.title
    if hit is None:
        return None, "unreadable_title"
    return library.read_page(book, hit)


class Reader:
    def __init__(self, caption, question, alphabet, details):
        self.caption = caption
        self.question = question
        self.alphabet = alphabet
        self.details = details

    @classmethod
    def load(cls, fit, reports=REPORTS, data=DATA):
        info = json.loads(checked(reports / "illustrated-order/fit.json", fit))
        shape = json.loads(
            checked(reports / "visual-focus/alphabet.json", info["alphabet"])
        )
        raw = checked(data / "illustrated-order/order.safetensors", info["weights"])
        src = load(raw)
        nets = []
        names = set()
        for prefix, kls in (("page", v.Caption), ("read", v.Direction)):
            current = {
                k[len(prefix) + 1 :]: w
                for k, w in src.items()
                if k.startswith(prefix + ".")
            }
            net = kls()
            net.load_state_dict(current, strict=True)
            if sum(p.numel() for p in net.parameters()) != info["parameters"][
                prefix
            ] or not all(torch.isfinite(w).all() for w in current.values()):
                raise ValueError("Incorrect optical model")
            nets.append(net.requires_grad_(False).eval())
            names.update(prefix + "." + k for k in current)
        if names != set(src):
            raise ValueError("Unexpected parameters")
        p = data / "visual-focus/shapes.npz"
        checked(p, shape["shapes"])
        inventory = shape_names.Alphabet.load(p)
        details = dict(
            weights=info["weights"],
            parameters=info["parameters"],
            bytes=len(raw),
            shape_bytes=p.stat().st_size,
            forms=len(inventory.names),
            aliases=len(inventory.aliases),
            shapes=shape["shapes"],
        )
        return cls(*nets, inventory, details)

    def interpret(self, request):
        return v.examine(self.question, materialize(request), self.alphabet)

    def order(self, table, *, hide=False):
        page, boxes = table.render(labels=not hide)
        scored = v.read(self.caption, page, boxes)
        if scored.originals != tuple(row.ink.digest for row in table.rows):
            raise ArithmeticError("The photograph changed a source drawing")
        return page, boxes, scored

    def ask(self, book, request, *, explicit=False):
        start = perf_counter()
        decision = self.interpret(request)
        focus = perf_counter()
        if not explicit and decision.task == "other":
            table, status = None, "other"
        else:
            table, status = lookup(book, decision)
        opened = perf_counter()
        if table is None:
            page, boxes, scored, response, got = None, (), None, None, ()
        else:
            page, boxes, scored = self.order(table)
            response, got = scored.emit(table, decision.reverse)
            back = Carrier.receive(lexicon(), response.payload)
            if back.corrections or tuple(map(table.receive, back.ink.cells)) != got:
                raise ArithmeticError(
                    "Feedback disagrees with the transmitted originals"
                )
        end = perf_counter()
        seconds = dict(
            question=focus - start,
            book=opened - focus,
            order=end - opened,
            total=end - start,
        )
        return Reading(
            decision, status, table, page, boxes, scored, response, got, seconds
        )
