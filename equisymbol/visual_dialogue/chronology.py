"""Return a sequence of *original* source glyphs from a photographed instruction.

This operation shares a frozen visual reader and its existing title finder.
It consumes page captions to score physical rows. A credit line belongs to
the display layer and cannot affect either the decision or the emitted ink.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json

from safetensors.torch import load

import torch
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph
from equisymbol.visible_reply import Carrier

from . import intention as policy, session, spot_ink, visual_order, library, ink, volume

INDEX = volume.BASE / "evidence/stream-v1/illustrated-order/fit.json"
PREFIX = volume.BASE / ".local/stream-v1/illustrated-order/order.safetensors"
CAPTIONS = "8d1cb0f0dcb2b705cba4c84b52c8ce66fb12855557e58b481708dd1f07200778"


def checked(path, expected):
    raw = Path(path).read_bytes()
    if not expected or sha256(raw).hexdigest() != expected:
        raise ValueError("Unexpected " + Path(path).name)
    return raw


def restore():
    rec = json.loads(checked(INDEX, CAPTIONS))
    raw = load(checked(PREFIX, rec["weights"]))
    net = visual_order.Caption()
    net.load_state_dict(
        {key[5:]: a for key, a in raw.items() if key.startswith("page.")}, strict=True
    )
    if not all(torch.isfinite(z).all() for z in net.state_dict().values()):
        raise ValueError("Nonfinite caption reader")
    return net.eval().requires_grad_(False)


def compact(photo):
    return min(photo.size) >= 8 and all(
        a <= b for a, b in zip(photo.size, spot_ink.MAX_WH, strict=True)
    )


def prefix(model, photo):
    """Keep this view for a possible second look by the existing heading reader."""
    if min(photo.size) < 1:
        raise ValueError("Empty photograph")
    question = policy.printed(model.proc, photo)
    view = session.View(photo, question.planes[0], None, None)
    out = policy.states(model.trunk, [question])
    return view, out


def key(name):
    return name.text if name is not None and name.complete else None


def lookup(book, title):
    # Preserve the caller's edition for both prose and drawings.
    if title is None:
        return None, "no_title"
    return library.read_page(book, title)


@dataclass(frozen=True)
class Sequence:
    page: object
    boxes: tuple
    sheet: visual_order.Sheet
    packet: Carrier
    rows: tuple

    def trace(self):
        return dict(
            sheet=ink.visual_hash(self.page),
            rows=self.rows,
            stop="stop",
            payload=sha256(self.packet.payload).hexdigest(),
            marks=[x.digest for x in self.packet.ink.cells],
        )


def observe(reader, table, *, hide=False):
    page, boxes = table.render(labels=not hide)
    sheet = visual_order.read(reader, page, boxes)
    if sheet.originals != tuple(row.ink.digest for row in table.rows):
        raise ArithmeticError("Original drawing changed before writing")
    return page, boxes, sheet


def write(table, observation, reverse):
    page, boxes, sheet = observation
    packet, rows = sheet.emit(table, reverse)
    back = Carrier.receive(lexicon(), packet.payload)
    if (
        back.corrections
        or back.ink != packet.ink
        or tuple(map(table.receive, back.ink.cells)) != rows
    ):
        raise ArithmeticError("Changed response in feedback")
    for i, glyph in zip(rows, back.ink.cells, strict=True):
        if Glyph.from_image(page.crop(boxes[i - 1])) != glyph:
            raise ArithmeticError("Address does not correspond to the page")
    return Sequence(page, boxes, sheet, packet, rows)


@dataclass(frozen=True)
class Outcome:
    decision: policy.Decision
    state: str
    point: object | None = None
    title: object | None = None
    table: object | None = None
    result: Sequence | None = None


class Interpreter:
    """Use within an existing book service, without a second language model."""

    def __init__(self, books, head, caption):
        if head.training or caption.training:
            raise ValueError("Use inference weights only")
        self.books = books
        self.head = head
        self.caption = caption

    @torch.inference_mode()
    def ask(self, photo, *, explicit=False):
        model = self.books.model
        with model.lock:
            view, state = prefix(model, photo)
            choice = self.head.decide(state)[0]
            if choice.action == "ordinary" and not explicit:
                return Outcome(choice, "ordinary")
            if not compact(photo):
                return Outcome(choice, "heading_size")
            point, title = self.books.eye.first(view)
            table, status = lookup(self.books.parent.book, title)
            result = None
            if table is not None:
                result = write(table, observe(self.caption, table), choice.reverse)
            return Outcome(choice, status, point, title, table, result)
