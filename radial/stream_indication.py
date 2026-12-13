"""A visual alternative to spelling out a title, sharing the original answering model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import json
from .stream_folio import Folio
from .stream_spot import Locator, Span
from .stream_illustrated_writer import Illustrator, Consultation, HERE, file_hash

STUDY = "stream-v1/illustrated/address"


@dataclass(frozen=True)
class Selected:
    visual: Folio


@dataclass(frozen=True)
class Point:
    span: Span
    text: str | None
    carrier: dict
    mode: str
    read_by: str

    @property
    def result(self):
        return Selected(self.span.chosen)

    def trace(self, full=False):
        return dict(
            representation=self.mode,
            selected=self.span.receipt(),
            reading=self.read_by,
            raw=self.text,
            carrier=self.carrier if full else None,
        )


def reading(joint, where, capture):
    decoded = [joint.known(g) for g in where.chosen.cells]
    if all(x is not None for x in decoded):
        return "".join(decoded), "alphabet"
    if where.begin == 0 and where.end == len(capture.folio):
        hint = capture.view.text
        label = "whole-image"
    elif len(capture.folio) == len(capture.view.text):
        hint = capture.view.text[where.begin : where.end]
        label = "aligned"
    else:
        hint = None
    return (hint, label) if hint and "\ufffc" not in hint else (None, "unread")


def locate(model, agent, q):
    if q.history:
        raise ValueError("Use one request for the reference reader")
    a = q.query
    b = q.seen if q.question is not None else None
    a.verify()
    if b is not None:
        b.verify()
    found = model.select(a.folio, b.folio if b is not None else None)
    cells, carrier = agent.joint.transfer(found.chosen)
    if cells.cells.fingerprint != found.chosen.fingerprint:
        raise ValueError("Selected ink changed")
    source = a if found.field == "question" else b
    text, path = reading(agent.joint, found, source)
    return Point(found, text, carrier, model.mode, path)


def restore(pin, *, root=HERE, mode=None, device="cpu"):
    folder = Path(root) / "evidence" / STUDY

    def checked(name, expected):
        file = folder / name
        if not expected or file_hash(file) != expected:
            raise ValueError("Changed release " + name)
        return json.loads(file.read_bytes())

    card = checked("choice.json", pin)
    mode = card["selected"] if mode is None else mode
    meta = checked(mode + ".json", card["fits"][mode])
    if meta["mode"] != mode or meta["data"] != card["data"] or meta["nats"] != card["loss"][mode]:
        raise ValueError("Incompatible visual title finder")
    blob = Path(root) / ".local" / STUDY / mode / ("epoch" + str(meta["selected"]) + ".safetensors")
    return Locator.load(blob, meta["weight"], mode, device)


class Reader:
    def __init__(self, author: Illustrator, model: Locator):
        self.author = author
        self.agent = author.agent
        self.locator = model
        self.arm = author.arm + "+" + model.mode

    def consult(self, q):
        with self.agent.guard:
            return consult(self.agent, self.locator, q)

    def write(self, q, visit, **kwargs):
        return replace(self.author.write(q, visit, **kwargs), arm=self.arm)

    def answer(self, q, **kwargs):
        with self.agent.guard:
            return self.write(q, self.consult(q), **kwargs)


def consult(agent, model, q):
    item = locate(model, agent, q)
    key = item.text
    doc = agent.model.shelf.lookup(key) if key else None
    return Consultation(item, key, doc)
