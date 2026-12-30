"""Read a question against all the pages in a visual field.

The index stores image keys. It never requires a transcription. Under a fixed
question each legal start is owned by exactly one field and one neural window.
"""

from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from PIL import Image
import torch

from radial.stream_folio import Folio, Glyph
from . import (
    article,
    paper_reader as old,
    turn_reader as reader,
    sweep_attention as math,
)
from .document_eye import pages

MODES = ("sweep", "uniform", "one", "three", "first", "match")


@dataclass(frozen=True, slots=True)
class Result:
    output: reader.Answer
    # This is the index in the original input including any unreadable pages.
    field: int | None
    action: math.Action
    windows: int
    mode: str


def plain(value):
    raw = old.as_print(value)
    return old._same_line(raw) if isinstance(raw, str) else raw


def capture(sensor, x, limit):
    if isinstance(x, article.Reading):
        result = x
    else:
        item = plain(x)
        if isinstance(item, (bytes, Image.Image)):
            if sensor is None:
                raise ValueError("A line camera is required for pictures")
            image = pages.photo(item)
            block = next(sensor.read([image]))
            if block.reason or not block.reading:
                raise ValueError(block.reason or "No readable page")
            result = block.reading
        elif isinstance(item, (str, Folio)):
            if isinstance(item, str) and not item.strip():
                raise ValueError("No visible marks")
            result = article.capture(item, limit=limit)
        else:
            raise ValueError("Expected text, a glyph stream, local IDs or a page image")
    if not 1 <= len(result.visual) <= limit:
        raise ValueError(f"Use one to {limit} marks")
    return result


class Reader:
    def __init__(self, base, sensor):
        self.body, self.sensor = base.camera, sensor
        self.relevance = base.model
        if self.body.mode != "words" or len(self.body.words) != math.WORDS:
            raise ValueError("Use the original Root reader")

    @classmethod
    def load(cls, *, sensor=None, shared=None, device="cpu", graphs=False):
        base = (
            old.Reader.load(device=device, graphs=graphs)
            if shared is None
            else old.Reader.shared(shared)
        )
        return cls(base, sensor)

    def open(self, inputs):
        if isinstance(inputs, (str, Folio, Image.Image, bytes)):
            raise TypeError("Supply an ordered sequence of fields")
        records = []
        reasons = {}
        total = 0
        with self.body.lock:
            for k, value in enumerate(inputs):
                if k >= math.PAGES:
                    raise ValueError("Too many fields")
                try:
                    r = capture(self.sensor, value, 4096)
                except ValueError as exc:
                    reasons[k] = str(exc)
                    r = None
                records.append(r)
                if r is not None:
                    total += len(r.visual)
                    if total > math.MARKS:
                        raise ValueError("Too many page marks")
        return Volume(self, records, reasons)


class Volume:
    def __init__(self, reader, records: Sequence, reasons=None):
        self.reader = reader
        if not 1 <= len(records) <= math.PAGES:
            raise ValueError("Invalid field count")
        self.missing = dict(reasons or {})
        self.fields = tuple(i for i, r in enumerate(records) if r is not None)
        if not self.fields:
            raise ValueError("No legible fields")
        self.pages = tuple(records[i] for i in self.fields)
        self.counts = tuple(len(r.visual) for r in self.pages)
        if (
            min(self.counts) < 1
            or max(self.counts) > 4096
            or sum(self.counts) > math.MARKS
        ):
            raise ValueError("Invalid field sizes")
        self.reduced = tuple(math.physical(r.visual) for r in self.pages)
        self.index = None

    def match(self, q):
        # Compute this separate baseline only on request.
        with self.reader.body.lock:
            if self.index is None:
                self.index = article.Document(range(len(self.pages)), self.pages)
            return self.index.choose(
                article.classify(self.reader.relevance, *self.index.features(q)), 1
            )[0].location

    def inquiry(self, question):
        with self.reader.body.lock:
            q = capture(self.reader.sensor, question, math.QUESTION)
            focus = math.matching(math.physical(q.visual), self.reduced, self.counts)
            return Inquiry(self, q, focus)

    def ask(self, question, mode="sweep"):
        return self.inquiry(question).read(mode)


class Inquiry:
    def __init__(self, volume, query, focus):
        self.volume, self.query, self.focus = volume, query, focus
        self.readings = {}
        self.match_at = None

    @torch.inference_mode()
    def page(self, index):
        volume = self.volume
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or not 0 <= index < len(volume.fields)
        ):
            raise ValueError("No such page")
        engine = volume.reader.body
        with engine.lock:
            if index not in self.readings:
                bank = volume.pages[index].visual.strip_labels()
                field = reader.Page(engine.system, bank)
                if field.n != len(bank) or field.field.original != bank:
                    raise ArithmeticError("Visual stream changed")
                view = field.observe(self.query.visual.strip_labels())
                rows = tuple(
                    engine.system.attention.read(part, *args)
                    for part, args in view.fields()
                )
                value = math.summarize(view.windows, rows)
                if value.size != len(bank):
                    raise ArithmeticError("Missing ownership")
                self.readings[index] = value
            return self.readings[index]

    def selection(self, mode):
        if mode == "first":
            return [0]
        if mode == "match":
            if self.match_at is None:
                self.match_at = int(self.volume.match(self.query))
            return [self.match_at]
        if mode in ("one", "three"):
            return sorted(self.focus.ranked()[: 1 if mode == "one" else 3])
        if mode in ("uniform", "sweep"):
            return list(range(len(self.volume.pages)))
        raise ValueError("Unknown reading mode")

    def read(self, mode="sweep"):
        selected = self.selection(mode)
        if mode == "uniform":
            weights = self.volume.counts
        else:
            weights = self.focus.weights
        for i in selected:
            self.page(i)
        sheets = [self.readings.get(i) for i in range(len(weights))]
        decision = math.choose(sheets, weights, selected)
        returned, index = self._copy(decision)
        return Result(
            returned, index, decision, sum(sheets[i].windows for i in selected), mode
        )

    def _copy(self, decision):
        field = None
        boxes = None
        i, j, w = decision.start, decision.end, decision.word
        if w is not None:
            src = shown = self.volume.reader.body.words[w]
        else:
            page = self.volume.pages[decision.page]
            field = self.volume.fields[decision.page]
            if not 0 <= i < j <= len(page.visual):
                raise ArithmeticError("Quotation outside field")
            shown = Folio(page.visual.cells[i:j]).strip_labels()
            src = shown
            if page.cuts is not None:
                pic = page.original
                cuts = page.cuts[i:j, :4]
                a, b, x, y = cuts.T
                if len(cuts) != len(shown) or not np.all(
                    (a >= 0)
                    & (a < x)
                    & (x <= pic.width)
                    & (b >= 0)
                    & (b < y)
                    & (y <= pic.height)
                ):
                    raise ArithmeticError("Quotation outside picture")
                boxes = cuts.tolist()
                src = Folio(tuple(Glyph.from_image(pic.crop(rect)) for rect in boxes))
        output = reader.Answer(
            src, shown, w, i, j, boxes, decision.probability, decision.bank_mass
        )
        return output, field
