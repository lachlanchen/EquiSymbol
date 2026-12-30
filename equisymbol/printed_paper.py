"""An article reader with automatic strip extraction and reversible quotation."""

from __future__ import annotations
from dataclasses import replace
import math
from pathlib import Path

from PIL import Image
from radial.stream_folio import Folio, Glyph
from . import article, paper_reader as p
from .line_capture import Camera, MAX_ROWS
from .document_eye import pages


class Search(p.Search):
    def ask(self, rank=1):
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 1 <= rank <= len(self.ranked)
        ):
            raise ValueError("Choose a displayed passage")
        hit = self.ranked[rank - 1]
        field = self.paper.index.sources[hit.location]
        if (
            field is None
            or field.cuts is None
            or self.paper.addresses[hit.location].field != hit.field
        ):
            raise ValueError("No photographed region")
        step = self.paper.engine.camera.open(field.visual).ask(self.question.visual)
        result = step.output
        if (
            step.turns != 1
            or step.previous
            or step.combined != len(self.question.visual)
            or not math.isfinite(result.probability)
        ):
            raise ArithmeticError("Single-question contract changed")
        if result.word is not None:
            if result.boxes is not None:
                raise ArithmeticError("No quote for a learned reply")
            return step
        i, j = result.left, result.right
        if (
            not 0 <= i < j <= len(field.visual)
            or result.visible.strip_labels().cells != field.visual.cells[i:j]
        ):
            raise ArithmeticError("Quotation disagrees with its supporting glyphs")
        boxes = field.cuts[i:j, :4].tolist()
        raw = Folio(tuple(Glyph.from_image(field.original.crop(box)) for box in boxes))
        return replace(step, output=replace(result, source=raw, boxes=boxes))


class Paper(p.Paper):
    def __init__(self, engine, items, meta, views, trace):
        self.engine, self.meta, self.views = engine, meta, views
        meta["optics"] = {"weights": engine.lines.release, "scheme": "lines"}
        self.addresses = []
        self.errors = {}
        readings = []
        total = 0
        rows = 0
        batch = []
        area = 0

        def process():
            nonlocal total, rows
            for (addr, image), block in zip(
                batch, engine.lines.read(pic for _, pic in batch), strict=True
            ):
                i = len(readings)
                self.addresses.append(addr)
                rows += len(block.lines)
                if rows > MAX_ROWS:
                    raise ValueError("Choose fewer pages")
                if trace is not None:
                    trace(addr, block)
                if block.reason:
                    self.errors[i] = block.reason
                else:
                    total += len(block.reading.visual)
                    if total > p.MAX_MARKS:
                        raise ValueError("Choose a smaller range of pages")
                readings.append(block.reading)
            batch.clear()

        for i, (addr, image) in enumerate(items):
            if i >= p.MAX_FIELDS:
                raise ValueError("Split the document into fewer blocks")
            if batch and (
                area + image.width * image.height > 4000000 or len(batch) >= 64
            ):
                process()
                area = 0
            batch.append((addr, image))
            area += image.width * image.height
        if batch:
            process()
        meta.update(
            fields=len(self.addresses),
            segments=len(readings),
            lost=len(self.errors),
            marks=total,
            lines=rows,
        )
        if len(readings) == len(self.errors):
            raise ValueError("No block on these pages was legible")
        self.index = article.Document([a.field for a in self.addresses], readings)

    def rank(self, query, *, method="match"):
        base = super().rank(query, method=method)
        return Search(self, query, base.ranked, method)


class Reader(p.Reader):
    """Share a verified Root and Match with either original, printed or typed sources."""

    def __init__(self, base, lines):
        super().__init__(base.camera, base.model)
        self.lines = lines

    @classmethod
    def load(cls, path, sha, *, device="cpu", graphs=False):
        base = p.Reader.load(device=device, graphs=graphs)
        return cls(base, Camera.load(path, sha, device))

    @classmethod
    def shared(cls, camera, path, sha, *, device="cpu"):
        return cls(p.Reader.shared(camera), Camera.load(path, sha, device))

    def open(self, source, *, first=1, last=None, trace=None):
        if isinstance(source, Path):
            source = p.load_file(source)
        value = p.as_print(source)
        if isinstance(value, (str, Folio)):
            return super().open(value, first=first, last=last)
        channel = (
            "pdf"
            if isinstance(value, bytes) and value.startswith(b"%PDF-")
            else "image"
        )
        meta = dict(channel=channel, sheets=[])
        views = {}
        items = p._panels(value, first, last, meta, views)
        return Paper(self, items, meta, views, trace)

    def query(self, value):
        raw = p.as_print(value)
        if isinstance(raw, (Image.Image, bytes)):
            block = next(self.lines.read([pages.photo(raw)]))
            if block.reason or len(block.reading.visual) > 256:
                raise ValueError("Supply a short printed question")
            return block.reading
        return super().query(raw)
