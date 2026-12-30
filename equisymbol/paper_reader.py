"""Local visual search over one article.

The source is split once without a question. Match compares the resulting
shape sequences and ranks distinct fields. Root may quote one original block.
Unicode and vocabulary labels are conveniences at the boundaries only.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio

from . import article, page_paragraphs
from .document_eye import library, pages
from .visible_reply import Carrier

MATCH = "d5a9ac23cfa0fcb4477454ff6064d9cf948085afab000a8cb89983c29e5b0671"
ROOT = "6fb94499dea0ce542282d7e88202a8c0968f8b2077e29da9ba696fa3ddf414a3"
MAGIC = b"eqglyph\x01"
MAX_FIELDS = 3072
MAX_MARKS = 262144
MAX_PAGES = 64
MAX_PIXELS = 142_000_000


@dataclass(frozen=True, slots=True)
class Address:
    field: int
    offset: int = 0
    page: int | None = None
    rectangle: tuple[int, int, int, int] | None = None
    column: int | None = None
    lines: int | None = None


@dataclass(frozen=True)
class Search:
    paper: Paper
    question: article.Reading
    ranked: tuple
    method: str

    def ask(self, rank=1):
        if (
            isinstance(rank, bool)
            or not isinstance(rank, int)
            or not 1 <= rank <= len(self.ranked)
        ):
            raise ValueError("Choose a displayed passage")
        hit = self.ranked[rank - 1]
        source = self.paper.index.sources[hit.location]
        step = self.paper.index.read(self.paper.engine.camera, hit, self.question)
        origin = step.observation.original
        if (
            len(origin) != len(source.visual)
            or step.question != len(self.question.visual)
            or origin.stream(0, len(origin), proposed=True).strip_labels()
            != source.visual
            or source.cuts is not None
            and (
                not np.array_equal(origin.boxes, source.cuts[:, :4])
                or not np.array_equal(origin.choices, source.cuts[:, 4])
            )
        ):
            raise ArithmeticError("The answer does not belong to this view")
        return step

    def summary(self, count=5):
        return [
            dict(
                **asdict(self.paper.addresses[hit.location]),
                segment=hit.location,
                score=hit.score,
            )
            for hit in self.ranked[:count]
        ]


def _same_line(value):
    return "".join(" " if ch.isspace() else ch for ch in value)


def as_print(value):
    if isinstance(value, (list, tuple)):
        return Pieces.native(value).text
    if isinstance(value, bytes) and value.startswith(MAGIC):
        received = Carrier.receive(lexicon(), value)
        if received.corrections:
            raise ValueError("Damaged glyph packet")
        return received.ink
    return value


def _spans(text):
    start = 0
    while len(text) - start > 2048:
        at = text.rfind(" ", start, start + 2048)
        stop = at + 1 if at >= start else start + 2048
        yield start, text[start:stop]
        start = stop
    if start < len(text):
        yield start, text[start:]


def _text_fields(text):
    if len(text) > MAX_MARKS:
        raise ValueError("Split the article into shorter sections")
    for line, content in enumerate(text.splitlines()):
        if content.strip():
            for start, piece in _spans(_same_line(content)):
                if piece.strip():
                    yield Address(line, start), piece


def _glyph_fields(ink):
    if (
        not 1 <= len(ink) <= 8192
        or sum(g.width * g.height for g in ink.cells) > 32_000_000
    ):
        raise ValueError("Use at most 8192 source glyphs")
    for i in range(0, len(ink), 2048):
        yield Address(i // 2048, i), Folio(ink.cells[i : i + 2048]).strip_labels()


def _within(first, last, total):
    if last is None:
        last = total
    if not (
        isinstance(first, int)
        and not isinstance(first, bool)
        and isinstance(last, int)
        and not isinstance(last, bool)
        and 1 <= first <= last <= total
        and last - first < MAX_PAGES
    ):
        raise ValueError(
            f"Choose up to {MAX_PAGES} consecutive pages from 1 to {total}"
        )
    return range(first - 1, last)


def _images(value, first, last, meta) -> Iterator[tuple[int, Image.Image]]:
    if isinstance(value, bytes) and value.startswith(b"%PDF-"):
        data = library.source(value)
        with library.pdf(data) as src:
            meta["pages"] = len(src)
            indices = _within(first, last, len(src))
        # Do not hold the PDFium lock during optical processing.
        for i in indices:
            with library.pdf(data) as src:
                frame = library.render(src, i)
            yield i + 1, frame
    else:
        _within(first, last, 1)
        meta["pages"] = 1
        if not isinstance(value, (bytes, Image.Image)):
            raise ValueError(
                "Supply a page, UTF-8 text, a PDF, native IDs or an EQG strip"
            )
        yield 1, pages.photo(value)


def _panels(value, first, last, meta, views):
    pixels = 0
    field = 0
    for number, frame in _images(value, first, last, meta):
        pixels += frame.width * frame.height
        if pixels > MAX_PIXELS:
            raise ValueError("Use fewer or smaller pages")
        frame.info.clear()
        panels = page_paragraphs.locate(frame)
        # Distinguish an originally blank page from an unreadable region.
        meta["sheets"].append(
            dict(
                page=number, width=frame.width, height=frame.height, panels=len(panels)
            )
        )
        copy = frame.copy()
        copy.thumbnail((860, 1050), Image.Resampling.LANCZOS)
        views[number] = (frame.size, copy)
        for panel in panels:
            region = frame.crop(panel.box)
            addr = Address(
                field,
                page=number,
                rectangle=panel.box,
                column=panel.column,
                lines=panel.lines,
            )
            yield addr, region
            field += 1


class Paper:
    def __init__(self, engine, items, meta, views):
        self.engine = engine
        self.meta = meta
        self.views = views
        self.errors = {}
        self.addresses = []
        readings = []
        total = 0
        for i, (address, x) in enumerate(items):
            if i >= MAX_FIELDS:
                raise ValueError("Split the document into fewer blocks")
            self.addresses.append(address)
            try:
                record = article.capture(
                    x,
                    camera=engine.camera,
                    limit=4096 if isinstance(x, (bytes, Image.Image)) else 2048,
                )
            except ValueError as exc:
                self.errors[i] = str(exc)
                record = None
            if record is not None:
                total += len(record.visual)
                if total > MAX_MARKS:
                    raise ValueError("Choose a smaller range of pages")
            readings.append(record)
        meta.update(
            fields=len({v.field for v in self.addresses}),
            segments=len(readings),
            lost=len(self.errors),
            marks=total,
        )
        if len(readings) == len(self.errors):
            raise ValueError("No block on these pages was legible")
        self.index = article.Document([v.field for v in self.addresses], readings)

    def rank(self, query, *, method="match"):
        if method not in ("bm25", "match"):
            raise ValueError("Unknown ranking method")
        if not isinstance(query, article.Reading):
            raise TypeError("Expected a captured query")
        scores = article.classify(
            self.engine.model if method == "match" else None,
            *self.index.features(query),
        )
        order = self.index.choose(scores, k=len(self.addresses))
        return Search(self, query, order, method)

    def find(self, question, *, method="match"):
        return self.rank(self.engine.query(question), method=method)


class Reader:
    def __init__(self, camera, model):
        self.camera = camera
        self.model = model

    @classmethod
    def load(cls, *, device="cpu", graphs=False):
        from . import turn_reader

        data = turn_reader.DEFAULT.parent
        camera = turn_reader.Reader.load(
            sha256=ROOT,
            root=data / "marked-evidence/root",
            device=device,
            graphs=graphs,
        )
        return cls.shared(camera)

    @classmethod
    def shared(cls, camera):
        """Use with the same verified Root camera as the single passage reader."""
        from . import turn_reader

        if camera.mode != "words" or len(camera.words) != 8:
            raise ValueError("This release requires the Root reader")
        path = turn_reader.DEFAULT.parent / "scientific-reading/match.safetensors"
        return cls(camera, article.decode(path, MATCH, dual=False))

    def query(self, value):
        x = as_print(value)
        if isinstance(x, str):
            x = _same_line(x)
            if not x.strip():
                raise ValueError("Enter a question")
        elif isinstance(x, (bytes, Image.Image)):
            x = pages.photo(x)
        elif not isinstance(x, Folio):
            raise ValueError("Use a short printed question")
        return article.capture(x, camera=self.camera, limit=256)

    def open(self, source, *, first=1, last=None):
        """Use the same inferred reading order for every question. Page numbers start at one."""
        if isinstance(source, Path):
            source = load_file(source)
        source = as_print(source)
        meta = dict(sheets=[])
        views = {}
        if isinstance(source, (str, Folio)):
            _within(first, last, 1)
            meta["channel"] = "text" if isinstance(source, str) else "glyphs"
            items = (
                _text_fields(source)
                if isinstance(source, str)
                else _glyph_fields(source)
            )
        else:
            meta["channel"] = (
                "pdf"
                if isinstance(source, bytes) and source.startswith(b"%PDF-")
                else "image"
            )
            items = _panels(source, first, last, meta, views)
        return Paper(self, items, meta, views)

    def fields(self, values):
        """Open an ordered iterable of pre-separated (parent-number, offset, region) triples."""
        return Paper(
            self,
            ((Address(i, start), as_print(v)) for i, start, v in values),
            dict(channel="regions", sheets=[]),
            {},
        )


def load_file(source):
    """File reader shared by the command and the offline audit."""
    p = Path(source)
    ext = p.suffix.lower()
    maximum = {
        ".txt": MAX_MARKS * 4,
        ".md": MAX_MARKS * 4,
        ".pdf": library.PDF_MAX,
    }.get(ext, pages.MAX_FILE)
    if not p.is_file() or not 0 < p.stat().st_size <= maximum:
        raise ValueError("Use a regular file within the specified limits")
    with p.open("rb") as handle:
        data = handle.read(maximum + 1)
    if len(data) > maximum:
        raise ValueError("Input file changed")
    if ext in (".txt", ".md"):
        return data.decode("utf-8-sig")
    return data
