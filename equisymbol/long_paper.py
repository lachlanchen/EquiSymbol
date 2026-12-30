"""One global visual index with bounded retention of rasterized pages.

The print volume owns immutable PDF bytes. The reader retains the proposed
glyphs and alignment for every region, then restores only requested pages.
A byte check on each requested crop detects renderer or location drift.
"""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass, replace
from hashlib import sha256

from PIL import Image
from . import article, paper_reader as p, printed_paper
from .document_eye import library

PAGES = 256
MARKS = 1_048_576
FIELDS = 12288
PIXELS = 800_000_000
ROWS = 131072
STEP = 32


def limits(first, last, total):
    if last is None:
        last = total
    if (
        not isinstance(first, int)
        or isinstance(first, bool)
        or not isinstance(last, int)
        or isinstance(last, bool)
        or not 1 <= first <= last <= total
        or last - first >= PAGES
    ):
        raise ValueError(f"Choose up to {PAGES} pages, from 1 through {total}")
    return first, last


class Archive:
    def __init__(self, data):
        self.data = data
        self.pages = OrderedDict()
        self.sizes = {}
        self.thumbs = {}
        self.loads = 0

    def __setitem__(self, page, frame):
        size, thumb = frame
        if page in self.sizes:
            raise ArithmeticError("Page repeated")
        self.sizes[page] = size
        self.thumbs[page] = sha256(thumb.tobytes()).digest()

    def frame(self, page):
        if page not in self.sizes:
            raise KeyError(page)
        if page not in self.pages:
            with library.pdf(self.data) as handle:
                picture = library.render(handle, page - 1)
            if picture.size != self.sizes[page]:
                raise ArithmeticError("Raster dimensions changed")
            picture.info.clear()
            self.loads += 1
            if len(self.pages) >= 5:
                self.pages.popitem(last=False)
            self.pages[page] = picture
        self.pages.move_to_end(page)
        return self.pages[page]

    def __getitem__(self, page):
        pic = self.frame(page).copy()
        pic.thumbnail((860, 1050), Image.Resampling.LANCZOS)
        if sha256(pic.tobytes()).digest() != self.thumbs[page]:
            raise ArithmeticError("Page image changed")
        return self.sizes[page], pic


@dataclass(frozen=True, slots=True)
class Observation:
    visual: object
    cuts: object
    archive: Archive
    addr: p.Address
    digest: bytes

    @property
    def original(self):
        restored = self.archive.frame(self.addr.page).crop(self.addr.rectangle)
        if sha256(restored.tobytes()).digest() != self.digest:
            raise ArithmeticError("Restored page differs from the observation")
        return restored


def panels(raw, first, last, meta, views):
    serial = 0
    pixels = 0
    for begin in range(first, last + 1, STEP):
        stop = min(last, begin + STEP - 1)
        for addr, pic in p._panels(raw, begin, stop, meta, views):
            if serial >= FIELDS:
                raise ValueError("Too many paragraphs. Choose a smaller range.")
            yield replace(addr, field=serial), pic
            serial += 1
        pixels += sum(
            views.sizes[k][0] * views.sizes[k][1] for k in range(begin, stop + 1)
        )
        if pixels > PIXELS:
            raise ValueError("Too many pixels. Choose a smaller range.")


class LongPaper(printed_paper.Paper):
    def __init__(self, reader, data, first=1, last=None):
        raw = library.source(data)
        with library.pdf(raw) as doc:
            first, last = limits(first, last, len(doc))
        self.views = Archive(raw)
        self.engine = reader
        self.errors = {}
        self.addresses = []
        meta = self.meta = dict(
            channel="pdf",
            sheets=[],
            optics=dict(weights=reader.lines.release, scheme="lines"),
        )
        readings = []
        batch = []
        total = area = rows = 0

        def process():
            nonlocal total, rows
            for (addr, source), result in zip(
                batch, reader.lines.read(x for _, x in batch), strict=True
            ):
                self.addresses.append(addr)
                rows += len(result.lines)
                if rows > ROWS:
                    raise ValueError("Choose fewer pages")
                if result.reason:
                    self.errors[addr.field] = result.reason
                    readings.append(None)
                    continue
                x = result.reading
                if x.original is not source:
                    raise ArithmeticError("Observation changed")
                total += len(x.visual)
                if total > MARKS:
                    raise ValueError("Too many glyphs. Choose a smaller range.")
                readings.append(
                    Observation(
                        x.visual,
                        x.cuts,
                        self.views,
                        addr,
                        sha256(source.tobytes()).digest(),
                    )
                )
            batch.clear()

        for addr, image in panels(raw, first, last, meta, self.views):
            if batch and (
                area + image.width * image.height > 4000000 or len(batch) >= 64
            ):
                process()
                area = 0
            batch.append((addr, image))
            area += image.width * image.height
        if batch:
            process()
        if len(self.errors) == len(readings):
            raise ValueError("No readable paragraphs")
        if len(meta["sheets"]) != last - first + 1:
            raise ArithmeticError("Lost page")
        meta.update(
            fields=len(readings),
            segments=len(readings),
            lost=len(self.errors),
            marks=total,
            lines=rows,
        )
        self.index = article.Document(range(len(readings)), readings)


def open_volume(reader, raw, first=1, last=None, *, always=False):
    if isinstance(raw, bytes) and raw.startswith(b"%PDF-"):
        with library.pdf(library.source(raw)) as doc:
            first, last = limits(first, last, len(doc))
        if always or last - first >= STEP:
            return LongPaper(reader, raw, first, last)
    return reader.open(raw, first=first, last=last)
