"""A page index made from visible PDF proposals and the trained Match reader."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
from struct import pack

import numpy as np
from radial.stream_folio import Folio, Glyph
from . import (
    visible_pdf as probe,
    visual_terms as visual,
    paper_index as search,
    article,
)

MODEL = (
    Path(__file__).resolve().parents[1]
    / ".local/stream-v1/scientific-reading/match.safetensors"
)
WEIGHTS = "d5a9ac23cfa0fcb4477454ff6064d9cf948085afab000a8cb89983c29e5b0671"
SPAN = 640
STEP = 480
INSTRUCTION = "Give only the shortest answer to this question from the image, preserving its units and spelling. No explanation.\nQuestion: "


def load():
    return article.decode(MODEL, WEIGHTS, dual=False)


def windows(size):
    at = 0
    while at < size:
        yield at, min(at + SPAN, size)
        if at + SPAN >= size:
            return
        at += STEP


@lru_cache(maxsize=4096)
def _press(ch):
    try:
        return visual.paint(ch).cells[0]
    except (ValueError, KeyError, UnicodeError, OverflowError):
        return None


def alphabet(page):
    """Project names into the native font, keeping the physical unknowns."""
    current = iter(page.marks)
    cells = []
    for i, ch in enumerate(page.text):
        if ch.isspace():
            cells.append(_press(" "))
            continue
        mark = next(current)
        if mark.start != i or mark.end != i + 1:
            raise ValueError("Misaligned readings")
        cell = _press(ch) if mark.reading else None
        if cell is None:
            cell = Glyph.from_image(page.image.crop(mark.box))
        cells.append(cell)
    if next(current, None) is not None:
        raise ValueError("Missing mark")
    return Folio(tuple(cells))


def locations(page):
    h = sha256()
    for m in page.marks:
        h.update(pack("<8I", m.line, *m.box, m.start, m.end, m.changed))
    return h.hexdigest()


def measure(page):
    record = page.details()
    ink = alphabet(page)
    record.update(
        locations=locations(page), length=len(ink), projection=ink.fingerprint
    )
    entries = []
    for a, b in windows(len(ink)):
        section = Folio(ink.cells[a:b])
        entries.append((a, b, visual.measure(section)))
    record["windows"] = len(entries)
    return record, entries


def question(data):
    if not isinstance(data, (str, Folio)):
        from . import reading_switch as sw

        packet = sw.observe(data).marks
        if packet is None:
            raise ValueError("Use text or a glyph question")
        data = packet.ink
    if isinstance(data, str):
        data = visual.paint(data.replace("\n", " ").replace("\t", " "))
    if not 1 <= len(data) <= 256:
        raise ValueError("Supply 1 to 256 marks")
    return visual.measure(data.strip_labels())


def order(addresses, scores):
    """The first tied window on the first tied page takes precedence."""
    if len(addresses) != len(scores) or not np.isfinite(scores).all():
        raise ValueError("Unusable field scores")
    best = {}
    for i, ((page, a, b), z) in enumerate(zip(addresses, scores, strict=True)):
        if page not in best or z > best[page]["score"]:
            best[page] = dict(page=page, start=a, end=b, score=float(z), window=i)
    return sorted(best.values(), key=lambda x: (-x["score"], x["page"]))


@dataclass
class Index:
    source: str
    headers: list[dict]
    addresses: list
    table: object

    @classmethod
    def build(cls, raw, progress=None, *, limit=1024):
        import pymupdf as fitz

        if not isinstance(raw, bytes) or len(raw) > 64 << 20:
            raise ValueError("Provide the PDF as bytes, up to 64 MiB")
        with fitz.open(stream=raw, filetype="pdf") as doc:
            count = len(doc)
            if doc.needs_pass or not 1 <= count <= limit:
                raise ValueError("Choose a shorter, unlocked PDF")
        heads = []
        entries = []
        addresses = []
        for i in range(count):
            try:
                observed = probe.read(raw, i)
            except (ValueError, RuntimeError, OverflowError, fitz.mupdf.FzErrorBase):
                heads.append(
                    dict(status="render_failed", windows=0, length=0, positions=0)
                )
            else:
                head, parts = measure(observed)
                del observed
                heads.append(head)
                for a, b, stats in parts:
                    addresses.append((i + 1, a, b))
                    entries.append(stats)
            if progress:
                progress(i + 1, count)
        table = search.Index([k for k, _, _ in addresses], entries) if entries else None
        return cls(probe.key(raw), heads, addresses, table)

    def summary(self):
        return dict(
            pdf=self.source,
            pages=len(self.headers),
            searched=sum(int(h["windows"] > 0) for h in self.headers),
            windows=len(self.addresses),
            positions=sum(h["positions"] for h in self.headers),
            status=dict(Counter(h["status"] for h in self.headers)),
            truncated=sum(
                int(bool(h.get("counts", {}).get("truncated"))) for h in self.headers
            ),
        )

    def ask(self, net, query):
        terms = question(query)
        if not self.addresses:
            return dict(match=[], bm25=[])
        pair = self.table.compare(terms)
        scores = article.classify(net, pair, search.sketch(terms), self.table.vectors)
        return dict(
            match=order(self.addresses, scores), bm25=order(self.addresses, pair[:, 0])
        )

    def locate(self, raw, hit):
        if probe.key(raw) != self.source:
            raise ValueError("The document changed")
        page, a, b = self.addresses[hit["window"]]
        if (page, a, b) != (hit["page"], hit["start"], hit["end"]):
            raise ValueError("Bad page index")
        view = probe.read(raw, page - 1)
        if measure(view)[0] != self.headers[page - 1]:
            raise ValueError("Cannot reproduce this page")
        select = tuple(
            i for i, m in enumerate(view.marks) if m.start >= a and m.end <= b
        )
        if not select:
            raise ValueError("The selection is empty")
        return view, select
