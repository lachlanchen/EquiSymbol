"""A real document enters through rendered pages. No PDF text extraction.

Only the optical observation stays resident. Reopen the selected page, verify
the original pixel hash and return the same Page that a one-image caller sees.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from math import isfinite
from threading import RLock
from time import perf_counter
import json
import numpy as np

from . import index as ix, pages


COUNT = 512
PDF_MAX = 32 << 20
PDF_LOCK = RLock()
ROOT = Path(__file__).resolve().parents[2]
SHELF = ROOT / ".local/stream-v1/reading-library/shelf.json"
RECEIPT = ROOT / "evidence/stream-v1/reading-library/fit.json"
EXT = {".jpeg", ".jpg", ".webp", ".png"}


def weights(stamp, *, location=SHELF, pin=None):
    """Open only a fitted ranker linked to the same photographed-page model."""
    if pin is None:
        if not RECEIPT.is_file() and not location.exists():
            return {}, None
        pin = json.loads(RECEIPT.read_bytes())["files"]["shelf.json"]
    data = location.read_bytes()
    if pages.sha(data) != pin:
        raise ValueError("Wrong retrieval model file")
    info = json.loads(data)
    if info["format"] != "EquiSymbol/Shelf/1" or info["reader"] != stamp:
        raise ValueError("The search and page readers differ")
    return {k: ix.Ranker.from_record(info["models"][k]) for k in ix.ORDER}, pin


def is_volume(obj):
    return (
        isinstance(obj, Volume)
        or (isinstance(obj, Path) and (obj.is_dir() or obj.suffix.lower() == ".pdf"))
        or (isinstance(obj, bytes) and obj.startswith(b"%PDF-"))
    )


@contextmanager
def pdf(data):
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ValueError("Install pypdfium2 to open trusted PDFs") from exc
    # PDFium is shared across threads. Never keep a native handle in the session.
    with PDF_LOCK:
        try:
            source = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as exc:
            raise ValueError("Supply an unlocked and readable PDF") from exc
        try:
            if not 1 <= len(source) <= COUNT:
                raise ValueError("Use one to 512 PDF pages")
            yield source
        finally:
            source.close()


def render(doc, i):
    page = doc[i]
    try:
        w, h = page.get_size()
        if not all(isfinite(d) and 1e-3 < d < 1e7 for d in (w, h)):
            raise ValueError("Invalid PDF page dimensions")
        scale = min(2.5, 2304 / max(w, h), (3_400_000 / (w * h)) ** 0.5)
        raster = page.render(scale=scale, fill_color=(255, 255, 255, 255))
        try:
            return raster.to_pil().convert("RGB")
        finally:
            raster.close()
    finally:
        page.close()


def source(value):
    if isinstance(value, Path):
        if value.is_dir():
            children = tuple(
                sorted(
                    f
                    for f in value.iterdir()
                    if f.suffix.lower() in EXT and f.is_file() and not f.is_symlink()
                )
            )
            if not 1 <= len(children) <= COUNT:
                raise ValueError("Use a folder of one to 512 images")
            return children
        if not value.is_file() or value.stat().st_size > PDF_MAX:
            raise ValueError("Use a PDF of up to 32 MiB")
        value = value.read_bytes()
    if (
        not isinstance(value, bytes)
        or not value.startswith(b"%PDF-")
        or len(value) > PDF_MAX
    ):
        raise ValueError("Use a local PDF or an image folder")
    return value


def photos(data):
    if isinstance(data, tuple):
        for file in data:
            if file.stat().st_size > pages.MAX_FILE or file.is_symlink():
                raise ValueError("Unexpected source file")
            yield pages.photo(file.read_bytes())
    else:
        with pdf(data) as doc:
            for j in range(len(doc)):
                yield render(doc, j)


def reopen(data, i):
    if isinstance(data, tuple):
        file = data[i]
        if file.stat().st_size > pages.MAX_FILE or file.is_symlink():
            raise ValueError("Unexpected source file")
        return pages.photo(file.read_bytes())
    with pdf(data) as doc:
        return render(doc, i)


def prepare(reader, source):
    """Call the public Page reader once per image, keeping optical cells only."""
    views = []
    keys = []
    for frame in source:
        obs = reader.page(frame)
        views.append(obs.view)
        keys.append(obs.key)
    return tuple(keys), tuple(views)


def find(book, marks, models, method):
    features, cost = book.features(marks)
    if method in models:
        raw = models[method].scores(features)
    elif method == "bigram":
        raw = features[:, 0] + features[:, 4]
    elif method == "unigram":
        raw = features[:, 0]
    else:
        raise ValueError("Unknown or unavailable page score")
    return raw, ix.rank(raw), cost


@dataclass(frozen=True)
class Volume:
    data: bytes | tuple
    stamp: str
    identities: tuple
    views: tuple
    index: ix.Index
    models: dict
    pin: str | None
    method: str
    elapsed: float

    @classmethod
    def open(cls, reader, document, *, method=None, location=SHELF, pin=None):
        tic = perf_counter()
        data = source(document)
        models, pin = weights(reader.stamp, location=location, pin=pin)
        method = method or ("full" if models else "bigram")
        if method not in ("unigram", "bigram") and method not in models:
            raise ValueError("Search method not available")
        keys, views = prepare(reader, photos(data))
        index = ix.Index.build(view.marks for view in views)
        return cls(
            data,
            reader.stamp,
            keys,
            views,
            index,
            models,
            pin,
            method,
            perf_counter() - tic,
        )

    def page(self, i):
        if not 0 <= i < len(self.views):
            raise ValueError("Page outside volume")
        pic = reopen(self.data, i)
        if pages.identity(pic) != self.identities[i]:
            raise ValueError("The selected page has changed since indexing")
        return pages.Page(
            pic, self.views[i], "photograph", self.stamp, self.identities[i]
        )

    def select(self, reader, question):
        if reader.stamp != self.stamp:
            raise ValueError("Volume was opened by a different reader")
        tic = perf_counter()
        query = reader.question(question)
        raw, order, cost = find(self.index, query.view.marks, self.models, self.method)
        best = int(order[0])
        searched = perf_counter()
        chosen = self.page(best)
        end = perf_counter()
        info = dict(
            method=self.method,
            ranker=self.pin,
            pages=len(order),
            selected=best + 1,
            order=(order + 1).tolist(),
            scores=raw.tolist(),
            ties=int(np.sum(raw == raw[best])),
            clipped_pages=sum(int(v.before_limit > len(v.marks)) for v in self.views),
            indexed_seconds=self.elapsed,
            search_seconds=searched - tic,
            reopen_seconds=end - searched,
            index_bytes=self.index.nbytes,
            observation_bytes=sum(v.boxes.nbytes + v.marks.nbytes for v in self.views),
            query=query.key,
            **cost,
        )
        return info, chosen
