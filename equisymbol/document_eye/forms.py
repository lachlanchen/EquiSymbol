"""Retrieve one anonymous value directly from the ink of a pictured form.

The query is the printed name of the field. Keep the original sheet and box
with the answer. A visual match need not be the field the user intended.
"""

from __future__ import annotations
from time import perf_counter
from fontTools.ttLib import TTFont
from functools import lru_cache

from PIL.Image import Image
from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, png
from equisymbol import form_ink, form_reader
from equisymbol.visible_reply import Carrier
from . import pages, placed, runtime


@lru_cache(maxsize=2)
def symbols(face):
    with TTFont(str(form_ink.font_path(face)), fontNumber=0) as f:
        return frozenset(f.getBestCmap())


def render(value, face="sans"):
    """Only the paint operation sees optional text. No OCR is used."""
    value = placed.image(value)
    if isinstance(value, (tuple, list)):
        value = Pieces.native(list(value))
    if isinstance(value, Pieces):
        value = value.text
    if isinstance(value, str):
        if any(not x.isspace() and ord(x) not in symbols(face) for x in value):
            raise ValueError("Supply the name in its original print")
        return form_ink.query(value, face)
    if isinstance(value, bytes) and value.startswith(placed.STRIP):
        value = pages.unwrap(value, 8192)
    if isinstance(value, Folio):
        return form_ink.compose(value.strip_labels())
    if isinstance(value, (bytes, Image)):
        return pages.photo(value)
    raise ValueError("Supply a printed field or its marks")


def show(sheet: form_reader.Page, question, reply):
    """Return the original rectangle as a single anonymous EQG cell, even for handwriting."""
    frame = sheet.source
    row, top = reply.position, reply.key
    chosen = tuple(map(int, sheet.rectangles[top])) if top is not None else None
    urls = {"question.png": png(question), "source.png": png(frame)}
    if row is not None:
        value = frame.crop(row).convert("RGBA")
        if (
            reply.original != form_ink.quote(frame, row)
            or reply.original.cells[0].rgba != value.tobytes()
        ):
            raise ArithmeticError("Changed value")
        vector = Carrier.make(lexicon(), reply.original)
        if vector.ink != reply.original.strip_labels() or vector.corrections:
            raise ArithmeticError("Changed quotation")
        urls.update({"answer.eqg": vector.payload, "answer.png": png(value)})
    urls["selection.png"] = png(runtime.overview(frame, [row] if row else []))
    if chosen is not None:
        urls["label.png"] = png(frame.crop(chosen))
    record = dict(
        format="EquiSymbol/Form/1",
        mode="form",
        stop="complete" if row is not None else "empty",
        status="candidate" if row else "unavailable",
        source=pages.identity(frame),
        dimensions=list(frame.size),
        query=pages.identity(question),
        selected=list(row) if row else None,
        likely_label=list(chosen) if chosen else None,
        mass=reply.mass,
        key_mass=reply.key_mass,
        address=reply.address,
        key=reply.key,
        sha256={k: pages.sha(v) for k, v in urls.items()},
    )
    return runtime.Envelope(record, urls)


class FormReader:
    def __init__(self, model, manifest_hash):
        self.model = model
        self.pin = manifest_hash

    @classmethod
    def load(cls, manifest, pin, device="cpu"):
        return cls(form_reader.Reader.load(manifest, pin, device), pin)

    def __call__(self, question, *, page, face="sans"):
        start = perf_counter()
        question = render(question, face)
        picture = render(page)
        sheet = self.model.open(picture)
        read = perf_counter()
        documents = sheet.ask(question)
        elapsed = perf_counter()
        out = show(sheet, question, documents)
        out.record.update(
            model=self.pin,
            seconds=perf_counter() - start,
            timing=dict(page_s=read - start, request_s=elapsed - read),
        )
        return out
