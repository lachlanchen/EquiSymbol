"""Open a pictured source for the conversational model.

Title selection and ordinary writing share the trunk. They never install both
sets of learned weights at once. An unsuccessful lookup returns its trace,
without substituting a remembered answer or a different book.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, png
from equisymbol.visible_reply import Carrier
from . import (
    ink,
    layout,
    library,
    prompt,
    reading,
    reference,
    reference_book,
    session,
    verified,
    volume,
)


def print_page(table, detector):
    """Pass the *whole* printed entry through the same sensor as an uploaded page."""
    image, boxes = table.render()
    sheet = reading.take(layout.read(detector, image))
    if ink.visual_hash(sheet.picture()) != ink.visual_hash(image):
        raise ArithmeticError("The book picture changed in transit")
    return sheet, boxes


@dataclass(frozen=True)
class Evidence:
    """Source annotations are for the reader and the audit only."""

    question: reading.Input
    title: object
    point: object
    status: str
    table: volume.Table | None
    sheet: reading.Input | None
    boxes: tuple
    elapsed: float

    def __post_init__(self):
        ok = self.status == "opened"
        if (self.table is not None) != ok or (self.sheet is not None) != ok:
            raise ValueError("Missing or spurious reference page")
        if ok and (len(self.table.rows) != len(self.boxes) or not self.title.complete):
            raise ValueError("Inconsistent opening")

    def export(self):
        """Keep each source rectangle as an addressable, unlabelled original."""
        assets = {"heading.eqg": self.title.displayed.payload}
        meta = dict(
            status=self.status,
            heading=self.title.record(),
            point=self.point.record(),
            lookup_s=self.elapsed,
            question=ink.visual_hash(self.question.picture()),
        )
        if self.point.crop is not None:
            assets["focus.png"] = png(self.point.crop.original())
        if self.sheet is not None:
            image = self.sheet.picture()
            assets["entry.png"] = png(image)
            assets.update({"entry/" + k: v for k, v in self.sheet.assets().items()})
            cells = Folio(tuple(row.ink for row in self.table.rows))
            assets["rows.eqg"] = Carrier.make(lexicon(), cells).payload
            restored = reading.opaque(assets["rows.eqg"])
            if restored != cells or [
                self.table.receive(c) for c in restored.cells
            ] != list(range(1, len(self.boxes) + 1)):
                raise ArithmeticError("Citation no longer locates its original")
            for cell, box in zip(restored.cells, self.boxes, strict=True):
                if (
                    image.crop(box).tobytes()
                    != cell.original().convert("RGB").tobytes()
                ):
                    raise ArithmeticError("Citation no longer matches the page")
            meta.update(
                sheet=ink.visual_hash(image),
                title=self.table.title,
                rows=[
                    dict(box=b, **row.record())
                    for row, b in zip(self.table.rows, self.boxes, strict=True)
                ],
            )
        meta["files"] = {k: sha256(v).hexdigest() for k, v in assets.items()}
        return meta, assets


class Books:
    def __init__(self, shared, *, expanded=False):
        extra = None
        if expanded:
            raw = reference_book.RECEIPT.read_bytes()
            if sha256(raw).hexdigest() != reference_book.PRIOR:
                raise ValueError("Unverified interactive edition")
            extra = json.loads(raw)["edition"]["characters"]
        self.model = shared
        self.parent = reference.Reader.open(shared, "adapted", characters=extra)
        try:
            self.eye = verified.Verified.load(self.parent)
        except BaseException:
            self.parent.close()
            raise
        self.about = dict(writer=shared.about, index=self.eye.about)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.parent.close()

    @torch.inference_mode()
    def find(self, value):
        """Use only the question pixels for selecting the entry, even after typing."""
        with self.model.lock:
            start = perf_counter()
            q = reading.take(value, self.model.detector)
            view = session.show(
                self.model.proc, self.model.detector, q.visual(), prompt.ASK
            )
            point, title = self.eye.first(view)
            table, status = library.read_page(self.parent.book, title)
            if table is None:
                sheet, boxes = None, ()
            else:
                sheet, boxes = print_page(table, self.model.detector)
            return Evidence(
                q, title, point, status, table, sheet, boxes, perf_counter() - start
            )

    def ask(self, value, *, limit=192, sight=False, before_feedback=None):
        """Answer with exactly the same function that receives a caller-supplied page."""
        opening = self.find(value)
        if opening.sheet is None:
            return opening, None
        return opening, reading.ask(
            self.model,
            opening.question,
            page=opening.sheet,
            limit=limit,
            sight=sight,
            before_feedback=before_feedback,
        )
