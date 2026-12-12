"""An optional bound camera branch for illustrated book pages.

A heading is an estimate for the column, never a character label on a
historical drawing. Reading order determines local numbers and runs from
the image outward. No reference transcript, filename or index is needed.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

from PIL import ImageOps

from .stream_capture import Capture
from .stream_plate import PageReader
from .stream_column import Column
from .stream_routing import PageGate, BookReader
from .stream_caption import CaptionReader, cluster
from .stream_print_label import PrintLabels


@dataclass(frozen=True, kw_only=True)
class Plate(Capture):
    vote: object
    marks: tuple
    group: tuple[int, ...]
    names: tuple
    titles: tuple

    def verify(self):
        super().verify()
        if self.plane is None or len(self.marks) != len(self.folio):
            raise ValueError("Missing visual evidence")
        if any(
            g.text is not None or g.suggested is not None or g.box != m.box
            for g, m in zip(self.folio.cells, self.marks, strict=True)
        ):
            raise ValueError("A drawing cannot inherit an optical name")
        if tuple(t.index for t in self.titles) != self.group:
            raise ValueError("Moved caption")
        for rec in self.titles:
            for g in (rec.strip, *rec.letters.cells):
                if g and g.rgba != self.plane.crop(g.box).convert("RGBA").tobytes():
                    raise ValueError("Changed printed label")

    @property
    def subject(self):
        return self.names[0].spelling if self.names else None

    @property
    def labels(self):
        labels = [None] * len(self.folio)
        for t in self.titles:
            labels[t.index] = t.whole.label
        return tuple(labels)

    def audit(self):
        return dict(
            turns=self.vote.turns,
            gate=self.vote.strength,
            group=self.group,
            names=[asdict(n) for n in self.names],
            marks=[asdict(m) for m in self.marks],
            labels=[
                dict(
                    index=t.index,
                    whole=t.whole.label,
                    confidence=t.whole.confidence,
                    strip=t.strip.digest if t.strip else None,
                    box=t.strip.box if t.strip else None,
                    independent=t.open,
                    low=t.lower,
                    high=t.upper,
                    letters=[dict(box=g.box, digest=g.digest) for g in t.letters.cells],
                )
                for t in self.titles
            ],
        )


def outline(n, names, titles):
    """A separate, fallible reading. Only the optical word head supplies labels."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("No specimen on page")
    rows = ["题字候选 " + names[0].spelling] if names else []
    attached = {a.index: a.whole.label for a in titles}
    for j in range(n):
        reading = attached.get(j)
        rows.append(f"[G{j+1}] " + (reading or "\ufffc"))
    return "\n".join(rows)


class BookOptics:
    def __init__(self, reader, book, column, print_reader):
        self.reader = reader
        self.book = book
        self.column = column
        self.print_reader = print_reader

    @classmethod
    def load(cls, camera, path, expected, *, root=None):
        raw = Path(path).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unverified book camera")
        card = json.loads(raw)
        if card["version"] != "illustrations/1":
            raise ValueError("Unsupported book camera version")
        root = Path(root or Path(__file__).resolve().parents[1]).resolve()

        def item(key):
            rec = card["assets"][key]
            leaf = (root / rec["file"]).resolve()
            if Path(rec["file"]).is_absolute() or not leaf.is_relative_to(root):
                raise ValueError("Specify local assets")
            return leaf, rec["sha256"]

        book = BookReader(PageGate.load(*item("route")), PageReader.load(*item("sensor")))
        column = Column.load(camera, *item("subject"))
        source, pin = item("caption")
        if card["caption"]["model"] != pin or card["caption"]["mode"] != "caption":
            raise ValueError("Unexpected caption classifier")
        caption = CaptionReader.load(source, card["caption"])
        reader = PrintLabels.load(camera, caption, *item("letters"))
        return cls(camera.reader, book, column, reader)

    def __call__(self, photo):
        oriented = ImageOps.exif_transpose(photo) if photo.getexif().get(274) else photo
        if min(oriented.size) < 8:
            return None
        page = self.book(oriented)
        if page is None:
            return None
        ids = tuple(cluster(page.items))
        if len(ids) > 128:
            # No pooled name for a sequence above the subject model's limit.
            names = ()
        else:
            names = tuple(self.column(page.cells.take(ids))) if ids else ()
        attached = self.print_reader(page) if ids else ()
        view = self.reader.emit(outline(len(page.cells), names, attached), source="image")
        result = Plate(
            view,
            page.cells,
            "specimens",
            oriented,
            page.plane,
            vote=page.vote,
            marks=page.items,
            group=ids,
            names=names,
            titles=tuple(attached),
        )
        result.verify()
        return result


class Routes:
    def __init__(self, *branches):
        self.branches = tuple(f for f in branches if f is not None)

    def __call__(self, photo):
        for layer in self.branches:
            r = layer(photo)
            if r is not None:
                return r
        return None
