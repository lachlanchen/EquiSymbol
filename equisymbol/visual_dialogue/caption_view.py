"""Carry the printed evidence for each emitted mark, including repeated selections."""

from dataclasses import dataclass
from PIL import Image, ImageChops
from . import entry_vision as entry, volume, prompt, ink


@dataclass(frozen=True)
class View:
    paper: Image.Image
    blank: Image.Image
    marks: tuple
    captions: tuple

    def verify(self, folio):
        if len(self.marks) != len(self.captions) or len(folio) != len(self.marks):
            raise ValueError("Missing mark or caption")
        if self.paper.size != self.blank.size:
            raise ValueError("The two renderings must have identical size")
        stripped = self.paper.copy()
        for g, k, h in zip(folio.cells, self.marks, self.captions, strict=True):
            cut = self.paper.crop(k)
            actual = g.original().convert("RGB")
            if cut.size != actual.size or cut.tobytes() != actual.tobytes():
                raise ValueError("Changed quoted mark")
            cap = self.paper.crop(h)
            if not ImageChops.difference(
                cap, Image.new("RGB", cap.size, "white")
            ).getbbox():
                raise ValueError("Caption is empty")
            stripped.paste("white", h)
        if stripped.tobytes() != self.blank.tobytes():
            raise ValueError("Found changes outside the captions")

    def metadata(self):
        return dict(
            size=self.paper.size,
            marks=self.marks,
            labels=self.captions,
            blank=ink.visual_hash(self.blank),
            caption=ink.visual_hash(self.paper),
        )


def render(table, folio):
    """Transfer original pixels from the source. No rendering of a guessed reading."""
    if not len(folio):
        paper, boxes = entry.visible.sheet(folio)
        return View(paper, paper.copy(), boxes, ())
    src, coord = table.render()
    if len(folio) > entry.columns.MAX_ROWS:
        raise ValueError("Too many quoted marks")
    parts = []
    for g in folio.cells:
        index = table.receive(g) - 1
        if index < 0:
            raise ValueError("Blank mark")
        row = table.rows[index]
        box = coord[index]
        # The bounds are those of Table.render. Verify both crops against the source.
        caption = volume.strip(row.label, 380)
        y = box[1] + g.height // 2 - caption.height // 2
        bounds = (76, y, 76 + caption.width, y + caption.height)
        label = src.crop(bounds)
        if caption.size != label.size or caption.tobytes() != label.tobytes():
            raise ValueError("Printed caption no longer at this location")
        photo = src.crop(box)
        parts.append((label, photo))
    w = 40 + max(a.width for a, b in parts)
    rows = [max(48, a.height, b.height) + 24 for a, b in parts]
    full = Image.new(
        "RGB", (w + max(b.width for a, b in parts) + 20, sum(rows)), "white"
    )
    blank = full.copy()
    labels = []
    marks = []
    y = 0
    for (label, photo), h in zip(parts, rows, strict=True):
        top = y + h // 2 - label.height // 2
        side = y + h // 2 - photo.height // 2
        labels.append((16, top, 16 + label.width, top + label.height))
        marks.append((w, side, w + photo.width, side + photo.height))
        full.paste(label, labels[-1])
        full.paste(photo, marks[-1])
        blank.paste(photo, marks[-1])
        y += h
    view = View(full, blank, tuple(marks), tuple(labels))
    view.verify(folio)
    return view


def request(proc, source, query, image):
    observation = prompt.Plane.prepare(proc, image, prompt.PAGE)
    return entry.triplet(proc.tokenizer, (source, observation, query))
