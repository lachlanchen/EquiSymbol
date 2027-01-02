"""Unify an observed line of print and previously unnamed ink.

The detector and ordinary reader both see the same complete photograph.
Only locations, never a question, decide what enters the stream.
"""

from dataclasses import dataclass
from hashlib import sha256
from functools import lru_cache

from radial.stream_folio import Folio, Glyph
from equisymbol.paired_stream import PairedStrip
from equisymbol.letter_parts import camera, port
from equisymbol.visual_dialogue import ink_slots

DETECTOR = "fae7e685deba39a0f8c2577dedf68d7c8df6e599cacd248eac9b318702118986"


@lru_cache(maxsize=1)
def detector():
    return ink_slots.LineNet.restore(expected=DETECTOR)


def line(lo, hi, box):
    y, z = box[1], box[3]
    return min(hi, z) - max(lo, y) > 0 and (
        lo <= (y + z) / 2 < hi or y <= (lo + hi) / 2 < z
    )


def boundary(cuts, slot):
    """Half-open interval occupied by a picture, possibly an insertion."""
    left, _, right, _ = slot.box
    low, high = slot.line
    row = []
    for i, b in enumerate(cuts):
        if b is None:
            continue
        if line(low, high, b):
            row.append((i, b[0], b[2]))
    if not row:
        # Even a line containing nothing but a drawing can vanish from OCR.
        index = next(
            (
                i
                for i, c in enumerate(cuts)
                if c is not None and c[1] + c[3] > low + high
            ),
            len(cuts),
        )
        return index, index
    # Keep a letter when only the blank margin of its box reaches the drawing.
    inside = [i for i, x, r in row if left * 2 <= x + r < right * 2]
    if inside:
        return inside[0], inside[-1] + 1
    index = next((i for i, x, r in row if x + r >= left + right), row[-1][0] + 1)
    return index, index


def union(photo, field, cuts, slots):
    """Insert each box in reading order. Do not remove any other row by accident."""
    camera.witness(photo, field, cuts)
    events = []
    behind = 0
    for slot in slots:
        x, y, r, b = slot.box
        u, v = slot.line
        if not (0 <= x < r <= photo.width and 0 <= u <= y < b <= v <= photo.height):
            raise ValueError("Invalid area on page")
        lo, hi = boundary(cuts, slot)
        if lo < behind:
            raise camera.Unreadable("The proposed lines disagree on reading order")
        if any(
            cuts[i] is None
            or not line(u, v, cuts[i])
            or not (2 * x <= cuts[i][0] + cuts[i][2] < 2 * r)
            for i in range(lo, hi)
        ):
            raise camera.Unreadable("A drawing would erase neighbouring print")
        events.append((lo, hi, slot.box))
        behind = hi
    out = []
    found = []
    start = 0

    def add(stop):
        out.extend(
            zip(
                field.original.cells[start:stop],
                field.reading.cells[start:stop],
                cuts[start:stop],
                strict=True,
            )
        )

    for lo, hi, box in events:
        add(lo)
        direct = Glyph.from_image(photo.crop(box))
        if port.meaning(direct) is not None:
            raise camera.Unreadable("A proposed illustration is in the named alphabet")
        found.append(len(out))
        out.append((direct, direct, box))
        start = hi
    add(len(cuts))
    if not (0 < len(out) <= 4096):
        raise camera.Unreadable("Outside the 4096-glyph limit")
    base, seen, positions = zip(*out, strict=True)
    doc = PairedStrip(Folio(base), Folio(seen))
    camera.witness(photo, doc, positions)
    return doc, positions, tuple(found)


@dataclass(frozen=True)
class Combined:
    stream: PairedStrip
    cuts: tuple
    entries: tuple
    size: tuple
    rgba: str
    camera: str
    original_cells: int

    def site(self, packet):
        return dict(
            source=port.stamp(packet),
            cuts=self.cuts,
            regions=[],
            parts=[],
            size=list(self.size),
            rgba=self.rgba,
            drawings=list(self.entries),
            detector=DETECTOR,
            camera=self.camera,
            original_cells=self.original_cells,
        )


def recognize(photo, detected, reader, name):
    observed = reader(photo)
    if observed.source != sha256(photo.tobytes()).hexdigest():
        raise ValueError("Optical reader used a different image")
    result, cuts, indices = union(photo, observed.stream, observed.cuts, detected)
    return Combined(
        result, cuts, indices, photo.size, observed.source, name, len(observed.stream)
    )


def inspect(reader, page):
    photo = camera.picture(page)
    slots = ink_slots.locate(detector(), photo)
    return recognize(photo, slots, reader.sensor, reader.model)
