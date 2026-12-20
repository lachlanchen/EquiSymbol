"""Learned glyph positions on a reduced page, reusable cuts at native resolution.

Decide the view before looking at the question. The selected area is a proposed
reading surface. It may miss notes in the margin. The caller has the original
bytes and can always request the entire page.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from typing import Iterator

import numpy as np
from PIL import Image, ImageOps

from radial.stream_folio import Folio, Glyph
from . import ink, intake, print_page, prompt, reading, sheet

Box = tuple[int, int, int, int]


def decode(raw: bytes) -> Image.Image:
    """Read a bounded still. All subsequent coordinates use this orientation."""
    with intake._open(raw) as src:
        image = ImageOps.exif_transpose(src)
        if image.mode == "RGB":
            return image
        if "A" not in image.getbands() and "transparency" not in image.info:
            return image.convert("RGB")
        rgba = image.convert("RGBA")
        bg = Image.new("RGB", rgba.size, "white")
        bg.paste(rgba, mask=rgba.getchannel("A"))
        return bg


def project(box: Box, size: tuple[int, int], target: Box) -> Box:
    """Map half-open pixel edges outwards using exact integer arithmetic."""
    a, b, c, d = box
    w, h = size
    x, y, r, z = target
    if not (0 <= a < c <= w and 0 <= b < d <= h and 0 <= x < r and 0 <= y < z):
        raise ValueError("Invalid view rectangle")
    return (
        x + a * (r - x) // w,
        y + b * (z - y) // h,
        x - (-c * (r - x) // w),
        y - (-d * (z - y) // h),
    )


def bands(box: Box):
    """A single unrecognised photograph can exceed the per-glyph budget."""
    x, y, r, b = box
    stride = ink.MAX_PIXELS // (r - x)
    if stride < 1:
        raise ValueError("Source wider than the whole packet")
    for t in range(y, b, stride):
        yield (x, t, r, min(b, t + stride))


def area(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


@dataclass(frozen=True, slots=True)
class Field:
    size: tuple[int, int]
    box: Box
    status: str
    probe: tuple[int, int]
    dark: int
    kept: int

    @property
    def selected(self):
        return self.box != (0, 0, *self.size)


def _edges(projection, budget):
    lo = int(np.searchsorted(projection.cumsum(), budget, side="right"))
    hi = len(projection) - int(
        np.searchsorted(projection[::-1].cumsum(), budget, side="right")
    )
    border = max(3, (hi - lo + 15) // 16)
    return max(0, lo - border), min(len(projection), hi + border)


def select(image: Image.Image) -> Field:
    """Allocate a global view to a light sheet with sparse dark strokes."""
    if image.mode != "RGB":
        raise ValueError("Expected an oriented RGB image")
    full = (0, 0, *image.size)
    k = max(1, (max(image.size) + 1023) // 1024)
    small = (image.reduce(k) if k > 1 else image).convert("L")
    hist = np.asarray(small.histogram())
    paper = int(
        np.searchsorted(hist.cumsum(), (small.width * small.height * 9 + 9) // 10)
    )
    dark = np.asarray(small) < paper - 80
    count = int(dark.sum())

    def all_page(why):
        return Field(image.size, full, why, small.size, count, count)

    if min(small.size) < 64 or paper < 208 or count < 64 or 4 * count > dark.size:
        return all_page("full")
    x, r = _edges(dark.sum(axis=0), count // 1000)
    y, b = _edges(dark.sum(axis=1), count // 1000)
    if min(r - x, b - y) < 48 or max(r - x, b - y) > 10 * min(r - x, b - y):
        return all_page("shape")
    # Image.reduce may have a shorter last tile. Clip instead of scaling it.
    rect = (x * k, y * k, min(image.width, r * k), min(image.height, b * k))
    kept = int(dark[y:b, x:r].sum())
    if 10 * area(rect) > 7 * area(full) or kept * 1000 < 996 * count:
        return all_page("margin")
    return Field(image.size, rect, "paper", small.size, count, kept)


@dataclass(frozen=True, slots=True)
class Sheet:
    """A question-independent visual page. It owns no model or active session."""

    original: bytes = field(repr=False)
    field: Field
    stream: reading.Input
    positions: int

    @property
    def page(self):
        return self.stream

    @property
    def source(self):
        return sha256(self.original).hexdigest()

    @property
    def boxes(self):
        return tuple(
            b for p in self.stream.positions for b in bands(self.coordinates(p.box))
        )

    def coordinates(self, box: Box):
        return project(box, self.stream.page.size, self.field.box)

    def marks(self) -> Iterator[Glyph]:
        """Yield the original pixels under all cuts in the camera's own order."""
        image = decode(self.original)
        if image.size != self.field.size or image.mode != "RGB":
            raise ValueError("Incorrect original dimensions or colour")
        for box in self.boxes:
            yield Glyph.from_image(image.crop(box))

    def take(self, start, stop):
        """Lift a run of detected cells into a standalone anonymous question."""
        if any(
            not isinstance(v, int) or isinstance(v, bool) for v in (start, stop)
        ) or not 0 <= start < stop <= len(self.boxes):
            raise ValueError("Select at least one original mark")
        boxes = self.boxes[start:stop]
        if sum(map(area, boxes)) > ink.MAX_PIXELS:
            raise ValueError("Choose a smaller run of original marks")
        image = decode(self.original)
        return reading.channel(
            Folio(tuple(Glyph.from_image(image.crop(b)) for b in boxes))
        )


def view(
    reader, raw: bytes, *, adaptive: bool = False, budget: int = prompt.PAGE
) -> Sheet:
    """Make one reusable stream from an image. No crop or typed query required."""
    if (
        not isinstance(adaptive, bool)
        or not isinstance(budget, int)
        or isinstance(budget, bool)
        or not 64 <= budget <= prompt.PAGE
    ):
        raise ValueError(
            "Choose a Boolean lens and between 64 and 768 merged positions"
        )
    if not isinstance(reader.camera, print_page.Camera):
        raise ValueError("Use the public line camera")
    original = decode(raw)
    decision = (
        select(original)
        if adaptive
        else Field(
            original.size, (0, 0, *original.size), "complete", original.size, 0, 0
        )
    )
    photo = original.crop(decision.box) if decision.selected else original
    with reader.model.lock:
        display = sheet.compact(reader.model.proc, photo, budget)
        item = reader.camera.ingest(reading.png(display))
    if item.picture().tobytes() != display.tobytes():
        raise ArithmeticError("The editable marks no longer reproduce the model view")
    n = display.width * display.height // 1024
    if not 0 < n <= budget:
        raise ArithmeticError("Unexpected number of merged positions")
    return Sheet(raw, decision, item, n)
