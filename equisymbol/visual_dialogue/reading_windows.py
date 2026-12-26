"""Fit an ordered visual stream in a local numbered alphabet.

Only the address sheet is downsampled. A local letter still means the
full-resolution rectangle of the user's photograph. No OCR is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from PIL import Image
from radial.stream_folio import Glyph
from . import volume, ink

VIEW = (880, 192)
COUNT = 9
Box = tuple[int, int, int, int]


def union(a: Box, b: Box) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def cost(box: Box) -> int:
    """Denominator VIEW[0]*VIEW[1]. Magnification beyond 1 is unnecessary."""
    x, y, r, b = box
    w, h = VIEW
    return max(w * h, (r - x) * h, (b - y) * w)


@dataclass(frozen=True)
class Window:
    start: int
    end: int
    box: Box

    @property
    def need(self):
        return cost(self.box)


def envelope(boxes, start, end):
    box = boxes[start]
    for i in range(start + 1, end):
        box = union(box, boxes[i])
    return Window(start, end, box)


def cover(boxes, ceiling, limit):
    """Longest legal prefixes. Failure at ceiling certifies infeasibility."""
    found = []
    if not boxes:
        return []
    bounds = boxes[0]
    start = 0
    for i, b in enumerate(boxes):
        new = b if i == start else union(bounds, b)
        if cost(new) > ceiling:
            if i == start or len(found) + 1 >= limit or cost(b) > ceiling:
                return None
            found.append(Window(start, i, bounds))
            start = i
            new = b
        bounds = new
    if start < len(boxes):
        found.append(Window(start, len(boxes), bounds))
    return found


def partition(boxes, budget=COUNT):
    """Minimize the maximum scale reduction, then use spare slots for detail."""
    boxes = tuple(boxes)
    n = len(boxes)
    if (
        not 1 <= n <= 8192
        or not isinstance(budget, int)
        or isinstance(budget, bool)
        or not 1 <= budget <= COUNT
    ):
        raise ValueError("Specify an ordered stream and one to nine rows")
    for x, y, r, b in boxes:
        if not (
            0 <= x < r <= 16384
            and 0 <= y < b <= 16384
            and all(
                isinstance(i, int) and not isinstance(i, bool) for i in (x, y, r, b)
            )
        ):
            raise ValueError("Invalid reading area")
    if n <= budget:
        return tuple(Window(i, i + 1, b) for i, b in enumerate(boxes))
    low = max(map(cost, boxes)) - 1
    high = envelope(boxes, 0, n).need
    while high - low > 1:
        mid = (low + high) // 2
        if cover(boxes, mid, budget) is None:
            low = mid
        else:
            high = mid
    groups = cover(boxes, high, budget)
    assert groups and cover(boxes, high - 1, budget) is None
    while len(groups) < budget:
        # Splitting any group preserves feasibility by containment. Refill
        # spare rows by splitting the coarsest group, breaking ties by length.
        j = max(
            (j for j, g in enumerate(groups) if g.end > g.start + 1),
            key=lambda k: (groups[k].need, groups[k].end - groups[k].start),
        )
        g = groups[j]
        mid = (g.start + g.end) // 2
        groups[j : j + 1] = [envelope(boxes, g.start, mid), envelope(boxes, mid, g.end)]
    assert max(g.need for g in groups) == high
    return tuple(groups)


def original(page, box):
    x, y, r, b = box
    if not (0 <= x < r <= page.width and 0 <= y < b <= page.height):
        raise ValueError("Address extends beyond the source")
    return Glyph.from_image(page.crop(box))


@dataclass(frozen=True)
class Register:
    """An overview and a numbered contact print bound to the original cells."""

    table: volume.Table
    scene: Image.Image
    method: str
    count: int
    regions: tuple[Window, ...]

    @property
    def rows(self):
        return self.table.rows

    def render(self, *, labels=True):
        sketch = self.scene.copy()
        sketch.thumbnail((1040, 740), Image.Resampling.LANCZOS)
        h = sketch.height + 40
        displays = []
        for row in self.rows:
            picture = row.ink.original()
            picture.thumbnail(VIEW, Image.Resampling.LANCZOS)
            displays.append((picture, max(64, picture.height + 18)))
        out = Image.new("RGB", (1080, h + sum(n for _, n in displays) + 12), ink.WHITE)
        out.paste(sketch, ((1080 - sketch.width) // 2, 12))
        boxes = []
        for j, (picture, dh) in enumerate(displays, 1):
            tag = volume.strip(str(j))
            top = h + (dh - picture.height) // 2
            if labels:
                out.paste(tag, (24, h + (dh - tag.height) // 2))
            out.paste(picture, (160, top), picture.getchannel("A"))
            boxes.append((160, top, 160 + picture.width, top + picture.height))
            h += dh
        return out, tuple(boxes)


def make(page, boxes, method):
    """Keep duplicate locations in provenance and merge pixel-identical slots."""
    if page.mode not in ("RGB", "RGBA") or page.width * page.height > ink.MAX_PIXELS:
        raise ValueError("Expected a bounded RGB or RGBA page")
    boxes = tuple(boxes)
    if not boxes:
        boxes = ((0, 0, *page.size),)
        method = "whole"
    regions = partition(boxes)
    if page.mode == "RGBA":
        source = Glyph.from_image(page).digest
        scene = Image.new("RGB", page.size, ink.WHITE)
        scene.paste(page, (0, 0), page.getchannel("A"))
    else:
        source, scene = ink.visual_hash(page), page
    slots = []
    total = 0
    for group in regions:
        x, y, r, b = group.box
        total += (r - x) * (b - y)
        if total > ink.MAX_PIXELS:
            raise ValueError("Split this page into smaller photographs")
        crop = original(page, group.box)
        address = dict(source=source, box=group.box, first=group.start, after=group.end)
        slots.append(volume.Slot("source", "Region", crop, (address,)))
    table = volume.Table("Page", volume.distinct(slots))
    for row in table.rows:
        for a in row.addresses:
            if original(page, a["box"]) != row.ink:
                raise ArithmeticError("The selected region changed")
    return Register(table, scene, method, len(boxes), regions)


def from_input(source, detector):
    """Choose the visual alphabet without the question or model output."""
    if source.page is None:
        # A submitted opaque stream has explicit boundaries already. Place
        # those very rectangles on a sheet before measuring any windows.
        from . import print_run

        full, boxes = print_run.proof(source.glyphs)
        return make(full, boxes, "glyphs")
    page = source.picture()
    if max(page.size) <= 8192 and page.width * page.height <= 16000000:
        from . import ink_slots

        sites = ink_slots.locate(detector, page)
        if sites:
            return make(page, [tuple(map(int, g.box)) for g in sites], "drawings")
    return make(page, [p.box for p in source.positions], "layout")
