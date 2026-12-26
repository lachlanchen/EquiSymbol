"""Lay out original answer cells without resizing or consulting character labels.

The offsets give the inverse map even for marks without a Unicode name.
A visible newline convention affects the break, never the bytes in the cell.
"""

from __future__ import annotations

from PIL import Image
from radial.stream_folio import Folio, Glyph, PAPER, PIXELS, SIDE
from . import ink


def proof(folio: Folio, width: int = 1120, *, margin: int = 16, leading: int = 9):
    """Return an RGBA page and one recoverable rectangle per glyph, in order."""
    if (
        not isinstance(folio, Folio)
        or not all(
            isinstance(x, int) and not isinstance(x, bool)
            for x in (width, margin, leading)
        )
        or not (1 <= width <= SIDE and 0 <= margin <= 256 and 0 <= leading <= 128)
        or sum(c.width * c.height for c in folio.cells) > PIXELS
    ):
        raise ValueError("Expected a bounded run of original marks")
    rows = []
    row = []
    advance = 0
    for cell in folio.cells:
        if row and advance + cell.width > width:
            rows.append(row)
            row = []
            advance = 0
        row.append(cell)
        advance += cell.width
        if cell.rgba == ink.LINE.rgba and cell.width == cell.height == 32:
            rows.append(row)
            row = []
            advance = 0
    if row:
        rows.append(row)
    heights = [max(g.height for g in line) for line in rows]
    w = max(
        1, max((sum(g.width for g in line) for line in rows), default=0) + 2 * margin
    )
    h = max(1, sum(heights) + max(0, len(rows) - 1) * leading + 2 * margin)
    if max(w, h) > SIDE or w * h > PIXELS:
        raise ValueError(
            "Split the answer to display these original marks at full size"
        )
    out = Image.new("RGBA", (w, h), PAPER)
    positions = []
    y = margin
    for line, height in zip(rows, heights, strict=True):
        x = margin
        for cell in line:
            top = y + (height - cell.height) // 2
            box = (x, top, x + cell.width, top + cell.height)
            # No alpha mask. Preserve even the invisible channels of transparent cells.
            out.paste(cell.original(), box)
            positions.append(box)
            x += cell.width
        y += height + leading
    return out, tuple(positions)


def recover(page, boxes):
    """Cut original rectangles from one lossless page, without trusting its metadata."""
    if not isinstance(page, Image.Image) or page.width * page.height > PIXELS:
        raise ValueError("Expected a bounded page")
    result = []
    area = 0
    for box in boxes:
        a, b, x, y = box
        if not (
            all(isinstance(p, int) and not isinstance(p, bool) for p in (a, b, x, y))
            and 0 <= a < x <= page.width
            and 0 <= b < y <= page.height
        ):
            raise ValueError("Rectangle outside page")
        area += (x - a) * (y - b)
        if area > PIXELS:
            raise ValueError("Unbounded rectangle list")
        result.append(Glyph.from_image(page.crop(box)))
    return Folio(tuple(result))
