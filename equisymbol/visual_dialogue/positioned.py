"""A question as a stream of positioned, anonymous glyphs.

Shape an entire paragraph first. Preserve ligatures, right-to-left runs
and combining marks. Allocate the *actual* ink at joins in proportion
to the coverage from each cluster. Only rectangles go to the reader.
"""

from dataclasses import dataclass
from functools import lru_cache
import struct
from hashlib import sha256

import numpy as np
from PIL import Image

from radial import stream_shaping as s
from radial.stream_folio import Folio, Glyph, LIMIT

PX = 32
FONT = "Noto Sans,Noto Naskh Arabic,Noto Sans Thai,Noto Sans CJK JP,Noto Sans Symbols 2,DejaVu Sans"
WIDTH = 880
BORDER = 16


@lru_cache(maxsize=1)
def _api():
    # Keep additional line-layout declarations local to this module.
    s.libraries()
    from cffi import FFI

    f = FFI()
    f.cdef(
        s.DECLARATIONS
        + """
        void pango_layout_set_width(void *,int);
        void pango_layout_set_wrap(void *,int);
        void pango_layout_set_spacing(void *,int);
    """
    )
    return f, f.dlopen("libpangocairo-1.0.so.0")


def _extent(f, p, unit):
    boxes = []
    for x, y, font, _, string, _ in unit:
        r = f.new("Rect *")
        p.pango_glyph_string_extents(string, font, r, f.NULL)
        if min(r.width, r.height) > 0:
            boxes.append(
                (
                    (x + r.x) // s.UNIT,
                    (y + r.y) // s.UNIT,
                    (x + r.x + r.width + s.UNIT - 1) // s.UNIT,
                    (y + r.y + r.height + s.UNIT - 1) // s.UNIT,
                )
            )
    if not boxes:
        return None
    a, b, c, d = zip(*boxes)
    return min(a) - 3, min(b) - 3, max(c) + 3, max(d) + 3


def _one(f, p, unit, left, top, w, h):
    bounds = _extent(f, p, unit)
    if bounds is None:
        # A one-pixel white position keeps the order of inkless clusters.
        x = max(0, min(w - 1, unit[0][0] // s.UNIT - left))
        y = max(0, min(h - 1, unit[0][1] // s.UNIT - top))
        return (x, y, x + 1, y + 1), np.zeros((1, 1), dtype=np.uint8)
    x, y, a, b = bounds
    if x < left or a > left + w or y < top or b > top + h:
        raise s.UnavailableOutline("Cluster outside paragraph")
    surf, cr = s.surface(p, a - x, b - y)
    try:
        s.draw(f, p, cr, unit, x, y)
        data = s.pixels(f, p, surf, a - x, b - y)
    finally:
        p.cairo_destroy(cr)
        p.cairo_surface_destroy(surf)
    return (x - left, y - top, a - left, b - top), data


@dataclass(frozen=True)
class Paragraph:
    ink: Folio
    width: int
    height: int

    @property
    def fingerprint(self):
        k = sha256(b"positioned/1" + struct.pack("<II", self.width, self.height))
        for g in self.ink.cells:
            k.update(struct.pack("<4I", *g.box))
            k.update(bytes.fromhex(g.digest))
        return k.hexdigest()

    def image(self):
        if min(self.width, self.height) < 1 or self.width * self.height > 4000000:
            raise ValueError("Invalid page extent")
        result = np.zeros((self.height, self.width), dtype=np.int32)
        for g in self.ink.cells:
            x, y, a, b = g.box
            if not (
                0 <= x < a <= self.width
                and 0 <= y < b <= self.height
                and (a - x, b - y) == (g.width, g.height)
            ):
                raise ValueError("Corrupt position")
            tile = g.pixels()
            if np.any(tile[:, :, 3] != 255) or np.any(
                tile[:, :, 0, None] != tile[:, :, 1:3]
            ):
                raise ValueError("Expected opaque grey ink")
            result[y:b, x:a] += 255 - tile[:, :, 0]
        if result.max() > 255:
            raise ValueError("Overlapping ink exceeds coverage")
        return Image.fromarray((255 - result).astype(np.uint8)).convert("RGB")


def assign(target, parts):
    """Conserve A8 coverage and minimise worst prefix error at every pixel."""
    if target.ndim != 2 or target.dtype != np.uint8 or not 0 < len(parts) <= LIMIT:
        raise ValueError("Expected a byte plane and at least one cluster")
    whole = np.zeros(target.shape, np.int64)
    for (x, y, a, b), part in parts:
        if not (
            0 <= x < a <= target.shape[1]
            and 0 <= y < b <= target.shape[0]
            and part.dtype == np.uint8
            and part.shape == (b - y, a - x)
        ):
            raise ValueError("Invalid cluster coverage")
        whole[y:b, x:a] += part
    if np.any((target > 0) & (whole == 0)):
        raise s.UnavailableOutline("A printed stroke has no contributing glyph")
    joins = int(np.count_nonzero(whole != target))
    np.maximum(whole, 1, out=whole)
    covered = np.zeros_like(whole)
    cells = []
    for box, part in parts:
        x, y, a, b = box
        u = covered[y:b, x:a]
        z = target[y:b, x:a]
        q = whole[y:b, x:a]
        prev = (2 * u * z + q) // (2 * q)
        u += part
        share = (2 * u * z + q) // (2 * q) - prev
        tile = Image.fromarray((255 - share).astype(np.uint8))
        cells.append(Glyph.from_image(tile, box=box))
    packet = Paragraph(Folio(tuple(cells)), target.shape[1], target.shape[0])
    if not np.array_equal(np.asarray(packet.image())[:, :, 0], 255 - target):
        raise ArithmeticError("Incomplete ink")
    return packet, joins


def shape(text):
    if not isinstance(text, str) or not 0 < len(text) <= LIMIT or "\x00" in text:
        raise ValueError("Use a bounded nonempty field")
    src = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    raw = src.encode("utf-8")
    f, p = _api()
    tmp, cr = s.surface(p, 1, 1)
    layout = p.pango_cairo_create_layout(cr)
    desc = p.pango_font_description_new()
    try:
        p.pango_font_description_set_family(desc, FONT.encode())
        p.pango_font_description_set_absolute_size(desc, PX * s.UNIT)
        p.pango_layout_set_font_description(layout, desc)
        p.pango_layout_set_width(layout, WIDTH * s.UNIT)
        p.pango_layout_set_wrap(layout, 2)  # PANGO_WRAP_WORD_CHAR
        p.pango_layout_set_spacing(layout, 4 * s.UNIT)
        p.pango_layout_set_text(layout, raw, len(raw))
        missing = p.pango_layout_get_unknown_glyphs_count(layout)
        if missing:
            raise s.UnavailableOutline("No font for one or more glyphs")
        mapping, fonts, count = s.pieces(f, p, layout, raw)
        offsets, units, graphemes = s.ordered(src, mapping)
        r = f.new("Rect *")
        p.pango_layout_get_pixel_extents(layout, r, f.NULL)
        left, top, w, h = (
            r.x - BORDER,
            r.y - BORDER,
            r.width + 2 * BORDER,
            r.height + 2 * BORDER,
        )
        plane, pen = s.surface(p, w, h)
        try:
            p.cairo_move_to(pen, -left, -top)
            p.pango_cairo_show_layout(pen, layout)
            target = s.pixels(f, p, plane, w, h)
        finally:
            p.cairo_destroy(pen)
            p.cairo_surface_destroy(plane)
        if not target.any() and not src.isspace():
            raise s.UnavailableOutline("No visible strokes")
        # units arrive in logical order. Boxes carry the visual order.
        parts = [_one(f, p, unit, left, top, w, h) for unit in units]
        result, joins = assign(target, parts)
        return result, dict(
            clusters=len(units),
            fonts=fonts,
            joins=joins,
            glyphs=count,
            graphemes=graphemes,
            rtl=sum(any(e[-1] for e in u) for u in units),
        )
    finally:
        p.pango_font_description_free(desc)
        p.g_object_unref(layout)
        p.cairo_destroy(cr)
        p.cairo_surface_destroy(tmp)
