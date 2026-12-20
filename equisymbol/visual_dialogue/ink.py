"""A print path with removable labels. Each input cell survives in an editable packet.

The renderer only works on unlabelled rectangles. In particular it must be
possible to photograph a question or insert a new mark with no character name.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import regex
from PIL import Image, ImageFont, ImageOps

from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph
from radial.stream_raster import special

FONT_HOME = Path("/usr/share/fonts")
FACES = (
    ("opentype/noto/NotoSansCJK-Regular.ttc", 2),
    ("opentype/noto/NotoSerifCJK-Regular.ttc", 2),
    ("truetype/hanazono/HanaMinA.ttf", 0),
    ("truetype/hanazono/HanaMinB.ttf", 0),
    ("truetype/dejavu/DejaVuSans.ttf", 0),
    ("truetype/noto/NotoSansDevanagari-Regular.ttf", 0),
    ("truetype/noto/NotoNaskhArabic-Regular.ttf", 0),
)
WHITE = (255, 255, 255)
LINE = Glyph.from_image(Image.fromarray(special()["\n"]))
MAX_PIXELS = 32_000_000


@lru_cache(maxsize=14)
def face(index, shaped=False):
    name, slot = FACES[index]
    font = ImageFont.truetype(
        str(FONT_HOME / name),
        28,
        slot,
        layout_engine=ImageFont.Layout.RAQM if shaped else ImageFont.Layout.BASIC,
    )
    from fontTools.ttLib import TTFont

    with TTFont(FONT_HOME / name, fontNumber=slot, lazy=True) as ft:
        mapped = frozenset(k for k, v in ft.getBestCmap().items() if v != ".notdef")
    return font, mapped


# Select a cluster before painting. Splitting a joining run into letters
# changes its shapes. Keep the entire run as a single anonymous picture.
CLUSTERS = regex.compile(
    r"[\p{Script=Arabic}\p{Script=Hebrew}\p{M}]+(?: [\p{Script=Arabic}\p{Script=Hebrew}\p{M}]+)*|[\p{Script=Devanagari}]+|\X"
)


@lru_cache(maxsize=32768)
def face_index(c, serif=False):
    if c.isspace():
        return int(serif)
    order = (int(serif), 1 - int(serif), 4, 5, 6, 2, 3)
    if 0x600 <= ord(c[0]) <= 0x8FF:
        order = (6, 4)
    return next((i for i in order if all(ord(mark) in face(i)[1] for mark in c)), None)


def supported(text, serif=False):
    return (
        isinstance(text, str)
        and bool(text.strip())
        and all(face_index(c, serif) is not None for c in set(CLUSTERS.findall(text)))
    )


@lru_cache(maxsize=8192)
def letter(c, serif=False):
    if c in ("\n", "\r", "\r\n", "\u2028", "\u2029"):
        return LINE.anonymous()
    if c.isspace():
        return Glyph.from_image(Image.new("L", (32 if c in "\t\u3000" else 8, 44), 255))
    i = face_index(c, serif)
    if i is None:
        raise ValueError(
            f"Cluster beginning with U+{ord(c[0]):04X} needs a picture of the mark"
        )
    font = face(i, len(c) > 1 or i in (5, 6))[0]
    mask, (x, top) = font.getmask2(c, mode="L", anchor="ls")
    w, h = mask.size
    x0 = min(0, x)
    end = max(round(font.getlength(c)), x + w)
    y = 32 + top
    if not w or not h or end <= x0:
        raise ValueError(f"No ink for U+{ord(c[0]):04X}")
    out = Image.new("L", (end - x0, max(44, y + h) - min(0, y)), 255)
    out.paste(
        0,
        (x - x0, max(0, y), x - x0 + w, max(0, y) + h),
        Image.frombytes("L", (w, h), bytes(mask)),
    )
    return Glyph.from_image(out)


def typeset(value, serif=False):
    if isinstance(value, Pieces):
        value = value.text
    if not isinstance(value, str) or not value.strip() or not 1 <= len(value) <= 8192:
        raise ValueError("Use a nonempty request up to 8192 characters")
    return Folio(tuple(letter(c, serif) for c in CLUSTERS.findall(value)))


@lru_cache(maxsize=10000)
def shape(w, h, rgba):
    """Projected glyph only. The answer packet retains the full rectangle."""
    if (w, h) == (32, 32) and rgba == LINE.rgba:
        return None, True
    tile = Image.frombytes("RGBA", (w, h), rgba)
    g = Image.new("RGB", (w, h), WHITE)
    g.paste(tile, mask=tile.getchannel("A"))
    if h > 68 or h < 24:
        target = min(864, max(1, round(44 * w / h)))
        g = g.resize((target, 44), Image.Resampling.LANCZOS)
    if g.width > 928:
        g.thumbnail((928, 68), Image.Resampling.LANCZOS)
    if g.getextrema() == ((255, 255),) * 3:
        return Image.new("RGB", (min(18, g.width), g.height), WHITE), True
    return g, False


def compose(folio, width=928):
    """Wrap from visible whitespace, without consulting character metadata."""
    if (
        not isinstance(folio, Folio)
        or not 1 <= len(folio) <= 8192
        or sum(g.width * g.height for g in folio.cells) > MAX_PIXELS
        or not 256 <= width <= 2048
    ):
        raise ValueError("Use a nonempty glyph strip of at most 32 megapixels")
    rows = []
    line = []
    x = 0
    last = 0

    def wrap(n):
        nonlocal line, x, last
        rows.append(line[:n])
        line = line[n:]
        last = 0
        x = sum(g.width for g in line)

    for cell in folio.cells:
        # Unbounded photographs do not belong in the print cache.
        fn = shape if cell.width * cell.height <= 4096 else shape.__wrapped__
        tile, gap = fn(cell.width, cell.height, cell.rgba)
        if tile is None:
            wrap(len(line))
            continue
        if tile.width > width:
            tile = tile.resize(
                (width, max(1, round(tile.height * width / tile.width))),
                Image.Resampling.LANCZOS,
            )
        if line and x + tile.width > width:
            wrap(
                last
                if last and sum(k.width for k in line[last:]) < width // 3
                else len(line)
            )
            if x + tile.width > width:
                wrap(len(line))
        x += tile.width
        line.append(tile)
        if gap:
            last = len(line)
    if line or not rows:
        wrap(len(line))
    w = max(128, 32 + max(sum(g.width for g in r) for r in rows))
    sizes = [max([44] + [g.height for g in line]) for line in rows]
    h = max(96, 32 + sum(sizes))
    if w * h > MAX_PIXELS or max(w, h) > 16384:
        raise ValueError("Split this long surface")
    out = Image.new("RGB", (w, h), WHITE)
    y = 16
    for line, lh in zip(rows, sizes, strict=True):
        x = 16
        for g in line:
            out.paste(g, (x, y + (lh - g.height) // 2))
            x += g.width
        y += lh
    return out


def photo(data):
    try:
        return _photo(data)
    except (Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise ValueError("Use one readable JPEG, PNG or WebP picture") from e


def _photo(data):
    if not isinstance(data, bytes) or not 0 < len(data) <= 32 << 20:
        raise ValueError("Expected one image up to 32 MiB")
    with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as src:
        if (
            getattr(src, "n_frames", 1) != 1
            or src.width * src.height > MAX_PIXELS
            or max(src.size) > 16384
            or min(src.size) < 1
        ):
            raise ValueError("Use a single picture of at most 32 megapixels")
        raw = ImageOps.exif_transpose(src).convert("RGBA")
        out = Image.new("RGB", raw.size, WHITE)
        out.paste(raw, mask=raw.getchannel("A"))
    return out


def snapshot(value, *, serif=False, damage=0):
    if isinstance(value, bytes):
        im = photo(value)
    elif isinstance(value, Folio):
        im = compose(value)
    else:
        im = compose(typeset(value, serif))
    if damage:
        # Mild illumination gradient, tilt, resampling and JPEG. Never crop off text.
        im = im.rotate(
            (1 - 2 * (damage % 2)) * (0.35 + 0.14 * (damage % 6)),
            Image.Resampling.BICUBIC,
            expand=True,
            fillcolor=WHITE,
        )
        p = (
            Image.linear_gradient("L")
            .resize(im.size)
            .point(lambda k: round(205 + 45 * k / 255))
        )
        im = Image.composite(im, Image.new("RGB", im.size, (226, 218, 191)), p)
        buf = BytesIO()
        im.save(buf, format="JPEG", quality=55 + damage % 26)
        im = photo(buf.getvalue())
    w, h = im.size
    box = max(1, 64 - w, 64 - h, (w + 95) // 96 - h, (h + 95) // 96 - w)
    if box > 1:
        padded = (max(64, w, (h + 95) // 96), max(64, h, (w + 95) // 96))
        if padded[0] * padded[1] > MAX_PIXELS:
            raise ValueError("Use a less elongated picture")
        im = ImageOps.pad(im, padded, color=WHITE, method=Image.Resampling.LANCZOS)
    return im


def visual_hash(img):
    from hashlib import sha256
    import struct

    return sha256(
        struct.pack("<II", *img.size) + np.asarray(img.convert("RGB")).tobytes()
    ).hexdigest()
