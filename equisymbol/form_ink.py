"""Visual form requests. Text is used at the paint boundary only."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from radial.stream_folio import Glyph, Folio, size_ok, png

TYPE = ("sans", "serif")


def font_path(face):
    if face not in TYPE:
        raise ValueError(face)
    return Path("/usr/share/fonts/opentype/noto") / f"Noto{face.title()}CJK-Regular.ttc"


@lru_cache(maxsize=2)
def font(face):
    return ImageFont.truetype(str(font_path(face)), 26, index=0, layout_engine=ImageFont.Layout.BASIC)


def print_name(text, face="sans"):
    line = " ".join(text.split())
    if not line or len(line) > 4096:
        raise ValueError("Empty or excessively long question")
    style = font(face)
    a, b, c, d = style.getbbox(line)
    if c - a > 125000:
        raise ValueError("Query too long")
    paper = Image.new("L", (max(1, c - a) + 6, max(1, d - b) + 6), 255)
    ImageDraw.Draw(paper).text((3 - a, 3 - b), line, font=style, fill=0)
    return png(paper)


def picture(data):
    if not isinstance(data, bytes):
        raise TypeError("Expected a PNG or JPEG, an image, a glyph stream or typed field name")
    with Image.open(BytesIO(data)) as im:
        if im.format not in ("JPEG", "PNG") or not size_ok(*im.size):
            raise ValueError("Unsupported document image")
        if im.mode not in ("RGB", "L", "CMYK") and ("A" in im.mode or "transparency" in im.info):
            out = Image.new("RGB", im.size, "white")
            img = im.convert("RGBA")
            out.paste(img, (0, 0), img)
            return out
        return im.convert("RGB")


def compose(stream):
    if not stream.cells:
        raise ValueError("Empty stream")
    h = max(x.height for x in stream.cells)
    w = sum(x.width for x in stream.cells)
    if not size_ok(w, h):
        raise ValueError("Oversized stream")
    out = Image.new("RGB", (w, h), "white")
    x = 0
    for cell in stream.cells:
        p = Image.frombytes("RGBA", (cell.width, cell.height), cell.rgba)
        out.paste(p, (x, (h - cell.height) // 2), p)
        x += cell.width
    return out


def query(source, face="sans"):
    if isinstance(source, str):
        source = print_name(source, face)
    if isinstance(source, Folio):
        return compose(source)
    if isinstance(source, Image.Image):
        return picture(png(source))
    return picture(source)


def quote(page, box):
    """Return the original rectangle as one unencoded glyph. Never redraw a value."""
    a, b, c, d = map(int, box)
    if not 0 <= a < c <= page.width or not 0 <= b < d <= page.height:
        raise ValueError("Outside page")
    im = page.crop((a, b, c, d)).convert("RGBA")
    return Folio((Glyph(c - a, d - b, im.tobytes(), box=(a, b, c, d)),))


def spatial(a, b):
    """Intersection, area a and area b of half-open boxes."""
    x0, y0, x1, y1 = a
    u0, v0, u1, v1 = b
    overlap = max(0, min(x1, u1) - max(x0, u0)) * max(0, min(y1, v1) - max(y0, v0))
    return overlap, (x1 - x0) * (y1 - y0), (u1 - u0) * (v1 - v0)


def iou(a, b):
    r, s, t = spatial(a, b)
    return r / (s + t - r) if s + t > r else 0.0


def layout(page):
    tile = np.array(page.convert("L").resize((32, 32), Image.Resampling.BOX), np.float64).ravel()
    v = tile - tile.mean()
    length = np.linalg.norm(v)
    return v / length if length else np.zeros_like(v)
