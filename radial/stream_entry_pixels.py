"""Pixel interfaces for dictionary lookup and exact, editable source citations."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from .stream_exchange import loads, dumps, MAGIC
from .stream_folio import Folio, Glyph, size_ok, png
from .stream_entry_vision import H, W, WORDS

BOLD = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
OTHER = Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf")
FORMS = ("type", "photo", "stream")


def upright(data):
    if isinstance(data, Image.Image):
        src = data
    elif isinstance(data, bytes):
        src = Image.open(BytesIO(data))
    else:
        raise TypeError("Supply an image or its encoded bytes")
    if not size_ok(*src.size):
        raise ValueError("Please use a smaller image")
    return ImageOps.exif_transpose(src).convert("RGBA")


def gray(im):
    if im.mode == "RGBA":
        white = Image.new("L", im.size, 255)
        white.paste(im.convert("L"), mask=im.getchannel("A"))
        return white
    return im.convert("L")


def cut(im, box):
    x, y, r, b = tuple(
        round(max(0.0, min(1.0, float(v))) * n) for v, n in zip(box, im.size * 2, strict=True)
    )
    if x >= r or y >= b:
        raise ValueError("Empty image region")
    return x, y, r, b


def canvas(page):
    if min(page.size) < 192:
        raise ValueError("A full-size upright page is needed")
    return np.asarray(gray(page).resize((W, H), Image.Resampling.LANCZOS))


def typeset(text, face=BOLD, *, separated=False):
    if not isinstance(text, str) or not re.fullmatch("[a-zA-Z]{3,18}", text):
        raise ValueError("Supply one English word of 3–18 letters")
    font = ImageFont.truetype(str(face), 48)

    def render(part):
        im = Image.new("L", (max(12, round(font.getlength(part))) + 10, 76), 255)
        ImageDraw.Draw(im).text((5, 55), part, font=font, anchor="ls", fill=0)
        return im

    if separated:
        return Folio(tuple(Glyph.from_image(render(c), method="query") for c in text.lower()))
    return render(text.lower())


def compose(folio):
    """Concatenate opaque drawings in order. No text or label is consulted."""
    if not isinstance(folio, Folio) or not 1 <= len(folio) <= 64:
        raise ValueError("Use up to 64 marks in one query")
    w = sum(c.width for c in folio.cells)
    h = max(c.height for c in folio.cells)
    if not size_ok(w, h):
        raise ValueError("Query is too long")
    row = Image.new("L", (w, h), 255)
    x = 0
    for g in folio.cells:
        row.paste(gray(g.original()), (x, (h - g.height) // 2))
        x += g.width
    return row


def photo(text):
    im = typeset(text, OTHER)
    im = im.rotate(1.35, Image.Resampling.BICUBIC, expand=True, fillcolor=255)
    tmp = BytesIO()
    im.save(tmp, format="JPEG", quality=58)
    return tmp.getvalue()


def input_image(value, joint=None):
    if isinstance(value, str):
        return typeset(value)
    if isinstance(value, bytes) and value.startswith(MAGIC):
        if joint is None:
            raise ValueError("An alphabet must authenticate .eqg")
        value = joint.read(loads(value, joint)).cells
    if isinstance(value, Folio):
        return compose(value)
    return gray(upright(value))


def normalize(im):
    """Light/dark, margins and uneven word widths map to a fixed visual field."""
    u = np.asarray(gray(im))
    if u.size == 0:
        raise ValueError("Empty word")
    inv = (255 - u if np.median(u) > 127 else u).copy()
    peak = float(inv.max())
    if peak < 35:
        return np.zeros(WORDS, np.uint8)
    mask = inv >= max(0.37 * peak, 50)
    xx = np.nonzero(mask.sum(0) >= max(1, int(0.045 * mask.shape[0])))[0]
    yy = np.nonzero(mask.sum(1) >= max(1, int(0.01 * mask.shape[1])))[0]
    if not len(xx) or not len(yy):
        return np.zeros(WORDS, np.uint8)
    x1, y1, x2, y2 = xx[0], yy[0], xx[-1] + 1, yy[-1] + 1
    glyphs = inv[y1:y2, x1:x2]
    h, w = WORDS
    resized = cv2.resize(
        glyphs, (w - 4, h - 6), interpolation=cv2.INTER_AREA if glyphs.shape[0] > h else cv2.INTER_LINEAR
    )
    result = np.zeros((h, w), np.uint8)
    result[3:-3, 2:-2] = cv2.convertScaleAbs(resized, alpha=255.0 / max(peak, 90))
    return result


def band(im, box, dx=0.0, dy=0.0, dw=0.0, dh=0.0):
    """Keep the first printed line, excluding the lower pronunciation when present."""
    x, y, r, b = box
    return im.crop(
        cut(
            im,
            (
                x - 0.0025 + dx,
                y - 0.001 + dy,
                r + 0.0025 + dx + dw,
                y + min(0.016, max(0.011, b - y)) + 0.0005 + dy + dh,
            ),
        )
    )


def interval(mask):
    values = np.diff(np.pad(mask.astype("i1"), (1, 1)))
    return list(zip(np.nonzero(values == 1)[0], np.nonzero(values == -1)[0], strict=True))


def cuts(img):
    """Segment a rectangle without losing a single pixel, including spaces.

    The boundaries approximate mark groups. A touching run can occupy several
    boxes and a detached stroke can occupy a box alone. The original plane is
    recovered exactly even when these groupings are wrong.
    """
    m = np.asarray(gray(img)) < 160
    hh, ww = m.shape
    row = m.sum(axis=1)
    lines = [
        (int(a), int(b))
        for a, b in interval((row >= max(1, ww // 650)) & (row < 0.90 * ww))
        if b - a >= 2
    ]
    if not lines or len(lines) > 128:
        yield 0, (0, 0, ww, hh)
        return
    bounds = [0] + [(b + c) // 2 for (_, b), (c, _) in zip(lines, lines[1:])] + [hh]
    for i, (a, b) in enumerate(lines):
        y, e = bounds[i : i + 2]
        col = m[a:b].sum(axis=0)
        spans = interval(col > 0)
        if not spans:
            yield i, (0, y, ww, e)
            continue
        cap = max(1, min(256, 8192 // len(lines)))
        if len(spans) > cap:
            yield i, (0, y, ww, e)
            continue
        edges = [(int(z) + int(x)) // 2 for (_, z), (x, _) in zip(spans, spans[1:])]
        approx = max(6, b - a)
        for x1, x2 in spans:
            p = int(x1)
            while x2 - p > 1.38 * approx and len(edges) < cap - 1:
                lo = p + int(0.55 * approx)
                hi = min(int(x2), p + int(1.27 * approx))
                where = np.arange(lo, hi)
                if not len(where):
                    break
                costs = col[where] + 0.15 * np.abs(where - (p + 0.9 * approx))
                p = int(where[costs.argmin()])
                edges.append(p)
        xx = [0, *sorted(set(edges)), ww]
        for left, r in zip(xx, xx[1:]):
            if left < r:
                yield i, (int(left), y, int(r), e)


def mosaic(cells, boxes, size):
    """Lossless inverse for a page fragment, with explicit bounds and overlap checks."""
    if len(cells) != len(boxes) or not size_ok(*size):
        raise ValueError("Invalid geometry")
    out = Image.new("RGBA", tuple(size))
    coverage = np.zeros((size[1], size[0]), bool)
    for g, (x, y, r, b) in zip(cells.cells, boxes, strict=True):
        if (
            not (0 <= x < r <= size[0] and 0 <= y < b <= size[1])
            or (r - x, b - y) != (g.width, g.height)
            or coverage[y:b, x:r].any()
        ):
            raise ValueError("Damaged or overlapping fragment")
        coverage[y:b, x:r] = True
        out.paste(g.original(), (x, y))
    if not coverage.all():
        raise ValueError("Missing source pixels")
    return out


@dataclass(frozen=True)
class Region:
    bounds: tuple
    cells: Folio
    boxes: tuple

    @classmethod
    def select(cls, page, bounds):
        x, y, r, b = bounds
        if not (0 <= x < r <= page.width and 0 <= y < b <= page.height):
            raise ValueError("Selection outside the page")
        image = page.crop(bounds)
        spans = tuple(cuts(image))
        boxes = tuple(t for line, t in spans)
        return cls(
            tuple(bounds),
            Folio(
                tuple(
                    Glyph.from_image(
                        image.crop(t),
                        box=(x + t[0], y + t[1], x + t[2], y + t[3]),
                        line=line,
                        method="entry",
                    )
                    for line, t in spans
                )
            ),
            boxes,
        )

    @property
    def size(self):
        x, y, r, b = self.bounds
        return (r - x, b - y)

    def image(self):
        return mosaic(self.cells, self.boxes, self.size)

    def exchange(self, joint):
        wire = dumps(joint.encode(self.cells))
        replay = joint.read(loads(wire, joint)).cells
        if replay.fingerprint != self.cells.fingerprint:
            raise RuntimeError("A drawing changed in transit")
        return wire

    def save(self, folder, joint):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "answer.eqg").write_bytes(self.exchange(joint))
        (folder / "answer.png").write_bytes(png(self.image()))
