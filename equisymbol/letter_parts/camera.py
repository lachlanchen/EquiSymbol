"""Line detection, optical recognition and a reversible, spatial source trail.

This module sees only the pixels of a field. No question identifiers, desired
answers, word boxes, font names or page metadata enter either camera.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import math
from PIL import Image, ImageOps
import numpy as np
import torch
from radial.stream_folio import Glyph, Folio
from equisymbol.paired_stream import PairedStrip
from . import alphabet as a, eye, marks

MARGIN = 10
HEIGHT = 26
STRETCH = 1.27
MAX_WIDTH = 4096


class Unreadable(ValueError):
    """The current horizontal print interface cannot process this field."""


def picture(page):
    if isinstance(page, bytes):
        if len(page) > 16 << 20:
            raise Unreadable("Use a picture up to 16 MiB")
        with Image.open(BytesIO(page)) as img:
            return picture(img)
    if not isinstance(page, Image.Image):
        raise TypeError("Give a picture or its bytes")
    w, h = page.size
    if min(w, h) < 2 or max(w, h) > 16384 or w * h > 16000000:
        raise Unreadable("Use a picture up to 16 megapixels")
    copy = ImageOps.exif_transpose(page).convert("RGBA")
    if copy.getextrema()[-1] != (255, 255):
        cover = Image.new("RGBA", copy.size, "white")
        cover.alpha_composite(copy)
        copy = cover
    return copy


def ink(photo):
    # A robust light and dark endpoint also accommodates dark-mode type.
    grey = np.asarray(photo.convert("L"))
    hist = np.bincount(grey.ravel(), minlength=256)
    cumulative = hist.cumsum()
    low, mid, high = map(
        int, np.searchsorted(cumulative, np.array([0.001, 0.5, 0.999]) * grey.size)
    )
    if high - low < 18:
        raise Unreadable("No legible contrast")
    table = (np.arange(256, dtype=np.float32) - low) * (255 / (high - low))
    if mid - low >= high - mid:
        table = 255 - table
    return np.clip(table, 0, 255).round().astype(np.uint8)[grey]


def runs(binary):
    flags = np.diff(np.pad(np.asarray(binary, dtype=np.int8), (1, 1)))
    return list(
        zip(
            np.flatnonzero(flags == 1).tolist(),
            np.flatnonzero(flags == -1).tolist(),
            strict=True,
        )
    )


def bands(img):
    # Find the main rows. Attach a detached accent to the nearest plausible
    # body before resizing. Keep every horizontal component of an accepted row.
    strokes = img >= 48
    raw = runs(strokes.any(axis=1))
    if not raw or len(raw) > 512:
        raise Unreadable("No bounded set of text lines")
    heights = [b - t for t, b in raw]
    scale = float(np.percentile(heights, 80))
    large = [i for i, h in enumerate(heights) if h >= max(3, 0.44 * scale)]
    if not large:
        raise Unreadable("The text is too small")
    span = {i: list(raw[i]) for i in large}
    for j, (top, bottom) in enumerate(raw):
        if j in span:
            continue
        dist, i = min((max(top - raw[i][1], raw[i][0] - bottom), i) for i in large)
        if dist <= max(3, round(0.36 * scale)):
            span[i] = [min(top, span[i][0]), max(bottom, span[i][1])]
        elif bottom - top >= 3:
            span[j] = [top, bottom]
    out = []
    for y, b in sorted(span.values()):
        cols = np.flatnonzero(strokes[y:b].any(axis=0))
        if len(cols):
            if out and y < out[-1][3]:
                raise Unreadable("Overlapping line estimates")
            out.append((int(cols[0]), y, int(cols[-1]) + 1, b))
    if not out:
        raise Unreadable("No visible line")
    return out


def resolve(photo):
    data = ink(photo)
    regions = bands(data)
    results = []
    total = 0
    for left, top, right, bottom in regions:
        body = data[top:bottom, left:right]
        height = bottom - top
        width = max(3, round(body.shape[1] * HEIGHT * STRETCH / height))
        span = math.ceil((width + 2 * MARGIN) / 16) * 16
        total += span
        if span > MAX_WIDTH or total > 131072:
            raise Unreadable("Line too long for this camera")
        patch = Image.fromarray(body).resize((width, HEIGHT), Image.Resampling.BILINEAR)
        inp = np.zeros((32, span), dtype=np.uint8)
        inp[3 : 3 + HEIGHT, MARGIN : MARGIN + width] = np.asarray(patch)
        results.append((inp, width, body))
    return regions, results


def partition(body, width, path):
    h, w = body.shape
    if not path or w < len(path):
        raise Unreadable("Unable to place each reading on the original line")
    # Approximate optical centre at stride four. Use a valley between adjacent
    # frames if present, with a monotone one-pixel minimum for every mark.
    centres = [(2 * (beg + end - 1) + 0.5 - MARGIN) * w / width for _, beg, end in path]
    dens = body.astype(np.float32).mean(axis=0) / 255
    price = (dens[:-1] + dens[1:]) * 0.5
    cuts = [0]
    for i in range(1, len(path)):
        position = 0.5 * (centres[i - 1] + centres[i])
        radius = max(1, 0.26 * h)
        start = cuts[-1] + 1
        end = w - (len(path) - i)
        left = max(start, min(end, math.floor(position - radius)))
        right = max(left, min(end, math.ceil(position + radius)))
        candidates = np.arange(left, right + 1)
        err = ((candidates - position) / radius) ** 2 + 0.98 * price[candidates - 1]
        cuts.append(int(candidates[err.argmin()]))
    cuts.append(w)
    if any(x >= y for x, y in zip(cuts, cuts[1:])):
        raise Unreadable("Empty proposed crop")
    return cuts


@dataclass(frozen=True)
class Capture:
    stream: PairedStrip
    regions: tuple
    cuts: tuple
    paths: tuple
    source: str
    size: tuple

    def metadata(self):
        return dict(
            image=self.source,
            size=self.size,
            regions=self.regions,
            cuts=self.cuts,
            frames=self.paths,
        )


def witness(photo, stream, cuts):
    if len(cuts) != len(stream):
        raise ValueError("Missing source locations")
    assigned = 0
    w, h = photo.size
    for pos, cell in zip(cuts, stream.original.cells, strict=True):
        if pos is None:
            if cell != marks.palette().glyphs[" "]:
                raise ValueError("Missing original for a visible mark")
            continue
        left, y, right, bottom = pos
        if not (0 <= left < right <= w and 0 <= y < bottom <= h):
            raise ValueError("Source location outside image")
        src = photo.crop(pos)
        if src.size != (cell.width, cell.height) or src.tobytes() != cell.rgba:
            raise ValueError("Changed crop")
        assigned += 1
    return assigned


class Camera:
    def __init__(self, net):
        self.net = net.eval()
        self.device = next(net.parameters()).device

    @torch.inference_mode()
    def __call__(self, page):
        original = picture(page)
        regions, lines = resolve(original)
        data = []
        pixels = []
        all_cuts = []
        records = []
        blank = a.IDS[" "]
        bank = marks.palette()
        for box, (x, width, body) in zip(regions, lines, strict=True):
            v = self.net(torch.from_numpy(x[None]).to(self.device))[0]
            if not v.isfinite().all():
                raise ArithmeticError("Nonfinite frame")
            seq = eye.collapse(v.argmax(-1).tolist())
            while seq and seq[-1][0] == blank:
                seq.pop()
            while seq and seq[0][0] == blank:
                seq.pop(0)
            if not seq:
                raise Unreadable("Empty line reading")
            record = dict(resized=width, frames=len(v), decisions=seq)
            records.append(record)
            cuts = partition(body, width, seq)
            x0, y, _, b = box
            if data:
                data.append(blank)
                pixels.append(bank.glyphs[" "])
                all_cuts.append(None)
            if len(data) + len(seq) > 4096:
                raise Unreadable("More than 4096 marks")
            for (k, _, _), a0, a1 in zip(seq, cuts[:-1], cuts[1:], strict=True):
                coord = (x0 + a0, y, x0 + a1, b)
                data.append(k)
                all_cuts.append(coord)
                pixels.append(Glyph.from_image(original.crop(coord)))
        word = bank.emit(data, Folio(tuple(pixels)))
        witness(original, word, all_cuts)
        return Capture(
            word,
            tuple(regions),
            tuple(all_cuts),
            tuple(records),
            sha256(original.tobytes()).hexdigest(),
            original.size,
        )
