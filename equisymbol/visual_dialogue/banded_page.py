"""Editable large pages. Band edges are transport boundaries only.

Detect local glyphs inside bounded rectangles. Let the vision trunk see the
entire reconstructed page at once, without a seam, region transcript or OCR
substitution. The page can be reopened from its original positioned streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json

from PIL import Image, ImageOps
from radial.stream_folio import png

from . import ink, layout, reading, shared_reader

AREA = 64_000_000
SIDE = 16384
PIECE = 5_000_000
PARTS = 20
INDEX = "bands.json"


def bounds(w, h):
    if min(w, h) < 1 or max(w, h) > SIDE or w * h > AREA:
        raise ValueError(
            "Use a single page up to 64 megapixels and 16,384 pixels per side"
        )


def composite(image):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    out = Image.new("RGB", rgba.size, ink.WHITE)
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


@dataclass(frozen=True, slots=True)
class Strips:
    layers: tuple[reading.Input, ...]

    def __post_init__(self):
        if not isinstance(self.layers, tuple) or not 1 <= len(self.layers) <= PARTS:
            raise ValueError("Invalid number of page bands")
        if any(not isinstance(x, reading.Input) or x.page is None for x in self.layers):
            raise ValueError("Every band must have coordinates")
        bounds(*self.size)
        for layer in self.layers:
            w, h = layer.page.size
            if self.size[0] != w or w * h > PIECE:
                raise ValueError("Inconsistent band geometry")

    @property
    def size(self):
        return self.layers[0].page.size[0], sum(x.page.size[1] for x in self.layers)

    @property
    def page(self):
        return tuple(s.page for s in self.layers)

    @property
    def glyphs(self):
        return tuple(s.glyphs for s in self.layers)

    @property
    def positions(self):
        y0 = 0
        line = 0
        found = []
        for band in self.layers:
            for p in band.positions:
                left, t, r, b = p.box
                found.append(
                    layout.Place((left, y0 + t, r, y0 + b), p.line + line, p.score)
                )
            y0 += band.page.size[1]
            line += 1 + max((p.line for p in band.positions), default=-1)
        return tuple(found)

    def picture(self):
        image = Image.new("RGB", self.size)
        y = 0
        for band in self.layers:
            image.paste(band.picture(), (0, y))
            y += band.page.size[1]
        return image

    def spelling(self):
        return None

    def lexical(self, tokenizer):
        return None

    def inspect(self):
        return dict(
            positioned=True,
            size=self.size,
            regions=len(self.positions),
            heights=[s.page.size[1] for s in self.layers],
        )

    def replace(self, index, mark):
        if isinstance(index, int) and not isinstance(index, bool) and index >= 0:
            for i, b in enumerate(self.layers):
                if index < len(b.glyphs):
                    return Strips(
                        self.layers[:i]
                        + (b.replace(index, mark),)
                        + self.layers[i + 1 :]
                    )
                index -= len(b.glyphs)
        raise ValueError("Choose a glyph within the page")

    def assets(self):
        items = {
            f"band-{i:02d}/{name}": raw
            for i, b in enumerate(self.layers)
            for name, raw in b.assets().items()
        }
        meta = dict(
            version="bands/1",
            count=len(self.layers),
            rgb=ink.visual_hash(self.picture()),
        )
        return items | {INDEX: json.dumps(meta, separators=(",", ":")).encode()}


def restore(items):
    """Inverse of assets. Validate each packet and the reassembled drawing."""
    if INDEX not in items:
        return reading.restore(items)
    if len(items[INDEX]) > 512:
        raise ValueError("Invalid page index")
    meta = json.loads(items[INDEX])
    n = meta.get("count")
    if (
        meta.get("version") != "bands/1"
        or not isinstance(n, int)
        or isinstance(n, bool)
        or not 1 <= n <= PARTS
    ):
        raise ValueError("Invalid band count")
    if set(items) != {INDEX} | {
        f"band-{i:02d}/{k}" for k in reading.PAGE for i in range(n)
    }:
        raise ValueError("Expected all band layers")
    # Check each individual geometry before retaining the next layer.
    layers = []
    used = 0
    for i in range(n):
        b = reading.restore({k: items[f"band-{i:02d}/{k}"] for k in reading.PAGE})
        w, h = b.page.size
        used += w * h
        if w * h > PIECE or used > AREA:
            raise ValueError("Excess page area")
        layers.append(b)
    page = Strips(tuple(layers))
    if ink.visual_hash(page.picture()) != meta.get("rgb"):
        raise ValueError("Reassembled image changed")
    return page


def separate(inspect, image):
    w, h = image.size
    bounds(w, h)
    step = min(2048, PIECE // w)
    n = (h + step - 1) // step
    # Balance the cuts so that even a final single row is never lost.
    return Strips(
        tuple(
            inspect(png(image.crop((0, i * h // n, w, (i + 1) * h // n))))
            for i in range(n)
        )
    )


class Reader(shared_reader.Reader):
    def inspect(self, value):
        with self.lock:
            if isinstance(value, Strips):
                return value
            if isinstance(value, Image.Image):
                bounds(*value.size)
                if getattr(value, "n_frames", 1) != 1:
                    raise ValueError("Use one still picture")
                if value.width * value.height > PIECE:
                    return separate(super().inspect, composite(value))
                return super().inspect(composite(value))
            if isinstance(value, bytes):
                if not 0 < len(value) <= 64 << 20:
                    raise ValueError("Use one picture up to 64 MiB")
                try:
                    with Image.open(
                        BytesIO(value), formats=("JPEG", "PNG", "WEBP")
                    ) as pic:
                        bounds(*pic.size)
                        if getattr(pic, "n_frames", 1) != 1:
                            raise ValueError("Use one still picture")
                        if pic.width * pic.height > PIECE or len(value) > 32 << 20:
                            return separate(super().inspect, composite(pic))
                except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
                    raise ValueError("Invalid still image") from exc
            return super().inspect(value)


def extend(reader):
    """Share the current weights, question interface, camera and lock."""
    if isinstance(reader, Reader):
        return reader
    view = Reader(
        reader.net,
        reader.proc,
        reader.about,
        eye=reader.camera.eye,
        field=reader.field,
        approved=reader.allowed,
    )
    view.camera = reader.camera
    view.lock = reader.lock
    return view
