"""One visual input boundary. Text goes through ink before the answer network.

Keep the decoded source, the candidate rectangles and their visual directions
together. Plain EQG transmits the rectangles, without page coordinates or
the gaps between them. A fresh photograph always runs the detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unicodedata

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from radial.ilm.tokens import Pieces, lexicon
from radial.stream_exchange import MAGIC
from radial.stream_folio import Folio, Glyph
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import print_run

from . import observe as v

FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
MAX_FILE = 32 << 20
PIXELS = 64_000_000


def sha(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def identity(im):
    h = sha256(f"{im.mode}/{im.width}/{im.height}/".encode())
    for j in range(0, im.height, 512):
        h.update(im.crop((0, j, im.width, min(j + 512, im.height))).tobytes())
    return h.hexdigest()


def bounds(im):
    if (
        max(im.size) > 32768
        or min(im.size) < 1
        or im.width * im.height > PIXELS
        or getattr(im, "n_frames", 1) != 1
    ):
        raise ValueError("Use one page up to 64 megapixels and 32768 pixels per side")


def matte(im):
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        top = im.convert("RGBA")
        paper = Image.new("RGB", im.size, "white")
        paper.paste(top, mask=top.getchannel("A"))
        return paper
    return im.convert("RGB")


def photo(value):
    if isinstance(value, bytes):
        if not 0 < len(value) <= MAX_FILE:
            raise ValueError("Supply a nonempty image of at most 32 MiB")
        with Image.open(BytesIO(value), formats=["JPEG", "PNG", "WEBP"]) as pic:
            return photo(pic)
    bounds(value)
    rgb = matte(ImageOps.exif_transpose(value))
    rgb.info.clear()
    return rgb


@lru_cache(maxsize=1)
def face():
    from fontTools.ttLib import TTFont

    with TTFont(FONT, fontNumber=2) as book:
        repertoire = frozenset(book.getBestCmap())
    return ImageFont.truetype(str(FONT), 26, index=2), repertoire


@lru_cache(maxsize=8192)
def bitmap(ch):
    if ch.isspace() or unicodedata.category(ch) == "Cf":
        return bytes(128)
    font, repertoire = face()
    if ord(ch) not in repertoire:
        raise ValueError(
            f"No printed form for U+{ord(ch):04X}. Supply the glyph as an image."
        )
    im = Image.new("L", (32, 32), 255)
    d = ImageDraw.Draw(im)
    d.text(
        ((32 - d.textlength(ch, font=font)) / 2, 26), ch, font=font, fill=0, anchor="ls"
    )
    tile = np.packbits(np.asarray(im) < 128, bitorder="big").tobytes()
    if not any(tile):
        raise ValueError(f"Blank printed form for U+{ord(ch):04X}")
    return tile


def printed(raw):
    if not raw or len(raw) % 128 or len(raw) > v.LIMIT * 128:
        raise ValueError("Use one to 8192 complete pictured cells")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).reshape(-1, 32, 32)
    return Folio(tuple(Glyph.from_image(Image.fromarray(255 - 255 * m)) for m in bits))


def unwrap(value, limit):
    if isinstance(value, Path):
        if not value.is_file() or not 0 < value.stat().st_size <= MAX_FILE:
            raise ValueError("Choose an image or EQG of at most 32 MiB")
        with value.open("rb") as src:
            value = src.read(MAX_FILE + 1)
    if isinstance(value, bytes):
        if value.startswith(MAGIC):
            packet = Carrier.receive(lexicon(), value)
            if packet.corrections:
                raise ValueError("A glyph needs correction. Reopen the original file.")
            value = packet.ink
        else:
            return photo(value)
    if isinstance(value, Image.Image):
        return photo(value)
    if isinstance(value, (tuple, list)):
        value = Pieces.native(list(value))
    if isinstance(value, Pieces):
        value = value.text
    if isinstance(value, str):
        if not value.strip() or not 1 <= len(value) <= limit:
            raise ValueError(f"Supply nonblank text of at most {limit} characters")
        return printed(b"".join(map(bitmap, value)))
    if not isinstance(value, Folio):
        raise TypeError(
            "Expected text, native token IDs, glyphs, an image or a file path"
        )
    if not 1 <= len(value) <= limit:
        raise ValueError(f"Use 1 to {limit} visible marks")
    if any(max(c.width, c.height) > 256 for c in value.cells):
        raise ValueError(
            "Use cells no larger than 256 pixels per side or supply a photo"
        )
    return value.strip_labels()


def bits(cell):
    if cell.size != (32, 32):
        return None
    pixels = np.asarray(cell.convert("RGB"))
    black = pixels[..., 0] == 0
    if not np.all(np.where(black[..., None], 0, 255) == pixels):
        return None
    return np.packbits(black).tobytes()


def directions(camera, shapes, folio):
    # A clean tile uses the fixed visual dictionary. A photo cell is classified
    # without any marks outside its own perimeter or any proposed spellings.
    marks = v.blank(len(folio))
    uncertain, images = [], []
    for i, item in enumerate(folio.cells):
        cell = matte(item.original())
        tile = bits(cell)
        if tile in shapes:
            marks[i, 0] = shapes[tile]
        elif tile is None or any(tile):
            uncertain.append(i)
            images.append(cell)
    if uncertain:
        marks[uncertain] = camera.cells(images)
    return marks


@dataclass(frozen=True)
class Page:
    picture: Image.Image
    view: v.View
    origin: str
    stamp: str
    key: str
    strip: Folio | None = None

    def __post_init__(self):
        if self.view.size != self.picture.size or len(self.view.boxes) != len(
            self.view.marks
        ):
            raise ValueError("Misaligned source geometry")
        self.view.boxes.setflags(write=False)
        self.view.marks.setflags(write=False)

    @property
    def boxes(self):
        return self.view.frames

    @property
    def clipped(self):
        return self.view.before_limit > len(self.view.boxes)

    def take(self, addresses=None):
        if addresses is None:
            addresses = range(len(self.view.boxes))
        if self.strip is not None:
            return self.strip.take(addresses)
        frames = self.boxes
        addresses = tuple(addresses)
        if any(
            not isinstance(i, (int, np.integer)) or not 0 <= i < len(frames)
            for i in addresses
        ):
            raise ValueError("Address outside page")
        return Folio(
            tuple(
                Glyph.from_image(self.picture.crop(tuple(frames[i]))) for i in addresses
            )
        )

    def validate(self):
        if identity(self.picture) != self.key:
            raise ValueError("The source pixels have changed. Read the new page again.")

    def transport(self):
        return Carrier.make(lexicon(), self.take()).payload


def open_page(camera, shapes, value, stamp, *, question=False):
    limit = v.QUERY if question else v.LIMIT
    ink = unwrap(value, limit)
    if isinstance(ink, Image.Image):
        view = camera.page(ink)
        if len(view.boxes) > limit:
            raise ValueError(f"The question has more than {limit} detected marks")
        if question and not len(view.boxes):
            raise ValueError("No readable marks were found in the question")
        return Page(ink, view, "photograph", stamp, identity(ink))
    marks = directions(camera, shapes, ink)
    if np.all(marks[:, 0] == -1):
        raise ValueError("The submitted stream contains only blank marks")
    # Keep the exact cell bytes even for transparency. Working luminance and
    # the displayed source image are composited over white.
    plane, rects = print_run.proof(ink, width=1024, margin=0, leading=4)
    page = matte(plane)
    frame = np.asarray(rects, np.float32)
    wh = frame[:, 2:] - frame[:, :2]
    boxes = np.column_stack((frame[:, :2] + wh / 2, wh))
    if not question:
        marks[:, 2 * v.K :] = v.descriptor(
            boxes, page.size, np.ones(len(ink), np.float32)
        )
    view = v.View(page.size, boxes, marks, len(ink))
    if not np.array_equal(view.frames, frame):
        raise ArithmeticError("Positions changed while arranging visual marks")
    return Page(page, view, "stream", stamp, identity(page), ink)
