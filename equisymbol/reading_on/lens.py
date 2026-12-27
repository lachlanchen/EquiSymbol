"""Give the writer a real photograph, an ordered mark stream or newly printed text.

Keep the exact RGBA original for each mark. Only the visual direction is
normalized. Two different photographs of a character are separate outcomes.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import unicodedata

from fontTools.ttLib import TTFont
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from radial.stream_folio import Glyph, Folio

from equisymbol import leaf
from equisymbol.branches import sheet
from equisymbol.camera_intervals import source_cuts
from equisymbol.ink_span import camera
from equisymbol.visual_dialogue import print_run, reading
from . import canvas as cv

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FACE = "b76b0433203017ca80401b2ee0dd69350349871c4b19d504c34dbdd80541690a"


@lru_cache(maxsize=1)
def printer():
    path = cv.digest(Path(FONT), FACE)
    with TTFont(path, fontNumber=2) as font:
        allowed = set(font.getBestCmap())
    return ImageFont.truetype(str(path), 26, index=2), allowed


def paint(symbol):
    page = Image.new("L", (32, 32), 255)
    if not (symbol.isspace() or unicodedata.category(symbol) == "Cf"):
        pen = ImageDraw.Draw(page)
        face, letters = printer()
        if ord(symbol) not in letters:
            raise ValueError(
                "Send the drawing for a mark unavailable in the installed typeface"
            )
        pen.text(
            ((32 - pen.textlength(symbol, font=face)) / 2, 26),
            symbol,
            font=face,
            anchor="ls",
            fill=0,
        )
        if page.getextrema()[0] >= 128:
            raise ValueError("Use the original drawing for an unprintable character")
    return Glyph.from_image(cv.expand(cv.pressure(page)))


@dataclass(frozen=True)
class Field:
    ink: Folio
    picture: Image.Image
    boxes: tuple
    vectors: torch.Tensor | None
    form: str
    reliability: list

    def __len__(self):
        return len(self.ink)


def direct(value):
    if isinstance(value, bytes):
        if not 0 < len(value) <= leaf.MAXIMUM:
            raise ValueError("Invalid glyph file size")
        glyphs = reading.opaque(value)
        form = "glyphs"
    else:
        wording = sheet.read(value)
        if not wording.strip() or len(wording) > 508:
            raise ValueError("Use a nonempty field of at most 508 marks")
        glyphs = Folio(tuple(map(paint, wording)))
        form = "text" if isinstance(value, str) else "tokens"
    if (
        not 1 <= len(glyphs) <= 508
        or sum(g.height * g.width for g in glyphs.cells) > 8000000
    ):
        raise ValueError("Use one to 508 glyphs per field")
    page, regions = print_run.proof(glyphs)
    if print_run.recover(page, regions) != glyphs:
        raise ArithmeticError("Broken glyph tape")
    return Field(glyphs, page, regions, None, form, [])


def read_page(net, picture, split, scanner=None):
    """Estimate the reading flow and cut the original page with the same eye as Leaf."""
    src = leaf.surface(picture, False)
    if scanner is None:
        data = camera.scan(
            net.optical, net.language.directions, picture, auto=src.adaptive
        )
    else:
        data = scanner(net, picture, src.adaptive)
    if len(data) > 512:
        raise ValueError("Use one short page")
    if src.adaptive:
        data.boxes = source_cuts(picture, data.boxes)

    def field(row):
        cells = Folio(tuple(Glyph.from_image(picture.crop(rect)) for rect in row.boxes))
        return Field(
            cells, picture, tuple(row.boxes), row.vectors, "image", row.reliability
        )

    if split:
        p, q, _ = camera.separate(net.optical, data)
        return field(p), field(q)
    return field(data)


def fields(net, page, ask, scanner=None):
    def field(value):
        return (
            read_page(net, value, False, scanner)
            if isinstance(value, Image.Image)
            else direct(value)
        )

    if ask is None:
        if not isinstance(page, Image.Image):
            raise ValueError("Supply a question or one full labelled image")
        p, q = read_page(net, page, True, scanner)
    else:
        p, q = field(page), field(ask)
    if not len(p) or not len(q):
        raise ValueError("Unreadable or empty page or question")
    if len(q) > 128 or len(q) + len(p) > 509:
        raise ValueError(
            "Use at most 128 question marks and 509 observed marks in total"
        )
    return p, q


def packed(mark):
    """Recognize when the actual delivered surface already has binary bank geometry."""
    if mark.width != 32 or mark.height != 32:
        return None
    x = mark.pixels()
    plane = x[:, :, 0]
    if not (
        (x[:, :, 3] == 255).all()
        and (x[:, :, :3] == plane[:, :, None]).all()
        and ((plane == 0) | (plane == 255)).all()
    ):
        return None
    return np.packbits(plane == 0).tobytes()


def isolated(reader, marks):
    """Estimate semantic directions without ever changing the displayed source marks."""
    if not marks:
        return []
    device = reader.language.marker.device
    eyes = reader.optical.eye
    lines = []
    for mark in marks:
        view = np.asarray(mark.visual(32).convert("L"))
        lines.append(255 - view)
    inp = torch.from_numpy(np.stack(lines)).to(device)
    _, codes = eyes(torch.nn.functional.pad(inp, (16, 16)))
    projected = eyes.read(codes[:, 8]) @ reader.language.directions
    blank = inp.amax((1, 2)) == 0
    return torch.where(blank[:, None], reader.language.marker[0], projected)


@dataclass
class Page:
    room: cv.Room
    p: Field
    q: Field
    passage: list
    question: list
    local: list
    basis: torch.Tensor

    @classmethod
    def open(cls, room, p, q):
        # Distinct source-only surfaces are appended in first occurrence order.
        # A repeated exact drawing keeps every source address for the filter.
        addresses = {}
        extra = []
        observed = []

        def index(field):
            ids = []
            for j, mark in enumerate(field.ink.cells):
                known = room.lookup.get(packed(mark))
                if known is None:
                    identity = mark.digest
                    if identity not in addresses:
                        addresses[identity] = len(extra)
                        extra.append(mark)
                        observed.append([])
                    i = addresses[identity]
                    assert mark == extra[i]
                    if field.vectors is not None:
                        observed[i].append(field.vectors[j])
                    known = i + len(room.basis)
                ids.append(known)
            return ids

        qids = index(q)
        pids = index(p)
        basis = room.basis
        if extra:
            needs = [mark for i, mark in enumerate(extra) if not observed[i]]
            isolated_features = iter(isolated(room.reader, needs))
            values = [
                torch.stack(seq).mean(0) if seq else next(isolated_features)
                for seq in observed
            ]
            basis = torch.cat((basis, torch.stack(values)))
        return cls(room, p, q, pids, qids, extra, basis)

    def mark(self, identity):
        if identity <= 0:
            raise ValueError("EOS has no raster")
        if identity >= len(self.room.basis):
            return self.local[identity - len(self.room.basis)]
        return Glyph.from_image(cv.expand(bytes(self.room.table[identity - 1])))

    def position(self, index):
        if 1 <= index <= len(self.question):
            return "question", index - 1
        index -= len(self.question) + 2
        if 0 <= index < len(self.passage):
            return "source", index
        raise ArithmeticError("Pointer entered a gap")

    def address(self, index):
        key, j = self.position(index)
        field = self.q if key == "question" else self.p
        return key, j, field.boxes[j]
