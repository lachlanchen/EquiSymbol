"""A lossless reading layer for pictures. Removing all detections is reversible.

Keep the anonymous word stream and the paper outside its boxes. Reading an unchanged
page must not depend on detecting every symbol. A word can be a single unknown
sign or many glyphs. All rectangles refer to the oriented, white-backed RGB plane.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch

from equisymbol import located, scan_vision
from equisymbol.visible_reply import Carrier
from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from . import ink

WEIGHT = Path(".local/stream-v1/document-reading/locate.safetensors")
CHECKSUM = "969a0a4021e1abf45a4f5c805b664cb724b2e6ee8264fe0c3ed3c2d652a746d1"
LAYERS = ("complete", "words", "paper")
LIMIT = 4096


def checked_image(image):
    if not isinstance(image, Image.Image) or image.mode != "RGB":
        raise ValueError("One oriented RGB picture required")
    if (
        max(image.size) > 16384
        or min(image.size) < 1
        or image.width * image.height > ink.MAX_PIXELS
    ):
        raise ValueError("Unsupported page dimensions")


def detector(device="cpu", path=WEIGHT):
    if sha256(Path(path).read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected word detector")
    model = scan_vision.Detector()
    model.load_state_dict(load_file(path), strict=True)
    if sum(p.numel() for p in model.parameters()) != 16205:
        raise ValueError("Wrong detector architecture")
    return model.requires_grad_(False).eval().to(device)


def paint(glyph):
    return located.paper(glyph.original())


@dataclass(frozen=True)
class Place:
    box: tuple[int, int, int, int]
    line: int
    score: float

    def check(self, canvas):
        w, h = canvas
        x, y, r, b = self.box
        if not (
            all(
                isinstance(q, int) and not isinstance(q, bool)
                for q in (*self.box, self.line)
            )
            and 0 <= x < r <= w
            and 0 <= y < b <= h
            and self.line >= 0
            and math.isfinite(self.score)
            and 0 <= self.score <= 1
        ):
            raise ValueError("Inconsistent page geometry")
        return r - x, b - y


@dataclass(frozen=True)
class Page:
    paper: Glyph
    words: Folio
    places: tuple[Place, ...]

    @property
    def size(self):
        return self.paper.width, self.paper.height

    def __post_init__(self):
        if not len(self.words) == len(self.places) <= LIMIT:
            raise ValueError("Expected one assigned location per word")
        if sum(g.width * g.height for g in self.words.cells) > ink.MAX_PIXELS:
            raise ValueError("Split this large set of words")
        for p, g in zip(self.places, self.words.cells, strict=True):
            if p.check(self.size) != (g.width, g.height):
                raise ValueError("Word size does not match its position")

    @classmethod
    def take(cls, image, places):
        checked_image(image)
        places = tuple(places)
        if len(places) > LIMIT:
            raise ValueError("Too many word positions")
        pixels = 0
        for p in places:
            w, h = p.check(image.size)
            pixels += w * h
        if pixels > ink.MAX_PIXELS:
            raise ValueError("Too many word pixels")
        paper = image.copy()
        cells = []
        for p in places:
            cells.append(Glyph.from_image(image.crop(p.box)))
            paper.paste(ink.WHITE, p.box)
        return cls(Glyph.from_image(paper), Folio(tuple(cells)), places)

    def render(self, layer="complete", *, changes=None):
        """Replacement ink is drawn last. None removes a crop. Shared pixels
        are retained if another unchanged word still owns them.
        """
        changes = {} if changes is None else changes
        if layer not in LAYERS or (changes and layer == "paper"):
            raise ValueError("Use a layer containing the requested marks")
        if any(
            not isinstance(i, int)
            or isinstance(i, bool)
            or not 0 <= i < len(self.places)
            for i in changes
        ):
            raise ValueError("Position outside the word stream")
        out = (
            Image.new("RGB", self.size, ink.WHITE)
            if layer == "words"
            else paint(self.paper)
        )
        if layer == "paper":
            return out
        for i, (p, g) in enumerate(zip(self.places, self.words.cells, strict=True)):
            if i not in changes:
                out.paste(paint(g), p.box)
        for i, g in sorted(changes.items()):
            if g is None:
                continue
            if not isinstance(g, Glyph):
                raise TypeError("An edit is an anonymous picture")
            p = self.places[i]
            x, y, r, b = p.box
            tile = paint(g)
            if tile.size != (r - x, b - y):
                scale = min((r - x) / tile.width, (b - y) / tile.height)
                tile = tile.resize(
                    (
                        max(1, round(tile.width * scale)),
                        max(1, round(tile.height * scale)),
                    ),
                    Image.Resampling.LANCZOS,
                )
            out.paste(ink.WHITE, p.box)
            out.paste(
                tile, (x + (r - x - tile.width) // 2, y + (b - y - tile.height) // 2)
            )
        return out

    def pack(self):
        paper = png(self.paper.original())
        words = Carrier.make(lexicon(), self.words).payload
        m = dict(
            version="positioned/1",
            places=[(p.box, p.line, p.score) for p in self.places],
            paper=sha256(paper).hexdigest(),
            words=sha256(words).hexdigest(),
            image=ink.visual_hash(self.render()),
        )
        return {
            "positions.json": json.dumps(
                m, separators=(",", ":"), allow_nan=False
            ).encode(),
            "paper.png": paper,
            "words.eqg": words,
        }

    @classmethod
    def unpack(cls, records):
        header = records["positions.json"]
        if not 1 <= len(header) <= 2 << 20:
            raise ValueError("Invalid page index")
        m = json.loads(header)
        if (
            m["version"] != "positioned/1"
            or sha256(records["paper.png"]).hexdigest() != m["paper"]
            or sha256(records["words.eqg"]).hexdigest() != m["words"]
            or len(m["places"]) > LIMIT
        ):
            raise ValueError("Altered page layers")
        packet = Carrier.receive(lexicon(), records["words.eqg"])
        table = tuple(
            Place(tuple(box), line, score) for box, line, score in m["places"]
        )
        paper = ink.photo(records["paper.png"])
        result = cls(Glyph.from_image(paper), packet.ink, table)
        if packet.corrections or m["image"] != ink.visual_hash(result.render()):
            raise ValueError("The transported layers do not reproduce the original")
        return result


@torch.inference_mode()
def read(model, image):
    if model.training:
        raise ValueError("Frozen page detector required")
    checked_image(image)
    regions = located.detect(model, located.px.picture(image))
    places = [
        Place(tuple(map(int, b)), int(k), float(s))
        for b, k, s in zip(regions.boxes, regions.lines, regions.scores, strict=True)
    ]
    page = Page.take(image, places)
    if page.render().tobytes() != image.tobytes():
        raise ArithmeticError("The layer changed the input")
    return page
