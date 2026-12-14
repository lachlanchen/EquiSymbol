"""Camera for image consumers. Keep optical cuts and their order, never emit tokens."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json

from PIL import ImageOps
from safetensors.torch import load_file
import torch

from . import stream_flow
from .glyph_prefix import load_prior
from .glyph_steady import SteadyReader
from .glyph_stencil import Stencil
from .read_lines import MODEL, materials
from .stream_capture import cut
from .stream_folio import Folio
from .stream_open_print import detector, restore
from .stream_page_reading import PIN, resolve
from .stream_paragraph import combine, original_bounds
from .stream_raster import special
from .stream_scalar_layout import interpret
from .stream_vision import Bands, Compass, GlyphLine, Orientation, StreamVision, image_from


VISION = "00ab6f347b47706eb9110b7a3eb75f75dbbca7a5af790f121a992c0dcd6a68ff"


@dataclass(frozen=True, slots=True)
class Lines:
    # Private to the partitioner. These guesses locate marks and line separators.
    text: str
    rows: tuple
    orientation: Orientation
    deskew: float


class Optical(SteadyReader):
    def emit(self, text, source="image", rows=(), orientation=Orientation(), deskew=0.0):
        if source != "image" or len(text) > 131072:
            raise ValueError("Expected a bounded page")
        return Lines(text, tuple(rows), orientation, deskew)

    @classmethod
    def load(cls):
        def check(name, pin):
            path = MODEL / name
            if sha256(path.read_bytes()).hexdigest() != pin:
                raise ValueError("Optical asset changed: " + name)
            return path

        config = json.loads(check("vision.json", VISION).read_bytes())
        hashes = config["sha256"]

        def module(factory, filename):
            obj = factory()
            obj.load_state_dict(load_file(str(check(filename, hashes[filename]))))
            return obj

        alphabet = json.loads(check("alphabet.json", hashes["alphabet.json"]).read_bytes())["alphabet"]
        base = StreamVision(
            module(Bands, "layout.safetensors"),
            module(GlyphLine, "line.safetensors"),
            alphabet,
            None,
            module(Compass, "compass.safetensors"),
        )
        net = cls.from_model(base, quick=config["quick"], fold=config["fold"])
        assets = {str(k).split("/")[-1]: v for k, v in materials("print").items()}
        net.stencil = Stencil()
        net.stencil.load_state_dict(
            load_file(str(check("flow/small-print.safetensors", assets["small-print.safetensors"])))
        )
        net.mode = "spelling"
        net.prior = load_prior(MODEL / "flow/letter-prior.int8", assets["letter-prior.int8"])
        return net.eval().requires_grad_(False)


class Breaks:
    def __init__(self):
        self.values = special()

    def tile(self, value):
        if value not in (" ", "\n"):
            raise ValueError("Only structural gaps may be synthesized")
        return self.values[value]


@dataclass(frozen=True, slots=True)
class Ordered:
    """Only visual data, plus addresses for the reader. None is an illustration."""

    visual: Folio
    origins: tuple[int | None, ...]
    boxes: tuple

    def __post_init__(self):
        n = len(self.visual)
        if not n or len(self.origins) != n or len(self.boxes) != n:
            raise ValueError("Expected a nonempty ordered page")
        prev = -1
        for g, i, b in zip(self.visual.cells, self.origins, self.boxes, strict=True):
            if g != g.anonymous():
                raise ValueError("A language label survived the camera")
            if i is None:
                if b is None:
                    raise ValueError("An illustration must have a source rectangle")
            elif not isinstance(i, int) or isinstance(i, bool) or i <= prev:
                raise ValueError("Invalid original position")
            else:
                prev = i


@dataclass(frozen=True, slots=True)
class Scan:
    raw: Folio
    cuts: tuple
    bounds: tuple
    turns: int
    skew: float
    size: tuple
    kept: frozenset
    added: Ordered | None

    def view(self, *, regions=False):
        if regions and self.added is None:
            raise ValueError("Illustration detection was disabled")
        if regions:
            cells = self.added.visual.cells
            boxes, indices = self.added.boxes, self.added.origins
        else:
            cells = self.raw.cells
            boxes, indices = self.bounds, range(len(self.raw))
        kept = [
            (cell, i, b)
            for cell, i, b in zip(cells, indices, boxes, strict=True)
            if i is None or i in self.kept
        ]
        if not kept:
            raise ValueError("No visible cells")
        values, origins, rects = zip(*kept)
        return Ordered(Folio(values), origins, rects)


class ImageInput:
    """Drop all character identities before returning pictures.

    Optical character recognition still locates cuts. The optional compact
    lens influences which structural blanks are retained, never a crop's pixels.
    """

    def __init__(self, camera, layout, lens, regions):
        self.camera = camera
        self.layout = layout
        self.lens = lens
        self.regions = regions
        self.gaps = Breaks()

    @classmethod
    def load(cls, *, device="cpu", illustrated=False, compact=True):
        return cls(
            Optical.load(),
            stream_flow.Model.load(PIN, MODEL / "flow"),
            restore(device=device) if compact else None,
            detector(device=device) if illustrated else None,
        )

    @torch.inference_mode()
    def observe(self, value):
        photo = ImageOps.exif_transpose(image_from(value))
        seen = cut(photo, self.camera(photo), self.gaps)
        seen.verify()
        page = seen.folio
        kept = frozenset(range(len(page)))
        if any(c.method == "layout" for c in page.cells):
            if self.lens is None:
                plan = resolve(self.layout, page, "learned")
            else:
                (estimates,) = self.lens.read([page])
                plan = interpret(self.layout, estimates)
            kept = frozenset(plan.mapping.positions)
        cuts = tuple((c.box, c.line, c.method) for c in page.cells)
        raw = page.strip_labels()
        bounds = tuple(original_bounds(seen, photo))
        added = None
        if self.regions is not None:
            marks = self.regions.candidates(photo)
            if marks:
                # Combine by geometric ownership only. Removing all guesses here
                # makes the language rendering branch of combine unreachable.
                neutral = Folio(
                    tuple(replace(c, text=None, suggested=None, confidence=None) for c in page.cells)
                )
                mix = combine(photo, replace(seen, folio=neutral), marks, None)
                cells = tuple(
                    mix.surface.cells[j].anonymous() if i is None else raw.cells[i]
                    for j, i in enumerate(mix.origins)
                )
                added = Ordered(Folio(cells), mix.origins, mix.boxes)
            else:
                added = Ordered(raw, tuple(range(len(page))), bounds)
        return Scan(
            raw,
            cuts,
            bounds,
            int(seen.view.orientation.turns),
            float(seen.view.deskew),
            seen.plane.size,
            kept,
            added,
        )

    def read(self, value):
        return self.observe(value).view(regions=self.regions is not None)
