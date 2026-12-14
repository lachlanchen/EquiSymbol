"""Read a page into ordered, replaceable pictures, with an optional spelling for each.

A reading may have a different number of cells from the raw camera stream.
Region addresses refer to the original upright scan. Optical glyphs belong to
the deskewed plane. Both keep an explicit link back to the original.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from math import exp
import torch
from PIL import Image
from safetensors.torch import load_file

from .stream_flow import UNKNOWN
from .stream_folio import Folio
from .stream_regions import Regions
from .stream_vision import image_from
from .stream_unlabelled_reader import camera
from .stream_optical_words import BASE, PUBLIC, checked, record
from .stream_paragraph import combine, original_bounds
from .stream_scalar import ScalarLayer, ScalarLens, Reading
from .stream_scalar_layout import interpret

DIRECTORY = Path("models/glyph-stream/reading/scalar")
FIT = "8f32566965ae4bd736a01a324a31d2c9e47f627c644591ed57ad1d3f0a95a59a"
WEIGHTS = "cbab68053bb8f568c9d8733633a154d6734acb8931405e730a469b966dfcb64c"
LAYOUT = "43bd329b8e020eb64ad7ced7ea3ec1c77347c74579a5db27904bc9df5d29b571"
CONFIG = "23e4a6c87ee303f703c59d8c0f2fb27dbea4a787c76ef5bb2bbcb5bd6847c0c0"
VOTES = "5b5e6869aba67c504092429a9d9b6bab2eec01bcc7c5178308e6e17e6ba57dc5"


def restore(*, root=BASE, device="cpu", shared=None):
    """Restore just the optical lens. No prototype table or corpus access."""
    root = Path(root).resolve()
    info = root / PUBLIC / "scalar" / "cuts"
    fit = record(info / "fit.json", FIT)
    geometry = record(info / "layout/result.json", LAYOUT)
    layer = ScalarLayer()
    if (
        fit["weights"] != WEIGHTS
        or fit["parameters"] != layer.sizes()
        or not geometry["optional"]
        or not all(geometry["tests"].values())
    ):
        raise ValueError("Use the measured optical model")
    path = checked(root / DIRECTORY / "reader.safetensors", WEIGHTS)
    layer.load_state_dict(load_file(str(path)), strict=True)
    eye = camera(root, device) if shared is None else shared
    layer = layer.requires_grad_(False).eval().to(device)
    if next(eye.parameters()).device != next(layer.parameters()).device:
        raise ValueError("Use one device")
    return ScalarLens(eye, layer)


def detector(*, root=BASE, device="cpu"):
    root = Path(root).resolve()
    config = record(root / PUBLIC.parent / "inline/switch/fit.json", CONFIG)
    if config["votes"] != VOTES:
        raise ValueError("Different region network")
    return Regions.load(
        root / DIRECTORY / "regions.safetensors",
        expected=VOTES,
        threshold=config["levels"]["regions"],
        device=device,
    )


@dataclass(frozen=True)
class Surface:
    """Every visual slot is an observed crop, a layout cell or a supplied image.

    None in letters is an image, not a replacement character. A literal
    U+FFFC in letters is distinct from None, even with identical projected text.
    """

    visual: Folio
    letters: tuple[str | None, ...]
    origins: tuple[int | None, ...]
    boxes: tuple
    probabilities: tuple[float | None, ...]

    def __post_init__(self):
        n = len(self.visual)
        if not n or not all(
            len(v) == n for v in (self.letters, self.origins, self.boxes, self.probabilities)
        ):
            raise ValueError("Misaligned visual reading")
        if any(
            c is not None and (not isinstance(c, str) or len(c) != 1 or 0xD800 <= ord(c) < 0xE000)
            for c in self.letters
        ):
            raise ValueError("One scalar or an image at each slot")
        if any(p is not None and not 0 <= p <= 1 for p in self.probabilities):
            raise ValueError("Invalid reading confidence")
        pos = tuple(i for i in self.origins if i is not None)
        if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in pos) or pos != tuple(
            sorted(set(pos))
        ):
            raise ValueError("Out of order raw positions")
        if any(c is not None for c, k in zip(self.letters, self.origins) if k is None):
            raise ValueError("An independently inserted image has no optical name")

    @property
    def projected(self):
        return "".join(UNKNOWN if c is None else c for c in self.letters)

    def named(self, joint):
        """Project into the model's alphabet only where a spelling is available."""
        spelling = joint.alphabet.spelling
        out = []
        for c, observed in zip(self.letters, self.visual.cells, strict=True):
            if c is None:
                out.append(observed.anonymous())
            else:
                item = spelling.cell(c)
                if joint.known(item) != c:
                    raise ArithmeticError("The visual codec changed the scalar")
                out.append(item)
        return Folio(tuple(out))

    def record(self):
        return dict(
            text=self.projected,
            characters=list(self.letters),
            positions=list(self.origins),
            probabilities=list(self.probabilities),
            boxes=list(self.boxes),
            pictures=[j for j, c in enumerate(self.letters) if c is None],
            inserted=[j for j, i in enumerate(self.origins) if i is None],
            visual=self.visual.fingerprint,
        )


def project(reader, estimates: Reading, *, confidence=0.0, combined=None, bounds=None):
    """Interpret only gaps. Markup never supplies a letter to the classifier."""
    message = interpret(reader.layout, estimates, confidence=confidence)
    original = estimates.original
    letters = dict(zip(message.mapping.positions, message.letters, strict=True))
    if combined is None:
        indices = range(len(original))
        boxes = tuple(c.box for c in original.cells) if bounds is None else bounds
    else:
        if combined.raw.folio is not original:
            raise ValueError("Optical and inserted pictures must share the same original")
        indices = combined.origins
        boxes = combined.boxes
    cells = []
    named = []
    origins = []
    coords = []
    probs = []
    for j, (i, box) in enumerate(zip(indices, boxes, strict=True)):
        if i is None:
            cell = combined.surface.cells[j]
            c = p = None
        else:
            if i not in letters:
                if original.cells[i].method != "layout" or original.cells[i].box is not None:
                    raise ArithmeticError("A measured cell was lost")
                continue
            cell = original.cells[i]
            c = letters[i]
            p = None if cell.method == "layout" else exp(estimates.logp[i])
        cells.append(cell)
        named.append(c)
        origins.append(i)
        coords.append(box)
        probs.append(p)
    return Surface(Folio(tuple(cells)), tuple(named), tuple(origins), tuple(coords), tuple(probs))


@dataclass(frozen=True)
class Observation:
    reader: object
    photo: Image.Image
    capture: object
    estimates: Reading
    bounds: tuple
    combined: object | None

    def view(self, *, confidence=0.0, regions=False):
        if regions and self.combined is None:
            raise ValueError("Region detector was not requested")
        return project(
            self.reader,
            self.estimates,
            confidence=confidence,
            combined=self.combined if regions else None,
            bounds=self.bounds,
        )


class OpenPrint:
    def __init__(self, reader, lens, regions=None):
        self.reader = reader
        self.lens = lens
        self.regions = regions

    @classmethod
    def load(cls, *, illustrated=False, device="cpu"):
        from .read_lines import Reader

        return cls(
            Reader.load("print"),
            restore(device=device),
            detector(device=device) if illustrated else None,
        )

    @torch.inference_mode()
    def observe(self, image):
        from PIL import ImageOps

        photo = ImageOps.exif_transpose(image_from(image))
        capture, _ = self.reader.read(photo)
        (estimates,) = self.lens.read([capture.folio])
        bounds = tuple(original_bounds(capture, photo))
        run = None
        if self.regions is not None:
            marks = self.regions.candidates(photo)
            run = combine(photo, capture, marks, self.reader.joint.alphabet.spelling)
        return Observation(self.reader, photo, capture, estimates, bounds, run)

    def read(self, image, *, confidence=0.0):
        return self.observe(image).view(confidence=confidence, regions=self.regions is not None)
