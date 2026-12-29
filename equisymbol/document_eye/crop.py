"""Attach the tested Crop1 camera to a local Chinese visual quotation reader.

Plain tapes and typed passages keep their explicit cuts. On a photographed
page the camera sees the unaltered incoming picture. Only its crop rectangles
are tightened. Export the original pixels at those same addresses.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from PIL import Image
from safetensors.torch import load
import torch

from equisymbol import leaf, paper_margin
from equisymbol.visual_dialogue import print_run
from . import highlight, pages, placed

ROOT = Path(__file__).resolve().parents[2]
CAMERA = ROOT / ".local/stream-v1/glyph-measure/flow1.safetensors"
WEIGHTS = "08f9242719e16aac701581c0af1c5ec479208bbc192e150c3190043fe976d4b7"
TRAINED = "1c80a15a0ddc9ec3572f9900024b5a9f7b3ae6cb0b8c0107162b2822d433252f"
PROOF = "98ad87d2f9f2d5e1ac3bec8d57e647746e03d366fe64b41ebc8d9396f8af0137"


def picture(value):
    original = placed.image(value)
    if isinstance(original, bytes) and not original.startswith(pages.MAGIC):
        return leaf.photo(original)
    return original if isinstance(original, Image.Image) else None


def install(net, raw):
    if sha256(raw).hexdigest() != WEIGHTS:
        raise ValueError("Wrong Crop camera release")
    parent = net.optical.eye
    eye = deepcopy(parent)
    eye.load_state_dict(load(raw), strict=True)
    if not torch.equal(eye.basis, parent.basis):
        raise ValueError("Incompatible visual basis")
    return paper_margin.Optics(
        eye.eval().requires_grad_(False), "density", TRAINED, False
    )


class Reader:
    camera = "crop1"

    def __init__(self, base):
        self.base = base
        self.desk = base.desk
        self.model = base.model
        self.stamp = {
            **base.stamp,
            "camera": self.camera,
            "camera_sha256": WEIGHTS,
            "verification": PROOF,
            "boundary": "estimated centres with original dark marks",
        }
        if not CAMERA.is_file():
            raise FileNotFoundError("The optional Flow camera is not installed")
        self.optics = install(self.model, CAMERA.read_bytes())

    def scan(self, page, question=False, form="image"):
        measured = self.optics.see(self.model, page)
        limit = 128 if question else highlight.quote.MAX
        if not 1 <= len(measured) <= limit:
            raise ValueError(f"Expected 1 to {limit} readable marks")
        boxes = tuple(tuple(map(int, b)) for b in measured.boxes)
        return highlight.Field(
            print_run.recover(page.picture, boxes),
            page.picture,
            boxes,
            measured.vectors,
            form,
        )

    def prompt(self, question):
        im = picture(question)
        if im is not None:
            return self.scan(leaf.surface(im, True), True)
        # Keep established tape and ID transports lossless. Render ordinary
        # questions on the same fixed grid as the camera evaluation.
        if isinstance(question, (str, list)):
            if isinstance(question, list):
                from equisymbol.branches.sheet import read

                question = read(question)
            if not 1 <= len(question) <= 128:
                raise ValueError("Supply 1 to 128 marks for the question")
            return self.scan(leaf.surface(question, True), True, "grid")
        return highlight.field(self.model, question, question=True)

    @torch.inference_mode()
    def __call__(self, page, question):
        start = perf_counter()
        image = picture(page)
        if image is None:
            return self.base(page, question)
        view = leaf.surface(image, True)
        prompt = self.prompt(question)
        source = self.scan(view)
        loaded = perf_counter()
        selection = self.model.language.passage(source.vectors, prompt.vectors)
        decided = perf_counter()
        out = highlight.emit(
            dict(self.stamp, adaptive=bool(view.adaptive)), source, prompt, selection
        )
        out.record["seconds"] = dict(
            eyes=loaded - start,
            select=decided - loaded,
            delivery=perf_counter() - decided,
        )
        return out
