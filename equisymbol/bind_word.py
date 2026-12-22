"""Choose one visible word on a photograph. The answer is a glyph, even without a name.

This is an experimental reader of printed English questions. It always chooses
a region. Verify the original pixels before using a spelling or a number.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import cv2
from PIL import Image
import torch
from safetensors.torch import load_file

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import png, Folio, Glyph
from . import find_print
from .visible_reply import Carrier
from .visual_dialogue import (
    binding_eyes as v,
    binding_readout,
    word_binding,
    reading,
    ink,
    exchange,
)

RECEIPT = Path("evidence/stream-v1/word-binding/fit.json")
WEIGHT = Path("models/glyph-stream/word-binding/binding.safetensors")
CAUTION = "Always chooses one region. Inspect the returned glyph before using its proposed spelling."


def print_request(question):
    if isinstance(question, Image.Image):
        if (
            max(question.size) > 16384
            or question.width * question.height > ink.MAX_PIXELS
        ):
            raise ValueError("Question picture too large")
        return question
    if isinstance(question, bytes):
        return ink.photo(question)
    return reading.take(question).picture()


def as_rgb(photo):
    if (
        isinstance(photo, Image.Image)
        and photo.mode == "RGB"
        and photo.getexif().get(274, 1) == 1
    ):
        if max(photo.size) > 16384 or photo.width * photo.height > ink.MAX_PIXELS:
            raise ValueError("Photograph too large")
        return photo.copy()
    return find_print.photo(photo)


@dataclass(frozen=True)
class Answer:
    glyphs: Carrier
    index: int
    box: list[int]
    reading: str
    stop: str
    details: dict

    def save(self, folder):
        assets = {
            "answer.eqg": self.glyphs.payload,
            "answer.png": png(self.glyphs.ink.cells[0].original()),
        }
        report = dict(
            version="bind-word/1",
            index=self.index,
            box=self.box,
            spelling=self.reading,
            stop=self.stop,
            notice=CAUTION,
            files={k: sha256(raw).hexdigest() for k, raw in assets.items()},
            **self.details,
        )
        exchange.save(folder, report, assets)
        return report


class Opened:
    """Hold the measurements and private copy of the source for another question."""

    def __init__(self, model, page):
        self.model = model
        self._page = as_rgb(page)
        self.index = model.optics.inspect(self._page)

    @torch.inference_mode()
    def ask(self, question, *, explain=False):
        reader = self.model
        page = self.index
        image = print_request(question)
        q = reader.optics.inquire(image)
        if not q.count:
            raise ValueError("No visible marks in question")
        batch = binding_readout.request(page, q, reader.optics.device)
        out = binding_readout.select(
            reader.net, batch, len(page.boxes), inspect=explain
        )
        scores = out[0] if explain else out
        k = int(scores.argmax())
        box = page.boxes[k].tolist()
        mark = Glyph.from_image(self._page.crop(tuple(box)))
        packet = Carrier.make(lexicon(), Folio((mark,)))
        text, stop = v.reading(page.spell[k].tolist())
        details = dict(
            questions=dict(windows=q.boxes, total=q.count),
            size=list(page.size),
            model=reader.pins,
        )
        if explain:
            details.update(
                weights=binding_readout.detail(out[1], k),
                scores=scores.tolist(),
                proposals=page.boxes.tolist(),
                question=ink.visual_hash(image),
                image=ink.visual_hash(self._page),
            )
        return Answer(packet, k, box, text, stop, details)


class Reader:
    def __init__(self, optics, net, pins):
        self.optics = optics
        self.net = net
        self.pins = pins

    @classmethod
    def load(cls, device="cpu"):
        from .binding_release import FIT
        from .glyph_search_release import FITS

        raw = RECEIPT.read_bytes()
        if sha256(raw).hexdigest() != FIT:
            raise ValueError("Unexpected training receipt")
        release = json.loads(raw)
        pins = find_print.weights()
        if any(release[k] != h for k, h in FITS.items()):
            raise ValueError("Eyes do not match the reader")
        pins["binding"] = release["readers"]["binding"]["sha"]
        if sha256(WEIGHT.read_bytes()).hexdigest() != pins["binding"]:
            raise ValueError("Unexpected reader")
        net = word_binding.Choice()
        net.load_state_dict(load_file(str(WEIGHT), device="cpu"), strict=True)
        if not all(p.isfinite().all().item() for p in net.parameters()):
            raise ValueError("Nonfinite network")
        return cls(
            v.Optics.load(device=device),
            net.eval().requires_grad_(False).to(device),
            pins,
        )

    def open(self, page):
        return Opened(self, page)

    def ask(self, question, *, page, explain=False):
        return self.open(page).ask(question, explain=explain)


def take(path, limit=32 << 20):
    if path.stat().st_size > limit:
        raise ValueError("Use a smaller input")
    return path.read_bytes()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--page", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    part = ap.add_mutually_exclusive_group(required=True)
    part.add_argument("--text")
    part.add_argument("--glyphs", type=Path, help="Question as an anonymous EQG packet")
    part.add_argument(
        "--image", type=Path, help="Direct photograph or rendering of the question"
    )
    part.add_argument(
        "--tokens", type=Path, help="JSON array of native content token IDs"
    )
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("Use a new output directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.image:
        value = take(args.image)
    elif args.glyphs:
        value = reading.opaque(take(args.glyphs, 72 << 20))
    elif args.tokens:
        value = Pieces.native(json.loads(take(args.tokens, 1 << 20)))
    else:
        value = args.text
    model = Reader.load(args.device)
    answer = model.ask(value, page=take(args.page), explain=True)
    answer.save(args.out)
    print(
        json.dumps(
            dict(
                box=answer.box,
                spelling=answer.reading,
                stop=answer.stop,
                notice=CAUTION,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
