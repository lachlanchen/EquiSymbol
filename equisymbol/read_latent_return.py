"""Read a photograph by predicting where a possible answer would appear in print.

The saved answer is a visual quotation. Compare it with the marked original.
No answer text, candidate names or hidden transcription is required.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import cv2
import torch
from PIL import Image, ImageDraw

from radial.ilm.tokens import Pieces
from radial.stream_folio import Glyph
from .read_conditional_ink import Response, drawing, page_image, CAUTION
from .visual_dialogue import latent_return as m, exchange, reading


class Open:
    """Restoring the same photograph once makes repeated questions cheaper."""

    def __init__(self, reader, page):
        self.reader = reader
        self._original = page_image(page).copy()
        self._scene = reader.model.inspect(self._original)

    @torch.inference_mode()
    def ask(self, question):
        target = drawing(question)
        model = self.reader.model
        q = m.ask(model.eye, self._scene, target)
        if not (q.tile < 238).any():
            raise ValueError("Blank question")
        delta = m.predict(model.net, self._scene, q)
        issued = m.quotation(self._original, self._scene, q, delta)
        glyph = Glyph.from_image(issued["pixels"])
        left, top, right, bottom = box = list(issued["box"])
        scene = self._scene.page
        page = self._original.copy()
        # Draw a separate overlay. Neither the outline nor the thumbnail enters
        # the inference, the selected glyph or its public serialisation.
        thick = max(1, round(max(page.size) / 450))
        p = ImageDraw.Draw(page)
        p.rectangle(
            [left - thick, top - thick, right - 1 + thick, bottom - 1 + thick],
            outline="white",
            width=2 * thick,
        )
        p.rectangle([left, top, right - 1, bottom - 1], outline="#da2558", width=thick)
        page.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        record = dict(
            version="latent-return/1",
            notice=CAUTION,
            weights=self.reader.pin,
            size=list(scene.size),
            working=list(scene.view),
            sites=len(scene.ids),
            grid=[m.field.GRID] * 2,
            cell_grid=[m.SIDE] * 2,
            box=box,
            glyph=glyph.digest,
            choice=issued["choice"],
            site=issued["site"],
            cell=int(m.RAW_TO_GROUP[issued["site"]]),
            optical_site=int(scene.ids[q.scores.argmax()]),
            rounded_tie=issued["rounded_tie"],
            selected="predict",
            coordinate_system="stored pixels, right and bottom excluded",
            question_strip=sha256(q.tile.tobytes()).hexdigest(),
            correction=sha256(delta.tobytes()).hexdigest(),
        )
        return Response(glyph, page, target, record)


class Reader:
    def __init__(self, model, pin):
        self.model = model
        self.pin = pin

    @classmethod
    def load(cls, device="cpu", *, dino_root=m.scene.SOURCE):
        from .latent_release import FIT
        from .conditional_release import FIT as prior

        def details(name, pin):
            raw = (Path("evidence/stream-v1") / name / "fit.json").read_bytes()
            if sha256(raw).hexdigest() != pin:
                raise ValueError("Incorrect model receipt")
            return json.loads(raw)

        eye = details("conditional-ink", prior)
        learned = details("latent-return", FIT)
        pin = learned["arms"]["predict"]["weights"]
        model = m.Reader.load(
            device, eye_sha=eye["weights"], sha=pin, dino_root=dino_root
        )
        if (
            sum(
                p.numel()
                for net in (model.eye, model.dino, model.net)
                for p in net.parameters()
            )
            != learned["combined"]
        ):
            raise ValueError("Unexpected model dimensions")
        return cls(model, pin)

    def open(self, page):
        return Open(self, page)

    def ask(self, question, *, page):
        return self.open(page).ask(question)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    pic = parser.add_mutually_exclusive_group(required=True)
    pic.add_argument(
        "--page", type=Path, help="Stored photo, without EXIF auto-rotation"
    )
    pic.add_argument("--page-glyph", type=Path)
    pic.add_argument("--page-text")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument(
        "--image", type=Path, help="A single line with the visible question"
    )
    source.add_argument("--glyphs", type=Path)
    source.add_argument(
        "--tokens", type=Path, help="Native content token IDs, as a JSON array"
    )
    parser.add_argument(
        "--scene",
        type=Path,
        default=m.scene.SOURCE,
        help="Directory with the pinned DINOv2-S/14 weights",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Use a new output directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    def glyphs(path):
        return reading.opaque(exchange.raw(path, 72 << 20))

    if args.image is not None:
        q = exchange.raw(args.image, 32 << 20)
    elif args.glyphs is not None:
        q = glyphs(args.glyphs)
    elif args.tokens is not None:
        q = Pieces.native(json.loads(exchange.raw(args.tokens, 1 << 20)))
    else:
        q = args.text
    if args.page is not None:
        page = exchange.raw(args.page, 80 << 20)
    elif args.page_glyph is not None:
        page = glyphs(args.page_glyph)
    else:
        page = args.page_text
    reader = Reader.load(args.device, dino_root=args.scene)
    result = reader.ask(q, page=page).save(args.out)
    print(json.dumps({k: result[k] for k in ("box", "glyph", "selected", "notice")}))


if __name__ == "__main__":
    main()
