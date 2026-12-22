"""Return the part of a photograph indicated by a printed question.

The question may be text, tokens, glyphs, or an image of the question.
A supplied answer strip is optional. This reader always points somewhere.
It does not transcribe the result. Inspect the returned original pixels.
"""

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import argparse
import json

import cv2
from PIL import Image, ImageDraw
import numpy as np
import torch

from radial.ilm.tokens import lexicon, Pieces
from radial.stream_folio import Folio, Glyph, png
from .visual_dialogue import (
    exchange,
    conditional_ink as network,
    conditional_map as f,
    reading,
)
from .visible_reply import Carrier

CAUTION = "The selected region can be wrong. Compare the crop and the marked page."
RECEIPT = Path("evidence/stream-v1/conditional-ink/fit.json")


def input_image(value, limit=85_000_000):
    if isinstance(value, bytes):
        with Image.open(BytesIO(value)) as p:
            if getattr(p, "n_frames", 1) != 1 or p.width * p.height > limit:
                raise ValueError("Use a smaller single picture")
            return input_image(p, limit)
    if not isinstance(value, Image.Image) or value.width * value.height > limit:
        raise ValueError("Expected a single RGB or grayscale picture")
    # Keep stored coordinates on the same convention as the training release.
    if value.mode == "RGB":
        return value.copy()
    im = value.convert("RGBA")
    s = Image.new("RGB", im.size, "white")
    s.paste(im, mask=im.getchannel("A"))
    return s


def page_image(value):
    if isinstance(value, (bytes, Image.Image)):
        return input_image(value)
    data = reading.take(value)
    if len(data.glyphs) == 1 and data.page is None:
        return input_image(data.glyphs.cells[0].original())
    return input_image(data.picture())


def drawing(question):
    if isinstance(question, (bytes, Image.Image)):
        return Folio((Glyph.from_image(input_image(question, 16_000_000)),))
    return reading.take(question).glyphs


def packet(strip):
    return Carrier.make(lexicon(), strip.strip_labels()).payload


@dataclass(frozen=True)
class Response:
    glyph: Glyph
    marked: Image.Image
    question: Folio
    report: dict

    @property
    def answer(self):
        return Folio((self.glyph,))

    def save(self, folder):
        assets = {
            "answer.eqg": packet(self.answer),
            "answer.png": png(self.glyph.original()),
            "question.eqg": packet(self.question),
            "marked.png": png(self.marked),
        }
        data = dict(
            self.report, files={k: sha256(v).hexdigest() for k, v in assets.items()}
        )
        exchange.save(folder, data, assets)
        return data


class Open:
    def __init__(self, reader, page):
        self.reader = reader
        self._original = page_image(page)
        self._scene = f.inspect(reader.net, self._original)

    @torch.inference_mode()
    def ask(self, question, *, answer=None):
        target = drawing(question)
        scene = self._scene
        line, ask = f.observe(self.reader.net, scene, target, "question")
        if not np.any(line < 238):
            raise ValueError("Blank question")
        reply = None
        offered = None
        ink = None
        if answer is not None:
            strip = (
                answer
                if isinstance(answer, Folio) and not len(answer)
                else drawing(answer)
            )
            raw, reply = f.observe(self.reader.net, scene, strip, "answer")
            ink = bool(np.any(raw < 238))
            if not ink and reply.any():
                raise ArithmeticError("Blank answer affected the evidence")
            offered = sha256(raw.tobytes()).hexdigest()
        laws = f.scores(scene.blank, ask, reply)
        proof = (
            None if reply is None else f.radius((laws["corrected"], laws["doubled"]))
        )
        choices = {}
        for k, v in laws.items():
            j, margin = f.gap(v)
            choices[k] = dict(
                choice=j,
                site=int(scene.ids[j]),
                margin=float(margin),
                box=scene.boxes[j].tolist(),
            )
        chosen = "corrected" if reply is not None else "question"
        left, top, right, bottom = box = choices[chosen]["box"]
        glyph = Glyph.from_image(self._original.crop(tuple(box)))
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
            version="conditional-ink/1",
            notice=CAUTION,
            weights=self.reader.pin,
            size=list(scene.size),
            working=list(scene.view),
            sites=len(scene.ids),
            grid=[network.GRID] * 2,
            selected=chosen,
            box=box,
            glyph=glyph.digest,
            coordinate_system="stored pixels, right and bottom excluded",
            choices=choices,
            strict_radius=proof,
            question_strip=sha256(line.tobytes()).hexdigest(),
            answer_strip=offered,
            answer_visible=ink,
        )
        return Response(glyph, page, target, record)


class Reader:
    def __init__(self, net, weights):
        self.net = net
        self.pin = weights

    @classmethod
    def load(cls, device="cpu"):
        from .conditional_release import FIT

        raw = RECEIPT.read_bytes()
        if sha256(raw).hexdigest() != FIT:
            raise ValueError("Incorrect checkpoint manifest")
        info = json.loads(raw)
        if info["discarded"] or info["steps"] != info["total_steps"]:
            raise ValueError("Training is incomplete")
        net = network.load(device=device, sha=info["weights"])
        if sum(p.numel() for p in net.parameters()) != info["parameters"]:
            raise ValueError("Architecture mismatch")
        return cls(net, info["weights"])

    def open(self, page):
        return Open(self, page)

    def ask(self, question, *, page, answer=None):
        return self.open(page).ask(question, answer=answer)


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
        "--answer-glyphs", type=Path, help="Optional model reply to locate"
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
    answer = glyphs(args.answer_glyphs) if args.answer_glyphs is not None else None
    reader = Reader.load(args.device)
    result = reader.ask(q, page=page, answer=answer).save(args.out)
    print(json.dumps({k: result[k] for k in ("box", "glyph", "selected", "notice")}))


if __name__ == "__main__":
    main()
