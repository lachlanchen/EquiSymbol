"""Locate the answer as a crop of the original picture. No transcription required.

Supply a picture, a question (text, pictured line, glyph packet or content IDs)
and optionally a written answer packet. This experimental reader returns the
physical region best supported by the trained distribution over rectangles.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np
import torch

from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph
from . import read_conditional_ink as peak
from .visual_dialogue import conditional_map as f, exchange, reading
from .visual_dialogue.surface_decision import choose

NOTICE = "The region can be wrong. Support refers to the model's own rectangles. Check the marked page."


def _read(scene, scores):
    picked = choose(scene.boxes, scores)
    i = picked.index
    return dict(
        choice=i,
        site=int(scene.ids[i]),
        box=scene.boxes[i].tolist(),
        mass=picked.support,
        total=picked.total,
        support=picked.support / picked.total,
        peak=scene.boxes[int(scores.argmax())].tolist(),
        comparisons=picked.tests,
    )


class Open(peak.Open):
    @torch.inference_mode()
    def ask(self, question, *, answer=None):
        scene = self._scene
        target = peak.drawing(question)
        line, ask = f.observe(self.reader.net, scene, target, "question")
        if not np.any(line < 238):
            raise ValueError("Blank question")
        supplied = reply = amount = None
        if answer is not None:
            strip = (
                answer
                if isinstance(answer, Folio) and not len(answer)
                else peak.drawing(answer)
            )
            raw, reply = f.observe(self.reader.net, scene, strip, "answer")
            amount = bool(np.any(raw < 238))
            if not amount and reply.any():
                raise ValueError("A blank strip cannot provide evidence")
            supplied = sha256(raw.tobytes()).hexdigest()
        laws = f.scores(scene.blank, ask, reply)
        decisions = {"question": _read(scene, laws["question"])}
        if reply is not None:
            decisions["corrected"] = _read(scene, laws["corrected"])
        key = "question" if answer is None else "corrected"
        rectangle = decisions[key]["box"]
        glyph = Glyph.from_image(self._original.crop(tuple(rectangle)))
        # Leave the answer untouched. The frame is drawn on a separate image.
        marked = self._original.copy()
        pen = ImageDraw.Draw(marked)
        lft, t, r, b = rectangle
        w = max(1, round(max(marked.size) / 450))
        for j, tint in ((w + 1, "white"), (1, "#bd2245")):
            pen.rectangle([lft - j, t - j, r - 1 + j, b - 1 + j], outline=tint, width=w)
        marked.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        report = dict(
            version="surface-decision/1",
            notice=NOTICE,
            weights=self.reader.pin,
            size=list(scene.size),
            working=list(scene.view),
            sites=len(scene.ids),
            selected=key,
            box=rectangle,
            glyph=glyph.digest,
            choices=decisions,
            coordinate_system="stored pixels, right and bottom excluded",
            question_strip=sha256(line.tobytes()).hexdigest(),
            answer_strip=supplied,
            answer_visible=amount,
        )
        return peak.Response(glyph, marked, target, report)


class Reader(peak.Reader):
    """The same trained weights as the peak reader. Reuse open(page) across questions."""

    def open(self, page):
        return Open(self, page)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    images = parser.add_mutually_exclusive_group(required=True)
    images.add_argument("--page", type=Path, help="Photograph in stored orientation")
    images.add_argument("--page-glyph", type=Path)
    images.add_argument("--page-text")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--image", type=Path, help="Printed question line")
    source.add_argument("--glyphs", type=Path)
    source.add_argument(
        "--tokens", type=Path, help="JSON list of native content token IDs"
    )
    parser.add_argument(
        "--answer-glyphs", type=Path, help="Optional visual reply to locate"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    peak.cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    def packet(path):
        return reading.opaque(exchange.raw(path, 72 << 20))

    q = args.text
    if args.image is not None:
        q = exchange.raw(args.image, 32 << 20)
    elif args.glyphs is not None:
        q = packet(args.glyphs)
    elif args.tokens is not None:
        q = Pieces.native(json.loads(exchange.raw(args.tokens, 1 << 20)))
    page = args.page_text
    if args.page is not None:
        page = exchange.raw(args.page, 80 << 20)
    elif args.page_glyph is not None:
        page = packet(args.page_glyph)
    extra = packet(args.answer_glyphs) if args.answer_glyphs is not None else None
    result = Reader.load(args.device).ask(q, page=page, answer=extra).save(args.out)
    print(json.dumps({k: result[k] for k in ("box", "glyph", "selected", "notice")}))


if __name__ == "__main__":
    main()
