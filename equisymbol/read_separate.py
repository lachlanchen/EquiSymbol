"""Read two questions against one picture. Compare the ordinary and disjoint quotations."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw
import torch

from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph, png
from . import read_conditional_ink as ink
from .visual_dialogue import (
    conditional_map as field,
    exchange,
    reading,
    separate_words as search,
)


@dataclass(frozen=True)
class Pair:
    questions: tuple[Folio, Folio]
    independent: Folio
    separated: Folio | None
    marked: dict[str, Image.Image]
    report: dict

    def save(self, directory):
        data = {}
        for i, question in enumerate(self.questions, 1):
            data[f"question-{i}.eqg"] = ink.packet(question)
        for key in ("independent", "separated"):
            returned = getattr(self, key)
            if returned is None:
                continue
            data[f"{key}/marked.png"] = png(self.marked[key])
            data[f"{key}/both.eqg"] = ink.packet(returned)
            for i, glyph in enumerate(returned.cells, 1):
                data[f"{key}/{i}.png"] = png(glyph.original())
                data[f"{key}/{i}.eqg"] = ink.packet(Folio((glyph,)))
        report = self.report | dict(
            files={k: sha256(v).hexdigest() for k, v in data.items()}
        )
        exchange.save(directory, report, data)
        return report


class Page:
    """Cache one spatial representation, allowing successive question pairs."""

    @torch.inference_mode()
    def __init__(self, model, page):
        self.model = model
        self.page = ink.page_image(page)
        self.scene = field.inspect(model.net, self.page)

    def _measure(self, request, answer):
        strip = ink.drawing(request)
        line, delta = field.observe(self.model.net, self.scene, strip, "question")
        if not (line < 238).any():
            raise ValueError("A question was blank")
        facts = dict(question=sha256(line.tobytes()).hexdigest(), answer=None)
        data = dict(blank=self.scene.blank, question=delta)
        if answer is not None:
            supplied = (
                answer
                if isinstance(answer, Folio) and not len(answer)
                else ink.drawing(answer)
            )
            raw, data["answer"] = field.observe(
                self.model.net, self.scene, supplied, "answer"
            )
            facts["answer"] = sha256(raw.tobytes()).hexdigest()
        return strip, facts, data

    def _extract(self, choices):
        if choices is None:
            return None, None, None
        annotated = self.page.copy()
        width = max(1, round(max(annotated.size) / 420))
        painter = ImageDraw.Draw(annotated)
        cells = []
        positions = []
        for j, color in zip(choices, ("#cc2158", "#0085bf"), strict=True):
            box = self.scene.boxes[j].tolist()
            glyph = Glyph.from_image(self.page.crop(tuple(box)))
            cells.append(glyph)
            positions.append(
                dict(
                    box=box,
                    site=int(self.scene.ids[j]),
                    choice=j,
                    glyph=glyph.digest,
                    color=color,
                )
            )
            x, t, r, b = box
            painter.rectangle((x, t, r - 1, b - 1), outline=color, width=width)
        annotated.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        return Folio(tuple(cells)), positions, annotated

    @torch.inference_mode()
    def ask(self, first, second, *, answers=(None, None)):
        if len(answers) != 2 or (answers[0] is None) != (answers[1] is None):
            raise ValueError("Supply either two replies or neither")
        mode = "question" if answers[0] is None else "corrected"
        a, fa, x = self._measure(first, answers[0])
        b, fb, y = self._measure(second, answers[1])
        scores = search.fields(x, y, mode)
        result = search.decide(self.scene.boxes, *scores)
        u, primary, raw = self._extract(result["independent"])
        v, alternative, other = self._extract(result["separated"])
        report = dict(
            version="separate-words/1",
            weights=self.model.pin,
            mode=mode,
            sites=len(self.scene.ids),
            size=list(self.page.size),
            cues=[fa, fb],
            independent=primary,
            separated=alternative,
            changed=primary != alternative,
            notice="First question in red, second in blue. Outlines may coincide. The second reading assumes different regions. Neither is verified.",
        )
        marked = {"independent": raw}
        if other is not None:
            marked["separated"] = other
        return Pair((a, b), u, v, marked, report)


class Reader(ink.Reader):
    def open(self, page):
        return Page(self, page)

    def ask(self, first, second, *, page, answers=(None, None)):
        return self.open(page).ask(first, second, answers=answers)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("page", "first", "second"):
        src = p.add_mutually_exclusive_group(required=True)
        src.add_argument("--" + k + "-text", help="Type the words to be drawn")
        src.add_argument("--" + k + "-image", type=Path)
        src.add_argument(
            "--" + k + "-tokens", type=Path, help="JSON array of content IDs"
        )
        src.add_argument("--" + k + "-glyphs", type=Path, help="A native .eqg packet")
    p.add_argument(
        "--answers", nargs=2, type=Path, help="Two optional model replies as .eqg files"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Use a fresh output directory")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    def packet(path):
        return reading.opaque(exchange.raw(path, 72 << 20))

    def read(k):
        text, image, tokens, glyphs = (
            getattr(args, k + "_" + f) for f in ("text", "image", "tokens", "glyphs")
        )
        if tokens is not None:
            return Pieces.native(json.loads(exchange.raw(tokens, 1 << 20)))
        if glyphs is not None:
            return packet(glyphs)
        if image is not None:
            return exchange.raw(image, (80 if k == "page" else 32) << 20)
        return text

    offers = (
        tuple(map(packet, args.answers)) if args.answers is not None else (None, None)
    )
    page, a, b = map(read, ("page", "first", "second"))
    pair = Reader.load(args.device).ask(a, b, page=page, answers=offers)
    result = pair.save(args.out)
    print(
        json.dumps(
            {
                k: result[k]
                for k in ("mode", "independent", "separated", "changed", "notice")
            }
        )
    )


if __name__ == "__main__":
    main()
