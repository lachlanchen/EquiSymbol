"""Ask a photograph for a glyph. The reader may decline.

A content ID stream, a line of ink and a direct question share one visual
input layer. Use --force for the best proposal even if confidence is low.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image, ImageDraw
import numpy as np
import torch

from radial.ilm.tokens import Pieces
from radial.stream_folio import Folio, Glyph, png
from . import read_conditional_ink as peak
from .visual_dialogue import (
    conditional_map as mapping,
    accepted_ink as model,
    exchange,
    reading,
)

RECEIPT = Path("evidence/stream-v1/accepted-ink/fit.json")


@dataclass(frozen=True)
class Response:
    question: Folio
    answer: Folio
    marked: Image.Image | None
    report: dict

    def save(self, folder):
        files = {"question.eqg": peak.packet(self.question)}
        if len(self.answer):
            files.update(
                {
                    "answer.png": png(self.answer.cells[0].original()),
                    "answer.eqg": peak.packet(self.answer),
                    "marked.png": png(self.marked),
                }
            )
        info = dict(
            self.report, files={k: sha256(v).hexdigest() for k, v in files.items()}
        )
        exchange.save(folder, info, files)
        return info


class Page(peak.Open):
    @torch.inference_mode()
    def ask(self, question, *, force=False):
        scene = self._scene
        target = peak.drawing(question)
        line, ask = mapping.observe(self.reader.net, scene, target, "question")
        # An empty or illegible input is measurable, and must not be silently removed.
        packed = model.features(
            scene.size, scene.frame, scene.ids, scene.boxes, scene.blank, ask
        )
        x = torch.from_numpy(packed).unsqueeze(0).to(self.reader.net.sites.device)
        z = self.reader.head(x)[0].cpu().numpy()
        choice = model.action("reference", z, scene.ids)
        offer = choice["offer"]
        accepted = bool(offer or force)
        answer = Folio(())
        marked = None
        box = digest = None
        if accepted:
            box = scene.boxes[choice["choice"]].tolist()
            glyph = Glyph.from_image(self._original.crop(tuple(box)))
            digest = glyph.digest
            answer = Folio((glyph,))
            marked = self._original.copy()
            pen = ImageDraw.Draw(marked)
            left, top, right, bottom = box
            thick = max(1, round(max(marked.size) / 450))
            for j, tint in (
                (thick + 1, "white"),
                (1, "#a1143b" if offer else "#935712"),
            ):
                pen.rectangle(
                    [left - j, top - j, right - 1 + j, bottom - 1 + j],
                    outline=tint,
                    width=thick,
                )
            marked.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        report = dict(
            version="accepted-ink/1",
            weights=self.reader.pin,
            decision_weights=self.reader.decision,
            size=list(scene.size),
            working=list(scene.view),
            sites=len(scene.ids),
            question_strip=sha256(line.tobytes()).hexdigest(),
            question_visible=bool(np.any(line < 238)),
            forecast=choice["forecast"],
            offer=offer,
            logit=choice["logit"],
            forced=bool(force),
            site=choice["site"] if accepted else None,
            box=box,
            glyph=digest,
            status="returned" if offer else ("forced" if force else "declined"),
            coordinates="original stored pixels, right and bottom edges excluded",
            notice="This estimates location only. Check the picture before relying on the answer.",
        )
        return Response(target, answer, marked, report)


class Reader:
    def __init__(self, base, head, sha):
        self.net = base.net
        self.pin = base.pin
        self.head = head
        self.decision = sha

    @classmethod
    def load(cls, device="cpu"):
        from .accepted_release import FIT

        raw = RECEIPT.read_bytes()
        if sha256(raw).hexdigest() != FIT:
            raise ValueError("Changed training receipt")
        data = json.loads(raw)
        if data["stage"] != "fit" or data["parameters"] != model.COUNT:
            raise ValueError("Unexpected reader")
        identity = data["arms"]["reference"]["weights"]
        base = peak.Reader.load(device)
        if data["bindings"][str(peak.network.WEIGHTS)] != base.pin:
            raise ValueError("Different visual observer")
        head = model.load(model.ROOT / "reference.safetensors", identity, device)
        return cls(base, head, identity)

    def open(self, page):
        return Page(self, page)

    def ask(self, question, *, page, force=False):
        return self.open(page).ask(question, force=force)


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
        "--force",
        action="store_true",
        help="Return even the lowest-confidence proposal",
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
    result = Reader.load(args.device).ask(q, page=page, force=args.force).save(args.out)
    print(
        json.dumps(
            {k: result[k] for k in ("status", "box", "glyph", "forecast", "notice")}
        )
    )


if __name__ == "__main__":
    main()
