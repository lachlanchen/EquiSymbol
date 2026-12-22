"""Find one photographed word by seeing its surroundings and its marks.

Reads an English question visually. Always returns one proposed rectangle of
the photograph. Treat both the location and the spelling as fallible.
"""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load

from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, Glyph
from . import bind_word as words, find_print
from .visible_reply import Carrier
from .visual_dialogue import (
    surround_reading as m,
    binding_eyes as v,
    binding_readout,
    ink,
    reading,
)

WEIGHT = Path("models/glyph-stream/surround-reading/separation-1200454.safetensors")


def restore(raw, digest):
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Check the trained selector")
    net = m.Reader()
    net.load_state_dict(load(raw), strict=True)
    if any(not p.isfinite().all().item() for p in net.parameters()):
        raise ValueError("Invalid selector")
    return net.eval().requires_grad_(False)


class Opened:
    """A single scene field and a bank of words can serve many questions."""

    @torch.inference_mode()
    def __init__(self, model, photo):
        self.reader = model
        self._page = words.as_rgb(photo)
        self.sheet = model.optics.inspect(self._page)
        self.field = m.grid(model.view, m.image(self._page)[None])
        self._context = None

    @torch.inference_mode()
    def ask(self, question, *, explain=False):
        image = words.print_request(question)
        reader = self.reader
        q = reader.optics.inquire(image)
        if not q.count:
            raise ValueError("No visible question")
        sheet = self.sheet
        items = binding_readout.request(sheet, q, reader.optics.device)
        if self._context is None:
            self._context = m.context(self.field, items[0])

        def scores(batch, extras):
            vals = reader.net(*batch, extras)[0, : len(sheet.boxes)].cpu().numpy()
            if not np.isfinite(vals).all():
                raise ValueError("Non-finite word scores")
            return vals

        y = scores(items, self._context)
        j = int(y.argmax())
        box = sheet.boxes[j].tolist()
        # The crop is made before the independent spelling is read out.
        mark = Glyph.from_image(self._page.crop(tuple(box)))
        glyphs = Carrier.make(lexicon(), Folio((mark,)))
        label, stop = v.reading(sheet.spell[j].tolist())
        details = dict(
            method="surround-reading/1",
            model=reader.pins,
            questions=dict(windows=q.boxes, total=q.count),
            size=list(sheet.size),
        )
        if explain:
            opposite = m.context(self.field, items[0], rotate=True)
            details.update(
                proposals=sheet.boxes.tolist(),
                scores=y.tolist(),
                question=ink.visual_hash(image),
                image=ink.visual_hash(self._page),
                rotated_index=int(scores(items, opposite).argmax()),
                without_question_index=int(
                    scores(binding_readout.erase(items), self._context).argmax()
                ),
            )
        return words.Answer(glyphs, j, box, label, stop, details)


class Reader:
    def __init__(self, optics, selector, view, pins):
        self.optics = optics
        self.net = selector
        self.view = view
        self.pins = pins

    @classmethod
    def load(cls, device="cpu", *, backbone=m.SOURCE):
        from .surround_release import SELECTOR

        visual = find_print.weights()
        net = restore(WEIGHT.read_bytes(), SELECTOR)
        optics = v.Optics.load(device=device)
        view = m.load(device, backbone)
        return cls(
            optics,
            net.to(device),
            view,
            dict(visual, selector=SELECTOR, scene=m.FILES["model.safetensors"]),
        )

    def open(self, page):
        return Opened(self, page)

    def ask(self, question, *, page, explain=False):
        return self.open(page).ask(question, explain=explain)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    page = ap.add_mutually_exclusive_group(required=True)
    page.add_argument("--page", type=Path, help="Photograph containing the answer")
    page.add_argument(
        "--page-glyph", type=Path, help="One-cell EQG picture as the page"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument(
        "--backbone",
        type=Path,
        default=m.SOURCE,
        help="Local directory for the pinned DINOv2-S/14 release",
    )
    p = ap.add_mutually_exclusive_group(required=True)
    p.add_argument("--text")
    p.add_argument("--image", type=Path, help="Picture of the question")
    p.add_argument("--glyphs", type=Path, help="Anonymous EQG question")
    p.add_argument("--tokens", type=Path, help="JSON list of native content indices")
    args = ap.parse_args(argv)
    if args.out.exists():
        ap.error("Supply an unused output folder")
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    page = (
        words.take(args.page)
        if args.page
        else reading.opaque(words.take(args.page_glyph, 72 << 20))
    )
    if args.glyphs:
        request = reading.opaque(words.take(args.glyphs, 72 << 20))
    elif args.tokens:
        request = Pieces.native(json.loads(words.take(args.tokens, 1 << 20)))
    elif args.image:
        request = words.take(args.image)
    else:
        request = args.text
    model = Reader.load(args.device, backbone=args.backbone)
    reply = model.ask(request, page=page, explain=True)
    reply.save(args.out)
    print(
        json.dumps(
            dict(
                box=reply.box,
                spelling=reply.reading,
                stop=reply.stop,
                notice=words.CAUTION,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
