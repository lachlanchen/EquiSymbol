"""Answer a pictured question and return a candidate source region as original pixels.

The spatial prediction is made before the first answer. It carries no message
back into the writer. Inspect the photograph as well as the marked area.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np
from PIL import Image
import torch

from radial.ilm.tokens import lexicon
from radial.stream_folio import Folio, Glyph, png
from . import sightline_model as app
from .reading import Segment, file_input
from .visible_reply import Carrier
from .visual_dialogue import (
    answer_region as r,
    exchange,
    ink,
    reading,
    session,
    sightline,
)
from .visual_dialogue.shared_reader import SUFFIX

MODEL = Path("models/glyph-stream/answer-region/response.safetensors")
RECEIPT = Path("evidence/stream-v1/answer-region/fit.json")
MAX_TILE = 4_000_000


def pack_selection(photo, prediction, model):
    """Keep the exact pixels without leaking a background through transparency."""
    mask = r.expand(prediction.mask, photo.size)
    mono = Image.fromarray(255 * mask.astype(np.uint8))
    box = mono.getbbox()
    record = dict(
        model=model,
        grid=list(prediction.mask.shape),
        probabilities=prediction.probability.tolist(),
        threshold=0.5,
        area=int(mask.sum()),
        box=box,
        source=ink.visual_hash(photo),
        size=list(photo.size),
        residual=prediction.residual,
        rounding=float(prediction.rounding),
        near_boundary=int(prediction.ambiguous.sum()),
        tiles=[],
        note="Predicted location only. Check the full photograph. A relevant region can accompany a wrong answer.",
    )
    files = {"mask.png": png(mono)}
    if box is None:
        return record, files
    x, y, right, bottom = box
    region = Image.new("RGBA", (right - x, bottom - y), (0, 0, 0, 0))
    region.paste(photo.convert("RGB").crop(box), (0, 0), mono.crop(box))
    files["region.png"] = png(region)
    step = max(1, MAX_TILE // region.width)
    for j in range(0, region.height, step):
        end = min(j + step, region.height)
        tile = region.crop((0, j, region.width, end))
        filename = "region.eqg" if step >= region.height else f"region/{j:05d}.eqg"
        packet = Carrier.make(lexicon(), Folio((Glyph.from_image(tile),)))
        files[filename] = packet.payload
        record["tiles"].append(
            dict(
                file=filename,
                box=[x, y + j, right, y + end],
                fingerprint=packet.ink.fingerprint,
                unlabelled=bool(packet.unidentified),
            )
        )
    return record, files


def reveal_packet(page):
    """A returned anonymous, single large mark can itself serve as the next page."""
    if isinstance(page, Carrier):
        page = page.ink
    if isinstance(page, Folio) and len(page.cells) == 1:
        cell = page.cells[0]
        if lexicon().known(cell) is None:
            return png(cell.original())
    return page


@dataclass(frozen=True)
class Reading:
    reply: sightline.Reply
    estimate: r.Predicted
    weights: str

    @property
    def answer(self):
        return self.reply.answer

    def export(self):
        meta, data = self.reply.export()
        region, files = pack_selection(
            self.reply.turn.page.picture(), self.estimate, self.weights
        )
        meta.update(version="answer-region/1", region=region)
        data.update(files)
        meta["files"].update({k: sha256(v).hexdigest() for k, v in files.items()})
        return meta, data

    def save(self, path):
        meta, data = self.export()
        exchange.save(path, meta, data)
        return meta


class Point:
    def __init__(self, reader):
        if reader.about.get("arm") != "ink":
            raise ValueError(
                "Use the Ink reader with its corresponding observation weights"
            )
        meta = json.loads(RECEIPT.read_bytes())
        if meta["stage"] != "fit" or meta["parameters"][r.MAIN] != r.length(r.MAIN):
            raise ValueError("Unexpected spatial weights")
        archive = RECEIPT.parent.parent / "ink-prediction/fit-ink.json"
        fit = json.loads(Path(app.require(archive, meta["ink"])).read_bytes())
        if fit["arm"] != "ink" or fit["weights"] != reader.about.get("adapter_sha256"):
            raise ValueError("This spatial model belongs to a different Ink checkpoint")
        self.pin = meta["weights"]
        self.coeff = r.coefficients(app.require(MODEL, self.pin))[r.MAIN]
        self.reader = reader

    @torch.inference_mode()
    def ask(
        self, *parts, page, typed=False, phrase=True, limit=32, before_feedback=None
    ):
        reader = self.reader
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Use 1 to 512 decisions")
        with reader.lock:
            sheet = reader.inspect(reveal_packet(page))
            photo = sheet.picture()
            q = reader.compose(*parts)
            text = q.lexical(reader.proc.tokenizer)
            if phrase and text is not None:
                text = text + SUFFIX
                q = reading.take(text)
            req = r.request(reader.proc, photo, q, typed=typed)

            def stroke(index, t, mark):
                if index != 0:
                    raise RuntimeError("Unexpected batch")
                before_feedback(t, mark)

            ans, x, hw = r.scan(
                reader.net,
                req,
                limit=limit,
                before_feedback=None if before_feedback is None else stroke,
            )
            prediction = r.solve(x, hw, self.coeff)
            view = (
                text
                if typed
                else session.View(q.picture(), req.planes[-1], q.page, q.glyphs)
            )
            event = session.Result(
                ans, view, "photograph", len(req.ids), 0, False, False
            )
            turn = reading.Turn(q, sheet, typed, event)
            about = dict(reader.about)
            about["components"] = dict(
                about["components"], answer_region=len(self.coeff)
            )
            about["parameters"] = sum(about["components"].values())
            result = sightline.Reply(
                about,
                turn,
                "typed" if typed else "pictured",
                limit,
                tuple(map(r.field.shape, req.planes)),
            )
            return Reading(result, prediction, self.pin)


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    args.add_argument("--folder")
    args.add_argument("--page", required=True)
    for flag in ("--text", "--glyphs", "--image", "--tokens"):
        args.add_argument(flag, action=Segment, dest="parts")
    args.add_argument(
        "--typed",
        action="store_true",
        help="Send the exact question spelling if recoverable",
    )
    args.add_argument(
        "--verbatim", action="store_true", help="Omit the short-phrase request"
    )
    args.add_argument("--limit", type=int, default=32)
    args.add_argument("--out", type=Path, required=True)
    opt = args.parse_args(argv)
    if opt.out.exists() or not opt.parts or not 1 <= opt.limit <= 512:
        args.error("Supply a new output folder, a question and a valid limit")
    if not MODEL.is_file() or not RECEIPT.is_file():
        args.error("Install both the spatial weights and training receipt")
    sheet = file_input("--page", opt.page)
    parts = [file_input(k, v) for k, v in opt.parts]
    with app.opened(opt.device, opt.folder, arm="ink") as reader:
        reply = Point(reader).ask(
            *parts,
            page=sheet,
            typed=opt.typed,
            phrase=not opt.verbatim,
            limit=opt.limit,
        )
        meta = reply.save(opt.out)
    print(
        json.dumps(
            dict(
                text=meta["text"],
                stop=meta["stop"],
                area=meta["region"]["area"],
                box=meta["region"]["box"],
                output=str(opt.out),
                note=meta["region"]["note"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
