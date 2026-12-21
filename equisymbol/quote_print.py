"""Select one word in a photograph. Return its original pixels and a generated answer.

The visible word and the written reply can disagree. Inspect the full source
before interpreting either one. This reader always proposes one region.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from dataclasses import dataclass
from hashlib import sha256
import torch
from . import sightline_model as app, answer_with_region as base
from .reading import Segment, file_input
from .visible_reply import Carrier
from .visual_dialogue import (
    print_location as m,
    regional_evidence as e,
    answer_region as r,
)
from .visual_dialogue import reading, sightline, session, exchange, ink
from .visual_dialogue.shared_reader import SUFFIX
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio, png

FIT = Path("evidence/stream-v1/printed-address/fit.json")
PRIOR = FIT.parent.parent / "ink-prediction/fit-ink.json"


@dataclass(frozen=True)
class Selection:
    reply: sightline.Reply
    crop: Carrier
    bounds: list[int]
    mode: str
    digest: str

    @property
    def answer(self):
        return self.reply.answer

    def export(self):
        info, files = self.reply.export()
        cell = self.crop.ink.cells[0]
        page = self.reply.turn.page.picture()
        if cell.digest != Glyph.from_image(m.crop(page, self.bounds)).digest:
            raise ValueError("Selection does not match original pixels")
        extra = {"word.eqg": self.crop.payload, "word.png": png(cell.original())}
        info["files"].update({k: sha256(v).hexdigest() for k, v in extra.items()})
        info.update(
            version="printed-address/1",
            selection=dict(
                model=self.digest,
                rule=self.mode,
                box=self.bounds,
                source=ink.visual_hash(page),
                mark=cell.digest,
                size=list(page.size),
                note="Always returns a crop. Verify that the full image contains the requested word.",
            ),
        )
        files.update(extra)
        return info, files

    def save(self, target):
        info, files = self.export()
        exchange.save(target, info, files)
        return info


class Reader:
    def __init__(self, reader, mode="distribution"):
        if mode not in m.RULES or reader.about.get("arm") != "ink":
            raise ValueError("Require a printed-word model and the Ink reader")
        meta = json.loads(FIT.read_bytes())
        adapter = json.loads(Path(app.require(PRIOR, meta["ink"])).read_bytes())
        if (
            meta["stage"] != "fit"
            or adapter["arm"] != "ink"
            or adapter["weights"] != reader.about.get("adapter_sha256")
        ):
            raise ValueError("Mismatched optical state")
        self.reader = reader
        self.mode = mode
        self.pin = meta["models"][mode]["weights"]
        self.net = m.load(app.require(m.DIR / (mode + ".safetensors"), self.pin))
        self.count = sum(p.numel() for p in self.net.parameters())
        if self.count != meta["models"][mode]["parameters"]:
            raise ValueError("Unexpected reader size")

    @torch.inference_mode()
    def ask(
        self, *parts, page, typed=False, phrase=True, limit=32, before_feedback=None
    ):
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= 512
        ):
            raise ValueError("Use 1 to 512 decisions")
        reader = self.reader
        with reader.lock:
            sheet = reader.inspect(base.reveal_packet(page))
            picture = sheet.picture()
            q = reader.compose(*parts)
            text = q.lexical(reader.proc.tokenizer)
            if phrase and text is not None:
                text += SUFFIX
                q = reading.take(text)
            req = r.request(reader.proc, picture, q, typed=typed)

            def stroke(i, t, mark):
                if i:
                    raise RuntimeError("Unexpected batch")
                before_feedback(t, mark)

            ans, obs, hw = r.scan(
                reader.net,
                req,
                limit=limit,
                before_feedback=stroke if before_feedback is not None else None,
            )
            raw = m.raw(self.net, e.prepare(obs, hw), hw)
            location = m.locate(raw, hw, picture.size)
            crop = Glyph.from_image(m.crop(picture, location.box))
            packet = Carrier.make(lexicon(), Folio((crop,)))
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
            about["components"] = dict(about["components"], printed_address=self.count)
            about["parameters"] = sum(about["components"].values())
            reply = sightline.Reply(
                about,
                turn,
                "typed" if typed else "pictured",
                limit,
                tuple(map(r.field.shape, req.planes)),
            )
            return Selection(reply, packet, location.box, self.mode, self.pin)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True)
    for opt in ("--text", "--tokens", "--image", "--glyphs"):
        p.add_argument(opt, action=Segment, dest="parts")
    p.add_argument("--mode", choices=m.RULES, default="distribution")
    p.add_argument(
        "--typed", action="store_true", help="Use the spelling of the question"
    )
    p.add_argument(
        "--verbatim", action="store_true", help="Omit the short-answer request"
    )
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    p.add_argument("--folder")
    p.add_argument("--out", type=Path, required=True)
    opt = p.parse_args(argv)
    if opt.out.exists() or not opt.parts or not 1 <= opt.limit <= 512:
        p.error("Provide a question, valid length and new output directory")
    page = file_input("--page", opt.page)
    parts = [file_input(k, v) for k, v in opt.parts]
    with app.opened(opt.device, opt.folder, arm="ink") as reader:
        item = Reader(reader, opt.mode).ask(
            *parts, page=page, typed=opt.typed, phrase=not opt.verbatim, limit=opt.limit
        )
        out = item.save(opt.out)
    print(
        json.dumps(
            dict(
                text=out["text"],
                stop=out["stop"],
                output=str(opt.out),
                box=out["selection"]["box"],
                note=out["selection"]["note"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
