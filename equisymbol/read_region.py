"""Answer a question and return an inspectable glyph cut from the page.

The source mask is a learned prediction. Verify it against the original,
especially on small text and questions about one object among several.
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from . import sightline_model as app, answer_with_region as point
from .reading import Segment, file_input
from .visual_dialogue import (
    answer_region as r,
    regional_evidence as e,
    reading,
    session,
    sightline,
    exchange,
)
from .visual_dialogue.shared_reader import SUFFIX

FIT = Path("evidence/stream-v1/regional-evidence/fit.json")
CHECK = FIT.parent.parent / "ink-prediction/fit-ink.json"


@dataclass(frozen=True)
class Surface:
    probability: np.ndarray
    mask: np.ndarray
    residual: float = 0.0
    rounding: float = 0.0

    @property
    def ambiguous(self):
        return np.zeros_like(self.mask)


@dataclass(frozen=True)
class RegionAnswer:
    reading: point.Reading
    rule: str

    @property
    def answer(self):
        return self.reading.answer

    def export(self):
        meta, data = self.reading.export()
        meta["version"] = "regional-evidence/1"
        info = meta["region"]
        info.update(
            rule=self.rule,
            threshold=None if self.rule.endswith("_ratio") else 0.5,
            scores=(
                "cost-weighted fraction"
                if self.rule.endswith("_cost")
                else "area fraction"
            ),
            study="VizWiz answer grounding",
        )
        for k in ("near_boundary", "residual", "rounding"):
            del info[k]
        return meta, data

    def save(self, path):
        meta, data = self.export()
        exchange.save(path, meta, data)
        return meta


def head(rule):
    if rule not in e.NEW:
        raise ValueError("Unknown decision rule")
    return rule.replace("_ratio", "_area")


class Reader:
    """One vision pass serves words and optional region decisions."""

    def __init__(self, reader, rules=(e.PRIMARY,)):
        meta = json.loads(FIT.read_bytes())
        ink = json.loads(Path(app.require(CHECK, meta["ink"])).read_bytes())
        if (
            reader.about.get("arm") != "ink"
            or ink["arm"] != "ink"
            or ink["weights"] != reader.about.get("adapter_sha256")
            or meta["stage"] != "fit"
            or not rules
        ):
            raise ValueError("Expected the same Ink reader")
        self.reader = reader
        self.models = {}
        self.pins = {}
        self.rules = tuple(rules)
        for rule in self.rules:
            name = head(rule)
            if name in self.models:
                continue
            pin = meta["models"][name]["weights"]
            f = app.require(e.DIR / (name + ".safetensors"), pin)
            net = e.restore(f, name)
            if (
                sum(p.numel() for p in net.parameters())
                != meta["models"][name]["parameters"]
            ):
                raise ValueError("Unmatched prediction head")
            self.models[name] = net
            self.pins[name] = pin

    @torch.inference_mode()
    def inspect(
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
            sheet = reader.inspect(point.reveal_packet(page))
            photo = sheet.picture()
            q = reader.compose(*parts)
            line = q.lexical(reader.proc.tokenizer)
            if phrase and line is not None:
                line = line + SUFFIX
                q = reading.take(line)
            req = r.request(reader.proc, photo, q, typed=typed)

            def put(i, t, mark):
                if i:
                    raise RuntimeError("Unexpected batch")
                before_feedback(t, mark)

            ans, obs, hw = r.scan(
                reader.net,
                req,
                limit=limit,
                before_feedback=put if before_feedback is not None else None,
            )
            display = (
                line
                if typed
                else session.View(q.picture(), req.planes[-1], q.page, q.glyphs)
            )
            event = session.Result(
                ans, display, "photograph", len(req.ids), 0, False, False
            )
            turn = reading.Turn(q, sheet, typed, event)
            about = dict(reader.about)
            about["components"] = dict(
                about["components"],
                regional_evidence=sum(
                    p.numel() for net in self.models.values() for p in net.parameters()
                ),
            )
            about["parameters"] = sum(about["components"].values())
            reply = sightline.Reply(
                about,
                turn,
                "typed" if typed else "pictured",
                limit,
                tuple(map(r.field.shape, req.planes)),
            )
            a = e.prepare(obs, hw)
            logits = {m: e.logit(net, a, hw) for m, net in self.models.items()}
            out = {}
            for rule in self.rules:
                name = head(rule)
                v = logits[name]
                prob = r.sigmoid(v.astype(np.float64))
                pick = Surface(prob, e.decide(v, rule, photo.size))
                out[rule] = RegionAnswer(
                    point.Reading(reply, pick, self.pins[name]), rule
                )
            return out, obs, hw

    def ask(self, *parts, page, **options):
        return self.inspect(*parts, page=page, **options)[0][self.rules[0]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--page", required=True)
    for opt in ("--text", "--tokens", "--image", "--glyphs"):
        p.add_argument(opt, action=Segment, dest="parts")
    p.add_argument("--rule", choices=e.NEW, default=e.PRIMARY)
    p.add_argument(
        "--typed", action="store_true", help="Send the exact spelling of the question"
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
        answer = Reader(reader, (opt.rule,)).ask(
            *parts, page=page, typed=opt.typed, phrase=not opt.verbatim, limit=opt.limit
        )
        m = answer.save(opt.out)
    print(
        json.dumps(
            dict(
                text=m["text"],
                stop=m["stop"],
                rule=opt.rule,
                output=str(opt.out),
                box=m["region"]["box"],
                area=m["region"]["area"],
                note=m["region"]["note"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
