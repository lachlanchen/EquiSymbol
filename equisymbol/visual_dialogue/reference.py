"""A local visual dictionary operation on the same trunk as ordinary dialogue."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter

import torch
from safetensors.torch import load_file

from radial.ilm.tokens import lexicon
from radial.stream_folio import png
from equisymbol.visible_reply import Carrier
from . import (
    library,
    network,
    volume,
    session,
    prompt,
    exchange,
    runtime,
    inline,
    inline_reading,
)

STUDY = "visual-library"
WEIGHTS = runtime.MODELS.parent / STUDY / "book.safetensors"
RECEIPT = runtime.RELEASE.parent / STUDY / "fit.json"


@dataclass(frozen=True)
class Consultation:
    request: session.View
    title: object
    status: str
    page: volume.Table | None
    reply: library.Reply | inline.Mixed | None
    elapsed: dict
    mixed: bool = False

    def export(self, about):
        assets = {
            "title.eqg": self.title.displayed.payload,
            "title.png": exchange.preview(self.title.displayed.ink),
            "title-raw.eqg": Carrier.make(lexicon(), self.title.raw).payload,
        }
        record = dict(
            reader=about,
            output_mode="mixed" if self.mixed else "originals",
            elapsed=self.elapsed,
            status=self.status,
            question=exchange.view(assets, "question", self.request),
            title=self.title.record(),
        )
        if self.page is not None:
            image, boxes = self.page.render()
            assets["entry.png"] = png(image)
            record["entry"] = dict(
                head=self.page.title, slots=self.page.records(), boxes=boxes
            )
            assets["answer.eqg"] = self.reply.packet.payload
            assets["answer.png"] = exchange.preview(self.reply.packet.ink)
            for j, g in enumerate(self.reply.packet.ink.cells):
                assets[f"returned/{j+1}.png"] = png(g.original())
            record["answer"] = self.reply.record()
            if self.mixed:
                assets["answer-raw.eqg"] = Carrier.make(
                    lexicon(), self.reply.raw.strip_labels()
                ).payload
                record["segments"] = []
                for i, (part, image) in enumerate(
                    inline_reading.runs(self.reply, self.page), 1
                ):
                    name = f"runs/{i}.png"
                    assets[name] = image
                    record["segments"].append(dict(**part, file=name))
        record["files"] = {k: sha256(b).hexdigest() for k, b in assets.items()}
        return record, assets


class Reader:
    def __init__(self, model, book, update, identity, writer=None):
        self.writer = writer
        self.model = model
        self.book = book
        self.update = update
        self.about = identity

    @classmethod
    def open(
        cls,
        model,
        arm,
        *,
        expected=None,
        characters=None,
        mixed=None,
        inline_expected=None,
    ):
        if (mixed is not None and arm != "adapted") or (
            mixed is None and inline_expected is not None
        ):
            raise ValueError(
                "A mixed writer requires a trained page reader and an explicit law"
            )
        if arm not in ("untouched", "adapted"):
            raise ValueError("Select untouched or adapted")
        net = None
        weight = None
        if arm == "adapted":
            proof = json.loads(RECEIPT.read_bytes())
            weight = runtime.sha(WEIGHTS)
            if not (
                proof["gpu"]["base"]["sha256"] == model.about["base"]
                and proof["gpu"]["revision"] == model.about["revision"]
                and proof["weights"] == weight
                and proof["parameters"] == 6225920
                and proof["order"]["steps"] == 1024
                and proof["initial"] != proof["terminal"]
                and proof["weight_bytes"] == WEIGHTS.stat().st_size
            ):
                raise ValueError("Unrecognized library reader")
            state = load_file(WEIGHTS)
            if any(
                t.dtype != torch.float32 or not torch.isfinite(t).all()
                for t in state.values()
            ):
                raise ValueError("Damaged book update")
            net = network.Update(model.trunk)
            net.load_state_dict(state, strict=True)
            net.eval().requires_grad_(False).to(model.trunk.device)
        if expected is not None and expected != weight:
            raise ValueError("Different book update requested")
        identity = dict(
            source=model.about["source"],
            base=model.about["base"],
            revision=model.about["revision"],
            arm=arm,
            weights=weight,
            shelf=volume.DIGEST,
            device=str(model.trunk.device),
            extra_parameters=0
            if net is None
            else sum(p.numel() for p in net.parameters()),
        )
        writer = None
        if mixed is not None:
            writer, info = inline_reading.restore(
                model, mixed, RECEIPT, inline_expected
            )
            identity["inline"] = info
            identity["extra_parameters"] += info["parameters"]
        book = volume.library()
        if characters is not None:
            from .characters import Characters

            try:
                book = Characters.open(book, characters)
            except BaseException:
                book.close()
                raise
            identity["characters"] = book.edition
        return cls(model, book, net, identity, writer)

    def close(self):
        self.book.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    @torch.inference_mode()
    def consult(
        self, question, *, head_event=None, mark_event=None, intervene=None, mixed=False
    ):
        if mixed and self.writer is None:
            raise ValueError("This session has no mixed writer")
        with self.model.lock:
            return self._consult(question, head_event, mark_event, intervene, mixed)

    def _consult(self, question, head_event, mark_event, intervene, mixed):
        start = perf_counter()
        model = self.model
        view = session.show(model.proc, model.detector, question, prompt.ASK)
        loaded = perf_counter()
        (title,) = library.titles(model.trunk, model.proc, [view.plane], self.update)
        opened = perf_counter()
        table, status = library.read_page(self.book, title)
        if head_event is not None:
            head_event(title, table, status)
        arranged = perf_counter()
        answer = None
        if table is not None:
            page = library.photograph(model.proc, table)
            jobs = [(view.plane, page, table)]
            if mixed:
                (answer,) = inline.generate(
                    model.trunk,
                    model.proc,
                    self.writer,
                    jobs,
                    before_feedback=mark_event,
                    intervene=intervene,
                )
            else:
                (answer,) = library.select(
                    model.trunk,
                    model.proc,
                    jobs,
                    self.update,
                    before_feedback=mark_event,
                    intervene=intervene,
                )
        end = perf_counter()
        return Consultation(
            view,
            title,
            status,
            table,
            answer,
            dict(
                camera_s=loaded - start,
                read_s=opened - loaded,
                lookup_s=arranged - opened,
                write_s=end - arranged,
                total_s=end - start,
            ),
            mixed=mixed,
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("question", help="Words or input filename")
    cli.add_argument(
        "--as",
        dest="kind",
        choices=["text", "image", "glyphs", "tokens", "layout"],
        default="text",
    )
    cli.add_argument("--arm", choices=["untouched", "adapted"], required=True)
    cli.add_argument("--device", choices=["0", "1", "cpu"], default="cpu")
    cli.add_argument("--expected", help="Expected SHA-256 of the book weights")
    cli.add_argument("--characters", help="SHA-256 of the private character edition")
    cli.add_argument(
        "--inline",
        choices=inline.ARMS,
        help="Interleave type and original pieces (requires --arm adapted)",
    )
    cli.add_argument("--inline-expected", help="SHA-256 of the mixed writer weights")
    cli.add_argument("--out", required=True)
    args = cli.parse_args()
    if (
        args.inline
        and args.arm != "adapted"
        or (args.inline_expected and not args.inline)
    ):
        cli.error("Provide --arm adapted and --inline split or flat")
    question = exchange.read(args.kind, args.question)
    with runtime.machine(args.device) as device:
        model = runtime.load("untouched", device=device)
        with Reader.open(
            model,
            args.arm,
            expected=args.expected,
            characters=args.characters,
            mixed=args.inline,
            inline_expected=args.inline_expected,
        ) as reader:
            result = reader.consult(question, mixed=bool(args.inline))
            manifest, assets = result.export(reader.about)
            exchange.save(args.out, manifest, assets)
    print(
        json.dumps(
            dict(
                headword=result.title.text,
                status=result.status,
                actions=getattr(result.reply, "actions", None),
                segments=manifest.get("segments"),
                stop=result.reply.stop if result.reply else None,
                seconds=result.elapsed["total_s"],
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
