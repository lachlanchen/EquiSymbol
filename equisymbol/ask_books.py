"""Ask a question using an optional, workstation-local visual library."""

from __future__ import annotations
from hashlib import sha256
import argparse
import json
from pathlib import Path

from . import read
from .visual_dialogue import consult, exchange, runtime


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    q = p.add_mutually_exclusive_group(required=True)
    for name in read.KINDS:
        q.add_argument("--" + name)
    p.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    p.add_argument("--model", choices=runtime.ARMS, default="predict")
    p.add_argument(
        "--expanded",
        action="store_true",
        help="Include the private character supplement for interactive reading only",
    )
    p.add_argument("--limit", type=int, default=192)
    p.add_argument(
        "--sight", action="store_true", help="Read even a typed question as a picture"
    )
    p.add_argument("--out", type=Path, required=True)
    return p


def export(reader, opening, turn):
    source, attachments = opening.export()
    if turn is not None:
        record, assets = turn.export(reader.model)
        if opening.sheet is not turn.page and opening.sheet != turn.page:
            raise ValueError("Wrong visual source")
        if attachments["entry.png"] != assets["page.png"]:
            raise ArithmeticError("The evidence and prompt disagree")
        # The inspected page already has an image and a complete serialized layer.
        for k in ("entry.png", *("entry/" + k for k in opening.sheet.assets())):
            target = "page" + k.removeprefix("entry")
            if assets[target] != attachments.pop(k):
                raise ArithmeticError("Damaged source view")
            source["files"].pop(k)
    else:
        if opening.sheet is not None:
            raise ValueError("Missing response")
        assets = {"question/" + k: v for k, v in opening.question.assets().items()}
        record = dict(model=reader.model.about, text=None, stop="unavailable")
    record.update(consultation=source, reference_model=reader.about["index"])
    assets.update({"reference/" + k: v for k, v in attachments.items()})
    record["files"] = {k: sha256(v).hexdigest() for k, v in assets.items()}
    return record, assets


def main(argv=None):
    p = parser()
    opt = p.parse_args(argv)
    if opt.out.exists() or not 1 <= opt.limit <= 512:
        p.error("Use a new directory and one to 512 decisions.")
    question = read.value(opt)
    with runtime.machine(opt.device) as device:
        model = runtime.load(opt.model, device=device)
        with consult.Books(model, expanded=opt.expanded) as reader:
            lookup, turn = reader.ask(question, limit=opt.limit, sight=opt.sight)
            meta, assets = export(reader, lookup, turn)
            exchange.save(opt.out, meta, assets)
            print(
                json.dumps(
                    dict(
                        status=lookup.status,
                        heading=lookup.title.text,
                        entry=lookup.table.title if lookup.sheet else None,
                        text=meta["text"],
                        stop=meta["stop"],
                        directory=str(opt.out),
                    ),
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()
