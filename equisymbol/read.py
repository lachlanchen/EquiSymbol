"""Ask one question directly or with a page. Both sides use visible streams."""

from __future__ import annotations
import argparse
from pathlib import Path
import json
from .visual_dialogue import reading, exchange, runtime

KINDS = ("text", "tokens", "image", "glyphs", "stream")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=runtime.ARMS, default="untouched")
    p.add_argument("--device", choices=("cpu", "0", "1"), default="cpu")
    p.add_argument(
        "--sight",
        action="store_true",
        help="Use the visual encoder even for exact alphabet matches",
    )
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--limit", type=int, default=192)
    for name in ("", "page-"):
        group = p.add_mutually_exclusive_group(required=not name)
        for kind in KINDS:
            group.add_argument(
                "--" + name + kind,
                metavar=dict(
                    text="TEXT",
                    tokens="JSON",
                    image="IMAGE",
                    glyphs="EQG",
                    stream="FOLDER",
                )[kind],
            )
    return p


def value(opt, prefix=""):
    for k in KINDS:
        x = getattr(opt, prefix + k)
        if x is not None:
            return reading.folder(x) if k == "stream" else exchange.read(k, x)
    return None


def run(opt):
    if opt.out.exists():
        raise FileExistsError("Choose a fresh output directory")
    q = value(opt)
    src = value(opt, "page_")
    with runtime.machine(opt.device) as device:
        model = runtime.load(opt.model, device=device)
        turn = reading.ask(model, q, page=src, sight=opt.sight, limit=opt.limit)
        meta, assets = turn.export(model)
        exchange.save(opt.out, meta, assets)
        print(
            json.dumps(
                dict(
                    text=meta["text"],
                    stop=meta["stop"],
                    path=meta["path"],
                    glyphs=str(opt.out / "answer.eqg"),
                    image=str(opt.out / "answer.png"),
                ),
                ensure_ascii=False,
            )
        )
        return meta


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
