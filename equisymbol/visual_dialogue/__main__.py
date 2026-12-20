"""Read pictures, words or glyph packets and write a new, inspectable answer."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

from . import exchange, runtime


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--device",
        choices=["cpu", "0", "1"],
        default="cpu",
        help="CPU or the physical GPU index",
    )
    ap.add_argument("--model", choices=runtime.ARMS, required=True)
    ap.add_argument("--expected", help="External SHA-256 of an adapter")
    ap.add_argument(
        "--pointer",
        help="Optional SHA-256 of the separately trained visual location manifest",
    )
    ap.add_argument(
        "--typed",
        action="store_true",
        help="Submit the question directly as text. Default prints it first.",
    )
    ap.add_argument("--limit", type=int, default=192)
    for role in ("page", "question"):
        group = ap.add_mutually_exclusive_group(required=role == "question")
        for k in ("image", "glyphs", "layout", "tokens", "text"):
            label = "--" + role + ("-" + k if k != "text" else "")
            group.add_argument(label, metavar=k.upper(), dest=role + "_" + k)
    ap.add_argument(
        "--replace",
        metavar="INDEX=IMAGE",
        action="append",
        default=[],
        help="Replace a detected word with a picture, or use INDEX=- to remove it",
    )
    ap.add_argument("--out", type=Path, required=True)
    return ap


def source(opt, role):
    for k in ("image", "glyphs", "layout", "tokens", "text"):
        item = getattr(opt, role + "_" + k)
        if item is not None:
            return exchange.read(k, item)
    return None


def run(opt):
    t = perf_counter()
    if opt.out.exists():
        raise FileExistsError("Choose a fresh output directory")
    if opt.typed and not opt.question_text:
        raise ValueError("Only the plain question has a typed control")
    if not 0 < opt.limit <= 1024:
        raise ValueError("Use a limit between 1 and 1024")
    if opt.pointer and not any(
        v is not None for k, v in vars(opt).items() if k.startswith("page_")
    ):
        raise ValueError("The optional quotation requires a page")
    q = source(opt, "question")
    page = source(opt, "page")
    changes = dict(map(exchange.edit, opt.replace))
    if len(changes) != len(opt.replace):
        raise ValueError("One replacement per position")
    with runtime.machine(opt.device) as device:
        model = runtime.load(
            opt.model, device=device, pointer=opt.pointer, expected=opt.expected
        )
        ready = perf_counter()
        with model.stream(page, reuse=False) as opened:
            if changes:
                opened.replace(changes)
            result = opened.write(q, limit=opt.limit, typed=opt.typed)
            written = perf_counter()
            quoted = (
                opened.quote(result.request, typed=opt.typed, spell=True)
                if opt.pointer
                else None
            )
            manifest, assets = exchange.export(model, opened, result, quote=quoted)
            manifest["timing"] = {
                "through_load_s": ready - t,
                "reading_and_writing_s": written - ready,
                "quotation_and_packing_s": perf_counter() - written,
            }
            exchange.save(opt.out, manifest, assets)
            summary = dict(
                model=opt.model,
                answer=result.answer.text,
                stop=result.answer.stop,
                complete=result.answer.complete,
                folder=str(opt.out),
            )
            print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    tool = parser()
    try:
        run(tool.parse_args())
    except (
        ValueError,
        KeyError,
        RuntimeError,
        OSError,
        OverflowError,
        IndexError,
        TypeError,
    ) as exc:
        tool.exit(2, f"Visual input failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
