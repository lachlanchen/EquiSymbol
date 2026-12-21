"""Open one page on the CPU. Repeat --question-text, --question-image,
--question-tokens or --question-glyphs in any order. Every answer has its own
directory and glyph streams. Without a decision checkpoint all answers are
proposals, even when a page has no supporting text. The weights are local.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter
import torch

from . import read_quote as io, quote_or_silence as s
from .repeated_quotation import Sheet


class Question(argparse.Action):
    def __call__(self, parser, args, values, option_string=None):
        key = option_string.removeprefix("--question-")
        parts = getattr(args, self.dest, None) or []
        parts.append((key, values))
        setattr(args, self.dest, parts)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    io.argument(p, "", "PAGE")
    for kind in ("text", "image", "tokens", "glyphs"):
        p.add_argument(
            "--question-" + kind, dest="questions", action=Question, metavar="QUESTION"
        )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--check", type=Path, help="optional CPU abstention checkpoint calibration.json"
    )
    p.add_argument("--sha256", help="independent hash of the calibration record")
    a = p.parse_args(argv)
    if bool(a.check) != bool(a.sha256):
        p.error("Supply --check and --sha256 together")
    if not a.questions:
        p.error("Supply one or more questions")
    if a.out.exists():
        p.error("Choose a new output directory")
    return a


def question(part):
    q = argparse.Namespace(**dict.fromkeys(("text", "image", "tokens", "glyphs")))
    kind, value = part
    setattr(q, kind, value)
    return io.value(q, "")


def restore(args):
    if args.check:
        return s.Reader.load(args.check, args.sha256, device="cpu", capture=False)
    return s.System.load(s.DEEP, s.READER, device="cpu", capture=False)


def ask(sheet, query):
    result = sheet.read(query)
    if isinstance(result, s.Verdict):
        return io.prepare(result.proposal, result)
    return io.prepare(result)


def main(argv=None):
    a = arguments(argv)
    torch.set_num_threads(1)
    start = perf_counter()
    model = restore(a)
    restored = perf_counter()
    sheet = Sheet(model, io.value(a, ""))
    opened = perf_counter()
    replies = []
    a.out.mkdir(parents=True, exist_ok=False)
    for j, part in enumerate(a.questions, 1):
        directory = f"{j:03d}"
        tick = perf_counter()
        metadata, files = ask(sheet, question(part))
        seconds = perf_counter() - tick
        io.save(a.out / directory, metadata, files)
        event = dict(
            index=j,
            directory=directory,
            kind=part[0],
            seconds=seconds,
            **{k: metadata[k] for k in ("status", "text", "interval", "score")},
        )
        replies.append(event)
        print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
    info = dict(
        reader=s.READER,
        decision=a.sha256,
        device="cpu",
        restore_s=restored - start,
        page_s=opened - restored,
        marks=len(sheet.page),
        replies=replies,
    )
    (a.out / "index.json").write_text(
        json.dumps(info, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
