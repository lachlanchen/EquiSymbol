"""Write from source pictures, optionally resuming at any complete visual event."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .continuation import Continuation, History
from .feedback import readback
from .stream import Append, compose, decode
from .vision import save
from radial.stream_ink_sheet import sheet, unpack


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--writer",
        choices=("address", "repeat", "dense", "shared", "ahead", "displaced", "detached"),
        required=True,
    )
    p.add_argument("--release", help="SHA256 of the selected continuation's fit receipt")
    for field in ("question", "source"):
        for kind in ("", "-tokens", "-ink", "-image", "-mark"):
            p.add_argument("--" + field + kind, dest=field, action=Append)
    p.add_argument("--history", type=Path, help="previous output directory")
    p.add_argument("--through", type=int, help="keep the first N complete events before editing")
    p.add_argument("--edit", action="append", default=[], help="index=character in the old reply")
    p.add_argument("--edit-mark", action="append", default=[], help="index=image file in the old reply")
    p.add_argument("--maximum", type=int, default=192, help="new decisions, including stop")
    p.add_argument("--uncached", action="store_true")
    p.add_argument("--pictures-only", action="store_true")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--output", type=Path, required=True)
    return p


def chosen(args):
    if not args.question or args.output.exists() or args.output.is_symlink():
        raise ValueError("Provide a question and a fresh output folder")
    if args.writer == "address":
        if args.release is not None:
            raise ValueError("The original Address release is already pinned")
        from radial.ilm.redraw import FeedbackPen

        return Continuation(FeedbackPen(device=args.device), device=args.device)
    if not args.release:
        raise ValueError("A registered continuation requires --release")
    return Continuation.load(args.writer, args.release, device=args.device)


def edit(pipe, args):
    prior = History.load(args.history) if args.history else History()
    if args.through is not None:
        prior = prior.through(args.through)
    touched = set()
    for kind, items in (("text", args.edit), ("mark", args.edit_mark)):
        for rule in items:
            pos, separator, value = rule.partition("=")
            if not separator or not pos.isdecimal() or not value:
                raise ValueError("Give an index and one replacement")
            i = int(pos)
            if i in touched or (kind == "text" and len(value) != 1):
                raise ValueError("One edit per glyph")
            touched.add(i)
            view = pipe.prepare(decode(kind, value))
            if len(view) != 1:
                raise ValueError("One replacement glyph required")
            prior = prior.replace(i, view.working.cells[0])
    return prior


def run(args):
    if args.device == "cpu":
        torch.set_num_threads(1)
    pipe = chosen(args)
    q = compose(pipe, args.question, None)
    source = compose(pipe, args.source, None)
    prefix = edit(pipe, args)
    result = pipe.write(
        q,
        source,
        history=prefix,
        maximum=args.maximum,
        pictures_only=args.pictures_only,
        cache=not args.uncached,
    )
    reply = result.reply
    full = prefix.extend(reply)
    files = full.files()

    def record(tag, folio):
        if len(folio):
            payload = sheet(folio)
            if unpack(payload) != folio:
                raise ArithmeticError("The saved pictures changed")
            files[tag + ".html"] = payload
        return dict(fingerprint=folio.fingerprint, cells=len(folio))

    summary = dict(
        writer=args.writer,
        release=args.release,
        weights=reply.trace["weights"],
        cached=not args.uncached,
        pictures_only=args.pictures_only,
        stop=reply.stop,
        question=record("question", q.working.visual),
        source=record("source", source.working.visual) if source else None,
        prior=dict(events=len(prefix.events), **record("prior", prefix.visual)),
        suffix=dict(
            boundaries=reply.trace["boundaries"],
            origins=[v.record() for v in result.citations],
            **record("answer", reply.visual),
        ),
        history=full.visual.fingerprint,
    )
    if not args.pictures_only:
        post = result.spelling()
        summary["suffix"]["readings"] = dict(
            exact=post.text,
            cells=post.cells,
            holes=post.holes,
            token_ids=post.tokens(),
            interpreted=readback(reply, minimum=0),
            confident=readback(reply, minimum=0.8),
        )
    summary["files"] = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    save(args.output, summary, files)
    return summary


def main(argv=None):
    p = parser()
    try:
        evidence = run(p.parse_args(argv))
    except (OSError, ValueError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(evidence, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
