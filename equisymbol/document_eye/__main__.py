"""Read once at the command line or open one private reading desk."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--serve",
        action="store_true",
        help="Stay on this computer and serve the loopback web page",
    )
    p.add_argument("--port", type=int, default=8269)
    p.add_argument(
        "--writer",
        action="store_true",
        help="Also load the local 8B visual writer on GPU 0",
    )
    p.add_argument(
        "--shelf",
        action="store_true",
        help="Include locally installed book plates in Illustrate",
    )
    p.add_argument(
        "--folder", type=Path, help="Folder containing the page-reader-v1.json manifest"
    )
    p.add_argument("--pin", help="Check the SHA-256 of the page reader manifest")
    p.add_argument(
        "--book-index",
        type=Path,
        help="Create or verify a private PDF index and reuse it for new questions",
    )
    p.add_argument("--out", type=Path, help="New output directory for one request")
    p.add_argument(
        "--mode",
        choices=("extract", "wide", "whole", "guided", "compare", "ask", "illustrate"),
    )
    for part in ("page", "question"):
        opts = p.add_mutually_exclusive_group()
        opts.add_argument("--" + part, help="Literal text")
        opts.add_argument(
            "--" + part + "-file",
            type=Path,
            help=(
                "Image, trusted PDF, image folder or glyph stream (.eqg)"
                if part == "page"
                else "Question image or glyph stream (.eqg)"
            ),
        )
        opts.add_argument(
            "--" + part + "-ids",
            nargs="+",
            type=int,
            help="Native EquiSymbol token IDs",
        )
    a = p.parse_args(argv)
    if not 1024 <= a.port <= 65535:
        p.error("Use a local port from 1024 through 65535.")
    if a.shelf:
        a.writer = True
    if a.pin is not None and (len(a.pin) != 64 or set(a.pin) - set("0123456789abcdef")):
        p.error("Use a 64-character lowercase SHA-256 digest.")
    for key in ("question", "page"):
        for suffix in ("_file", "_ids"):
            value = getattr(a, key + suffix)
            if value is not None:
                setattr(a, key, value)
    if a.book_index is not None and (
        a.serve or a.page_file is None or a.page_file.suffix.lower() != ".pdf"
    ):
        p.error("Use --book-index with a trusted --page-file PDF outside server mode.")
    if a.serve:
        if any(x is not None for x in (a.question, a.page, a.out, a.mode)):
            p.error("Enter page and question in the browser when using --serve.")
    else:
        if a.out is None or a.out.exists() or a.out.is_symlink():
            p.error("Use --out with a new directory.")
        if a.question is None:
            p.error("Supply a question as text, native IDs or a file.")
        if a.mode is not None and (
            (a.mode in ("ask", "illustrate")) != (a.page is None)
        ):
            p.error("Use --page for page modes. Leave it out for Ask and Illustrate.")
        if not a.writer and (a.page is None or a.mode not in (None, "extract")):
            p.error(
                "CPU mode takes a page and question. Add --writer to write an answer."
            )
    return a


def main(argv=None):
    args = arguments(argv)
    os.umask(0o077)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not args.writer:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    from .session import open_reader, HOME

    torch.set_num_threads(1)
    with open_reader(
        folder=args.folder or HOME, pin=args.pin, writer=args.writer, shelf=args.shelf
    ) as model:
        if args.serve:
            from .desk import serve

            serve(model, args.port)
            return
        page = (
            model.page(args.page_file, cache=args.book_index)
            if args.book_index is not None
            else args.page
        )
        reply = model.ask(args.question, page=page, mode=args.mode)
        reply.save(args.out)
        r = reply.record
        summary = dict(mode=r["mode"], seconds=r["seconds"], folder=str(args.out))
        if "reply" in r:
            summary["answer"] = r["reply"]
        else:
            e = r["evidence"]
            summary["evidence"] = {
                k: e[k] for k in ("stop", "readback_kind", "readback")
            }
            summary["page_clipped"] = e["source"]["clipped"]
            if "volume" in r:
                summary["volume"] = {
                    k: r["volume"][k] for k in ("selected", "pages", "method", "ties")
                }
            for name, w in r["written"].items():
                summary[name] = {k: w["answer"][k] for k in ("valid", "stop", "text")}
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
