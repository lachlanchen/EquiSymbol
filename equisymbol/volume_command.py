"""Offline command for a question with inspectable evidence and page intervention."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description="Read a document locally and show what changes when one page is removed."
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--document",
        type=Path,
        help="PDF, image, UTF-8 .txt or .md, .eqg or JSON array of native IDs",
    )
    g.add_argument("--text", help="Source passage")
    g.add_argument(
        "--page",
        type=Path,
        action="append",
        help="One separate screen or stream per file. Repeat in reading order.",
    )
    q = p.add_mutually_exclusive_group(required=True)
    q.add_argument("--ask", help="Question, up to 256 glyphs")
    q.add_argument(
        "--read", type=Path, help="Question as an image, .txt, .eqg or .json"
    )
    p.add_argument(
        "--out", required=True, type=Path, help="New private output directory"
    )
    p.add_argument("--first", type=int, default=1, help="First PDF page (one-based)")
    p.add_argument("--last", type=int, help="Last PDF page (included)")
    p.add_argument("--drop", type=int, help="Page, line or block for the second view")
    p.add_argument(
        "--compare",
        action="store_true",
        help="Also show the trained single-region search",
    )
    a = p.parse_args(argv)
    if a.document is None and (a.first != 1 or a.last is not None):
        p.error("Page ranges require a PDF document")
    if a.out.exists() or a.out.is_symlink():
        p.error("Choose an unused output directory")
    if (
        a.first < 1
        or (a.last is not None and a.last < a.first)
        or (a.drop is not None and a.drop < 1)
    ):
        p.error("Invalid page range")
    return a


def main(argv=None):
    os.umask(0o077)
    a = arguments(argv)
    tic = perf_counter()
    import torch

    torch.set_num_threads(1)
    from .across import Reader

    try:
        reader = Reader.load()
        now = perf_counter()
        if a.page:
            book = reader.sheets(a.page)
        else:
            book = reader.open(
                a.document if a.document is not None else a.text,
                first=a.first,
                last=a.last,
            )
        opened = perf_counter()
        response = book.ask(a.read if a.read is not None else a.ask)
        answered = perf_counter()
        packet = response.pack(drop=a.drop, compare=a.compare)
        packet.save(a.out)
        d = packet.record
        print(
            json.dumps(
                dict(
                    directory=str(a.out.absolute()),
                    review=str(a.out.absolute() / "index.html"),
                    answer=d["full"]["proposal"]["text"],
                    location=d["full"]["location"],
                    unit=d["unit"],
                    removed=d["removed"],
                    readable=len(d["effects"]),
                    unreadable=len(d["unreadable"]),
                    dropped=d["no_readings"],
                    model=d["mode"],
                    seconds=dict(
                        restore=now - tic,
                        open=opened - now,
                        answer=answered - opened,
                        export=perf_counter() - answered,
                    ),
                ),
                ensure_ascii=True,
                allow_nan=False,
            )
        )
    except (ValueError, TypeError, OSError, RecursionError) as exc:
        raise SystemExit(f"Cannot read document. {exc}") from exc


if __name__ == "__main__":
    main()
