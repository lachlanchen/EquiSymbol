"""Read a sequence of local questions on one page without running a server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from ..glyphs import PDFPage, Reader
from . import workbook


def run(argv):
    p = argparse.ArgumentParser(
        prog="ilm-glyphs read",
        description="Open a single page. Repeat --question and --question-file in reading order.",
        epilog="Each numbered directory contains the actual glyphs and their locations. Check answers against the original page.",
    )
    p.add_argument(
        "--reader",
        choices=[name for name in ("cited", "english") if name in workbook.READERS],
        default="cited",
    )
    page = p.add_mutually_exclusive_group(required=True)
    page.add_argument("--page", help="Typed passage")
    page.add_argument(
        "--page-file", type=Path, help="Image, EQG stream, text, ID array or local PDF"
    )
    p.add_argument(
        "--page-number", type=int, help="Required for PDF input. The first page is 1."
    )
    p.add_argument("--question", dest="queries", action="append", metavar="TEXT")
    p.add_argument(
        "--question-file",
        dest="queries",
        type=Path,
        action="append",
        metavar="FILE",
        help="One printed question, EQG file, text or ID array",
    )
    p.add_argument(
        "--independent",
        action="store_true",
        help="Clear question history between readings",
    )
    p.add_argument("--out", required=True, type=Path, help="A new output directory")
    args = p.parse_args(argv)
    if not args.queries:
        p.error("Use --question or --question-file at least once")
    root = Path(os.environ.get("ILM_CALLER_DIRECTORY", os.getcwd()))
    args.out = root / args.out
    args.queries = [root / q if isinstance(q, Path) else q for q in args.queries]
    src = root / args.page_file if args.page_file is not None else args.page
    pdf = args.page_file is not None and args.page_file.suffix.lower() == ".pdf"
    if args.page_number is not None:
        if not pdf or args.page_number < 1:
            p.error("Choose a PDF and a positive page number")
        src = PDFPage(src, args.page_number)
    elif pdf:
        p.error("Choose --page-number for this PDF")
    if args.out.exists() or args.out.is_symlink() or not args.out.parent.is_dir():
        p.error("Use a new output directory under an existing folder")
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch

    torch.set_num_threads(1)
    reader = Reader(args.reader)
    rows = []
    with reader.open(src) as book:
        args.out.mkdir(mode=0o700)
        for i, query in enumerate(args.queries, 1):
            if args.independent:
                book.reset()
            start = perf_counter()
            reading = book.ask(query)
            elapsed = perf_counter() - start
            folder = reading.save(args.out / f"{i:03d}")
            h = hashlib.sha256((folder / "record.json").read_bytes()).hexdigest()
            rows.append(
                dict(
                    turn=i,
                    record=folder.name + "/record.json",
                    sha256=h,
                    action=reading.record["action"],
                    history=reading.record["used_previous"],
                    seconds=elapsed,
                )
            )
            print(json.dumps(rows[-1]), flush=True)
    report = dict(
        reader=args.reader,
        independent=args.independent,
        rows=rows,
        open_including_restore_s=book.open_s,
        restore_s=book.restore_s,
    )
    with (args.out / "index.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    return 0
