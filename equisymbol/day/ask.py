"""File and terminal access to the same native engine as the visual desk."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys

from ..glyphs import Reader, PDFPage
from . import workbook


def run(arguments):
    parser = argparse.ArgumentParser(
        prog="ilm-glyphs ask",
        description="Give two fields to a native reader. Save actual marks and regions in a new directory.",
        epilog="Files can be images, .eqg packets, .txt passages, or .json arrays of native IDs. "
        "Use this model's own IDs. For history give only a question and optionally --volume.",
    )
    parser.add_argument("--reader", choices=list(workbook.READERS), default="cited")
    for key in ("page", "question"):
        g = parser.add_mutually_exclusive_group(required=key == "question")
        g.add_argument("--" + key, help="Typed " + key)
        g.add_argument(
            "--" + key + "-file",
            type=Path,
            metavar="FILE",
            help="Printed or saved " + key,
        )
    parser.add_argument(
        "--previous",
        type=Path,
        help="Earlier question.eqg or conversation memory.eqm on this page",
    )
    parser.add_argument(
        "--page-number",
        type=int,
        metavar="N",
        help="For a trusted PDF in --page-file, render page N (first is 1)",
    )
    parser.add_argument("--volume", choices=workbook.drawings.CHOICES)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Create this directory. Parent must exist.",
    )
    args = parser.parse_args(arguments)
    root = Path(os.environ.get("ILM_CALLER_DIRECTORY", os.getcwd()))

    def read(field):
        p = getattr(args, field + "_file")
        return root / p if p is not None else getattr(args, field)

    page = read("page")
    if args.reader == "history":
        if page is not None or args.previous:
            parser.error("History takes a question about one character")
        page = args.volume
    elif page is None or args.volume:
        parser.error("Pass a page and a question for this reader")
    if args.page_number is not None:
        if not args.page_file or args.page_number < 1:
            parser.error(
                "Give a trusted PDF with --page-file and a positive page number"
            )
        page = PDFPage(page, args.page_number)
    elif isinstance(page, Path) and page.suffix.lower() == ".pdf":
        parser.error("Choose the PDF page with --page-number N")
    if args.previous and not workbook.READERS[args.reader]["previous"]:
        parser.error("This model handles single questions")
    folder = root / args.out
    if folder.exists() or folder.is_symlink() or not folder.parent.is_dir():
        parser.error("Give a new folder inside an existing directory")
    try:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import torch

        torch.set_num_threads(1)
        reading = Reader(args.reader).ask(
            page,
            read("question"),
            previous=root / args.previous if args.previous else None,
        )
        reading.save(folder)
        ans = reading.answer
        print(
            json.dumps(
                dict(
                    reader=args.reader,
                    action=reading.record["action"],
                    text=ans.text if ans else None,
                    marks=len(ans) if ans else 0,
                    eqg=str(folder / "answer.eqg") if ans else None,
                    used_previous=reading.record["used_previous"],
                    record=str(folder / "record.json"),
                ),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        return 0
    except (ValueError, OSError, RuntimeError, ArithmeticError, IndexError) as e:
        print("Cannot read or save the request. " + str(e), file=sys.stderr)
        return 1
