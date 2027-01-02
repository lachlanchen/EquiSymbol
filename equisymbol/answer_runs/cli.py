"""One-shot reading and translation, or the local interactive application."""

import argparse
import json
from pathlib import Path
import sys


def parse(argv):
    ap = argparse.ArgumentParser(
        description="Read a printed passage, quote from it, or write in Chinese. Without input, open the local application."
    )
    input_group = ap.add_mutually_exclusive_group()
    input_group.add_argument(
        "--file", type=Path, help="Picture, text file, JSON reader IDs, EQG or EQR"
    )
    input_group.add_argument("--text", help="Passage to read")
    q = ap.add_mutually_exclusive_group()
    q.add_argument("--question", help="Find a span answering this question")
    q.add_argument(
        "--question-file",
        type=Path,
        help="Question picture, glyph file, text or token IDs",
    )
    ap.add_argument(
        "--mode",
        choices=("translate", "read", "answer"),
        help="Translation by default, quotation if a question is given",
    )
    ap.add_argument(
        "--out", type=Path, help="New folder for glyph streams, pictures, IDs and trace"
    )
    ap.add_argument(
        "--single",
        action="store_true",
        help="Decline a long translation instead of splitting it",
    )
    ap.add_argument(
        "--replace",
        metavar="INDEX=FILE.eqr",
        help="Experimental. Substitute one run of glyphs before feedback, indexing from zero",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=0,
        help="Local port, allocated automatically by default",
    )
    ap.add_argument(
        "--no-open",
        action="store_true",
        help="Print the address and wait without opening a browser",
    )
    ap.add_argument(
        "--reader",
        choices=("page", "small"),
        help="Ask with the page writer (default) or the small CPU selector",
    )
    args = ap.parse_args(argv)
    page = args.file if args.file is not None else args.text
    question = args.question_file if args.question_file is not None else args.question
    if not 0 <= args.port <= 65535:
        ap.error("Invalid local port")
    if page is None:
        if (
            any(x is not None for x in (args.out, question, args.replace, args.mode))
            or args.single
        ):
            ap.error("Supply --text or --file")
    else:
        if args.port or args.no_open:
            ap.error("Use server options only without a passage")
        args.mode = args.mode or ("answer" if question is not None else "translate")
        if (question is not None) != (args.mode == "answer"):
            ap.error("Supply a question for answer mode only")
        if (args.replace is not None or args.single) and args.mode != "translate":
            ap.error("Replacement and passage splitting are translation options")
        if args.out is not None and args.out.exists():
            ap.error("Choose a new output directory")
    if args.reader is not None and args.mode != "answer":
        ap.error("Supply --reader only with a question")
    return page, question, args


def main(argv=None):
    page, q, opt = parse(argv)
    try:
        from equisymbol.phrase_ink.cli import replace
        from .desk import session

        full = (
            page is None
            or opt.mode == "translate"
            or (opt.mode == "answer" and opt.reader != "small")
        )
        with session(full) as desk:
            if page is None:
                from .server import serve

                serve(desk, opt.port, not opt.no_open)
                return 0
            ans = desk.submit(
                page,
                opt.mode,
                q,
                reader=opt.reader,
                multiple=not opt.single,
                replace=replace(opt.replace) if opt.replace else None,
            )
            if opt.out:
                ans.save(opt.out)
            print(
                json.dumps(
                    dict(text=ans.reply.text if ans.reply else "", trace=ans.report),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            if ans.report.get("status") == "declined":
                return 0
            return (
                0
                if (
                    ans.reply
                    and ans.report["status"] != "limit"
                    and ans.report.get("translation", {}).get("complete", True)
                )
                else 3
            )
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
        print("EquiSymbol · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
