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
        help="Experimental. Substitute one mark of ink before feedback, indexing from zero",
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
    return page, question, args


def intervention(value):
    from equisymbol.paired_stream import PairedStrip

    where, has, name = value.partition("=")
    if not has or not name or not where.isdecimal():
        raise ValueError("Supply zero-based index and a single-cell EQR file")
    path = Path(name)
    if path.stat().st_size > 16 << 20:
        raise ValueError("Expected one glyph")
    mark = PairedStrip.loads(path.read_bytes(), limit=1).reading.cells[0]
    pos = int(where)
    seen = []

    def alter(i, cell):
        if i == pos:
            seen.append(i)
            return mark
        return cell

    return alter, seen


def main(argv=None, *, config=None):
    page, q, opt = parse(argv)
    try:
        import torch
        from .desk import Session
        from .service import serve

        torch.set_num_threads(1)
        with Session(**(config or {})) as desk:
            if page is None:
                serve(desk, opt.port, not opt.no_open)
                return 0
            edit, seen = (
                intervention(opt.replace) if opt.replace is not None else (None, None)
            )
            result = desk.submit(
                page, opt.mode, q, multiple=not opt.single, replace=edit
            )
            if seen is not None:
                if not seen:
                    raise ValueError(
                        "No glyph at that position before the writer stopped"
                    )
                result.report["intervened_at"] = seen[0]
            if opt.out:
                result.save(opt.out)
            print(
                json.dumps(
                    dict(
                        text=result.reply.text if result.reply else "",
                        trace=result.report,
                    ),
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
            if not result.reply or not result.report.get("translation", {}).get(
                "complete", True
            ):
                return 3
            return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as error:
        print("EquiSymbol · " + str(error), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
