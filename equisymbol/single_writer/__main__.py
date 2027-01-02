"""Run an explicitly selected visual writer with one fixed state."""

from contextlib import contextmanager
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys

from . import desk, release


def parse(argv):
    parser = argparse.ArgumentParser(
        description="One trained visual writer. Open a local browser, or give one input and optional question.",
        allow_abbrev=False,
    )
    for which, prefix in (("passage", ""), ("question", "question-")):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(
            "--text" if not prefix else "--question", help="Type a " + which
        )
        group.add_argument(
            "--" + prefix + "file",
            type=Path,
            help="Read the " + which + " from an image, TXT, ID list, EQG or EQR",
        )
    parser.add_argument(
        "--mode", choices=("answer", "translate", "read", "number", "work")
    )
    parser.add_argument(
        "--layout", choices=("rows", "columns", "strokes", "letters"), default="rows"
    )
    parser.add_argument(
        "--out", type=Path, help="New directory for written marks and trace"
    )
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args(argv)
    page = args.text if args.file is None else args.file
    question = args.question if args.question_file is None else args.question_file
    if page is None:
        if question is not None or args.mode or args.out or args.layout != "rows":
            parser.error("Supply --text or --file")
        if not 0 <= args.port <= 65535:
            parser.error("Invalid port")
    else:
        args.mode = args.mode or ("answer" if question is not None else "read")
        if (args.mode == "answer") != (question is not None):
            parser.error("Only a page answer uses a question")
    return page, question, args


@contextmanager
def session(digest):
    import torch
    from research.vision_paths import gpu_lock
    from equisymbol.coherent_reading.reader import Reader

    torch.set_num_threads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "0":
        raise ValueError("Select GPU 0")
    with gpu_lock().open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("The project GPU is busy") from exc
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("A CUDA device with bfloat16 is required")
        free, total = torch.cuda.mem_get_info(0)
        if free < 14 << 30 or free < 0.85 * total:
            raise ValueError("Check CUDA memory availability")
        torch.cuda.set_per_process_memory_fraction(min(0.9, (16 << 30) / total), 0)
        torch.set_float32_matmul_precision("high")
        with Reader() as reader:
            yield desk.assemble(reader, digest)


def main(argv=None):
    p, q, args = parse(sys.argv[1:] if argv is None else argv)
    try:
        digest, _, recommend = release.model()
        if not recommend:
            print(
                "Research model · Some tasks missed the comparison with individual fits.",
                file=sys.stderr,
            )
        with session(digest) as app:
            if p is None:
                from .interface import serve

                serve(app, recommend, args.port, not args.no_open)
                return 0
            result = app.submit(p, args.mode, q, layout=args.layout)
            if args.out:
                result.save(args.out)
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
            limited = (
                result.report.get("status") in ("limit", "empty")
                or result.report.get("translation", {}).get("complete") is False
            )
            return 3 if limited else 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
        print("Single writer · " + str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
