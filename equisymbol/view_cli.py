"""The workstation interface for independent Lines reads on a dedicated GPU."""

import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 1 << 20


def parser():
    p = argparse.ArgumentParser(
        prog="ilm-view",
        allow_abbrev=False,
        description="Answer a short question from an English passage with EquiSymbol Lines on the first GPU.",
    )
    for name in ("page", "ask"):
        g = p.add_mutually_exclusive_group()
        g.add_argument("--" + name, metavar="TEXT")
        g.add_argument(
            "--" + name + "-file",
            type=Path,
            metavar="FILE",
            help="Photo, text file, JSON IDs, EQG, EQW or framed PNG",
        )
    p.add_argument(
        "--auto",
        action="store_true",
        help="For image pages, let a trained selector choose Lines or local Qwen3-VL-2B. Direct glyphs and text still use Lines.",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--batch",
        type=Path,
        metavar="JSONL",
        help="Read one independent question per line. Use - for stdin.",
    )
    group.add_argument(
        "--serve",
        action="store_true",
        help="Open the local reading desk on http://127.0.0.1:8269",
    )
    p.add_argument(
        "--out",
        type=Path,
        help="New folder for answers, source glyphs and offline pages",
    )
    return p


def validate(args):
    sides = [
        any(getattr(args, k + x) is not None for x in ("", "_file"))
        for k in ("page", "ask")
    ]
    if args.serve or args.batch is not None:
        if any(sides):
            raise ValueError("Separate --batch or --serve from a single question")
    elif not all(sides):
        raise ValueError("Provide both a page and a question")
    if args.serve:
        if args.out is not None:
            raise ValueError("The browser saves only on request")
        return
    if not args.out or os.path.lexists(args.out):
        raise ValueError("Choose a new output directory")
    if args.batch and args.batch != Path("-") and not args.batch.is_file():
        raise ValueError("Missing batch file")


def entry(data, here):
    if not isinstance(data, dict) or len(data) != 2:
        raise ValueError("Use a page and a question")
    obj = {}
    for key in ("page", "ask"):
        other = key + "_file"
        direct = data.get(key)
        path = data.get(other)
        if (key in data) == (other in data) or not isinstance(
            data[key if key in data else other], str
        ):
            raise ValueError("Use either " + key + " or " + other)
        obj[key] = direct
        obj[other] = (here / path) if path is not None else None
    return argparse.Namespace(**obj)


def unique(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated input key")
    return data


def entries(stream, here):
    # Keep the stream incremental. A damaged row cannot impersonate the next case.
    i = 0
    while line := stream.readline(LIMIT + 1):
        if len(line) > LIMIT:
            while line and not line.endswith(b"\n"):
                line = stream.readline(LIMIT + 1)
            yield i, None
        else:
            try:
                obj = entry(
                    json.loads(line.decode("utf-8-sig"), object_pairs_hook=unique), here
                )
            except (ValueError, RecursionError):
                obj = None
            yield i, obj
        i += 1


def present(item):
    print(json.dumps(item, ensure_ascii=True, allow_nan=False), flush=True)


def one(core, args, out):
    from .ask_page import field, review
    from .reading_switch import card

    page, question = field(args, "page"), field(args, "ask")
    start = perf_counter()
    decision = core.ask(question, page)
    seconds = perf_counter() - start
    review(out, page, question, decision)
    reply = decision.reply
    return dict(
        engine=reply.engine,
        decision=decision.decision,
        stop=reply.stop,
        answer=reply.text,
        marks=card(reply.answer),
        file=str((out / "index.html").resolve()),
        seconds=seconds,
    )


def batch(core, root, stream, here, run=one):
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    failures = 0
    total = 0
    for i, obj in entries(stream, here):
        total += 1
        try:
            if obj is None:
                raise ValueError("Malformed row")
            result = run(core, obj, root / ("%06d" % (i + 1)))
        except (ValueError, OSError, OverflowError):
            # Runtime failures must not silently turn into ordinary refusals.
            failures += 1
            result = {"stop": "input_or_file_error", "answer": None}
        present(dict(row=i + 1, **result))
    if not total:
        raise ValueError("Empty batch")
    return 2 if failures else 0


@contextmanager
def gpu():
    path = ROOT.parent / "ImagizedLanguageModel/artifacts/ilm_gpu0.lock"
    if not path.is_file():
        yield
        return
    with path.open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(
                "The GPU is busy. Use ilm-ask --cpu or ilm-open --quick --cpu."
            )
        yield


async def listen(core):
    from .immediate import web, server, HOST, PORT

    runner = web.AppRunner(
        server(core, cpu=False), access_log=None, auto_decompress=False
    )
    await runner.setup()
    try:
        await web.TCPSite(runner, HOST, PORT).start()
        print(
            f"Open http://{HOST}:{PORT}/ on this computer. Ctrl+C to close.", flush=True
        )
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()


def restore(auto=False):
    import torch
    from .page_view import Viewer

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise SystemExit(
            "This reader requires a GPU. Use ilm-ask --cpu for the standard CPU reader."
        )
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(0.82, 0)
    start = perf_counter()
    here = Path.cwd()
    try:
        os.chdir(ROOT)
        if auto:
            from .page_auto import Auto

            core = Auto.load()
        else:
            core = Viewer.load()
    finally:
        os.chdir(here)
    torch.cuda.synchronize()
    return core, perf_counter() - start


def main():
    os.umask(0o077)
    p = parser()
    args = p.parse_args()
    try:
        validate(args)
        with gpu():
            core, elapsed = restore(auto=args.auto)
            if args.serve:
                try:
                    asyncio.run(listen(core))
                except KeyboardInterrupt:
                    pass
                return 0
            if not args.batch:
                present(
                    dict(
                        restore_seconds=elapsed,
                        **one(core, args, args.out),
                        camera=core.usage(),
                    )
                )
                return 0
            if args.batch == Path("-"):
                status = batch(core, args.out, sys.stdin.buffer, Path.cwd())
            else:
                with args.batch.open("rb") as stream:
                    status = batch(core, args.out, stream, args.batch.absolute().parent)
            print(
                json.dumps(dict(restore_seconds=elapsed, camera=core.usage())),
                file=sys.stderr,
            )
            return status
    except (ValueError, OSError, OverflowError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
