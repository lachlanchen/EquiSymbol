"""One-shot, batch and loopback use with the same table reader."""

import json
import signal
import subprocess
import sys

from equisymbol.field_studio import __main__ as initial
from equisymbol.field_studio import release


def make(ready, features):
    from .desk import factory

    return factory(ready, features)


def only(ready, features):
    from .desk import TableDesk

    class Batch(TableDesk):
        def submit(self, *args, layout="rows", **kwargs):
            if layout != "rows":
                raise ValueError("Use read or answer with the automatic table layout")
            return super().submit(*args, layout="table", **kwargs)

    return Batch(ready, features)


def display(engine, options, trial):
    from .interface import serve

    with serve(engine, options.port, trial) as http:
        url = http.url + "/"
        print("EquiSymbol · Glyph Studio   " + url, flush=True)
        print("Ask a table uses the CPU. Press Ctrl+C to close.", flush=True)
        if not options.no_open:
            try:
                subprocess.Popen(
                    ["xdg-open", url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open this address on the same workstation.", flush=True)
        try:
            while True:
                signal.pause()
        except KeyboardInterrupt:
            pass
    torch = sys.modules.get("torch")
    active = torch is not None and torch.cuda.is_initialized()
    print("Studio closed. CUDA initialized:", active, flush=True)
    if active:
        print(
            "Largest allocation in bytes:",
            torch.cuda.max_memory_allocated(0),
            flush=True,
        )


def main(args=None, *, trial=True):
    argv = list(sys.argv[1:] if args is None else args)
    if "--help" in argv or "-h" in argv:
        print(
            "  --table     Read or ask a table using the CPU. Also works with --batch."
        )
    table = "--table" in argv
    if table:
        argv.remove("--table")
    if any(k == "--batch" or k.startswith("--batch=") for k in argv):
        return initial.main(argv, factory=only if table else make)
    previous, action, p, q, opts = initial.options(argv, release.ACTIVE)
    if p is not None and not table:
        return initial.main(argv, factory=make)
    if table and (
        p is None
        or action
        or opts.layout
        or opts.temporary
        or opts.mode not in ("read", "answer")
        or opts.drawing
    ):
        print(
            "Supply --table with a single page and an optional question.",
            file=sys.stderr,
        )
        return 2
    if p is not None and not isinstance(p, str) and p.suffix.lower() == ".tsv":
        if not 0 < p.stat().st_size <= 16384:
            raise ValueError("Supply a single table up to 4,096 marks")
        p = p.read_text(encoding="utf-8-sig")
    with previous.workspace(p, q, opts) as (page, question):
        with initial.opened(factory=make) as engine:
            if page is None:
                display(engine, opts, trial)
                return 0
            result = engine.submit(page, opts.mode, question, layout="table")
            if opts.out:
                result.save(opts.out)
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
            return 3 if result.reply is None else 0


def enter(trial=True):
    try:
        return main(trial=trial)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError) as ex:
        print("Studio · " + str(ex), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(enter())
