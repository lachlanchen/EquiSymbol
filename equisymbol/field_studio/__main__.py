"""Start the local studio or process one or more terminal requests."""

from contextlib import contextmanager
import argparse
import json
import signal
import subprocess
import sys

from . import release


@contextmanager
def opened(features=release.ACTIVE, factory=None):
    from equisymbol.glyph_studio import profile, session

    profile.enable()
    from tools.ready_studio.runtime import Ready
    from .workspace import Workspace

    engine = (factory or Workspace)(Ready(session, profile.DRAWINGS), features)
    try:
        yield engine
    finally:
        engine.close()


def options(argv, features):
    from equisymbol.glyph_studio import __main__ as original

    choices = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    tasks = choices.add_mutually_exclusive_group()
    flags = [
        ("quick", "Quote the page on the CPU. Always inspect the result."),
        ("recall", "Ask a short question without a supporting passage."),
        ("paths", "Write and compare nine worked solutions."),
        ("paragraph", "Read a page with a mix of words and drawings."),
    ]
    for name, description in flags:
        if name == "quick" or features.accepts(name):
            tasks.add_argument(
                "--" + name,
                action="store_const",
                dest="action",
                const=name,
                help=description,
            )
    selected, rest = choices.parse_known_args(argv)
    if "--help" in rest or "-h" in rest:
        print("Batch mode    --batch JOBS.jsonl --out NEW_DIR    Use - for stdin.")
        print(choices.format_help())
    page, q, base = original.parse(rest)
    action = selected.action
    if action is not None:
        if page is None or base.drawing or base.temporary:
            choices.error("Use one input page or question with this task")
        if any(z == "--mode" or z.startswith("--mode=") for z in rest):
            choices.error("Choose one task")
        if base.layout not in (None, "rows", "columns"):
            choices.error("Use ordinary print with this task")
        if action == "paragraph":
            if base.layout is not None:
                choices.error("Paragraph selects the camera automatically")
            base.layout = action
        elif action == "quick":
            if q is None:
                choices.error("Ask a page question for Quick quote")
            base.layout = "quick-" + (base.layout or "rows")
        elif q is not None:
            choices.error("Put the question itself in --text or --file")
        else:
            base.mode = action
    return original, action, page, q, base


def display(engine, args):
    from .interface import serve

    with serve(engine, args.port) as http:
        address = http.url + "/"
        print("EquiSymbol · Glyph Studio    " + address, flush=True)
        print("Quick quote runs on the CPU. Press Ctrl+C to close.", flush=True)
        if not args.no_open:
            try:
                subprocess.Popen(
                    ["xdg-open", address],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except OSError:
                print("Open this local address in your browser.", flush=True)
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


def main(argv=None, *, features=release.ACTIVE, factory=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if any(v == "--batch" or v.startswith("--batch=") for v in args):
        from . import batch

        return batch.main(args, features, factory, opened)
    original, action, page, q, opt = options(args, features)
    with original.workspace(page, q, opt) as (p, query):
        if p is not None and not action:
            return original.run(p, query, opt)
        try:
            with opened(features, factory) as engine:
                if p is None:
                    display(engine, opt)
                    return 0
                result = engine.submit(p, opt.mode, query, layout=opt.layout or "rows")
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
                return 3 if result.report.get("status") in ("limit", "empty") else 0
        except KeyboardInterrupt:
            return 130
        except (ValueError, RuntimeError, KeyError, OSError) as exc:
            print("Studio · " + str(exc), file=sys.stderr)
            return 2


if __name__ == "__main__":
    sys.exit(main())
