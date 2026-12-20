"""Find a known drawing in a photograph, then answer with a sequence of original images.

See equisymbol.open_inscription prepare for the standard print grid.
The reader receives the finished photograph, without a heading or box.
"""

from argparse import ArgumentParser
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from . import open_inscription as atlas
from .visual_dialogue import anchors

ROOT = atlas.ROOT / "evidence/stream-v1/visual-anchor"
LOCAL = "9d959d93fcfa5ca84a1cb29441230f36ea66042626f4b97ace9ef5366f8f5430"
SOURCES = "d1b0d2c49214648667cc4689075ed8da6eec07f509c4eb2b9de502c9102e580f"


def decision(pin, experimental):
    result = atlas.checked(ROOT / "result.json", pin)
    if (
        result["sources"] != SOURCES
        or result["accepted"] != all(result["gates"].values())
        or set(result["gates"]) != {"answers", "headings", "gain", "modern"}
    ):
        raise ValueError("Different atlas release")
    if not (result["accepted"] or experimental):
        raise ValueError("This comparison failed. Use --experimental to inspect it.")
    return result


@contextmanager
def reader(device="cpu", pin=None, *, experimental=False):
    result = decision(pin, experimental)
    with atlas.open_atlas(device, LOCAL, experimental=True) as (model, book):
        start = perf_counter()
        index = anchors.Index.print(book.book)
        book.locator = anchors.Global(book.locator, index)
        book.about["focus"] = dict(
            book.about["focus"],
            recommended=result["accepted"],
            atlas_search=dict(
                release=result["freeze"],
                extra_parameters=0,
                templates=len(index.names),
                array_bytes=index.array_bytes,
                build_s=perf_counter() - start,
            ),
        )
        yield model, book


def main():
    p = ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="task", required=True)
    ask = commands.add_parser("answer")
    ask.add_argument("question", help="Image or stream path, or typed question")
    ask.add_argument(
        "--kind",
        choices=("image", "glyphs", "text", "tokens", "layout"),
        default="image",
    )
    ask.add_argument("--out", type=Path, required=True)
    web = commands.add_parser("serve")
    web.add_argument("--port", type=int, default=8193)
    for opt in (ask, web):
        opt.add_argument("--device", choices=("0", "1", "cpu"), default="cpu")
        opt.add_argument(
            "--expected", help="Optional digest of the visual-anchor decision"
        )
        opt.add_argument("--experimental", action="store_true")
    args = p.parse_args()
    if args.task == "serve" and not 1024 <= args.port <= 65535:
        p.error("Specify a user port")
    with reader(args.device, args.expected, experimental=args.experimental) as (
        model,
        book,
    ):
        if args.task == "answer":
            from .visual_dialogue import exchange

            item = book.consult(exchange.read(args.kind, args.question))
            record, assets = item.export(book.about)
            exchange.save(args.out, record, assets)
            print(item.status, item.title.text, item.reply.stop if item.reply else None)
        else:
            from .visual_dialogue.web import Studio

            with Studio(args.port, model, library=book) as server:
                print(f"http://127.0.0.1:{server.server_port}/?lang=zh", flush=True)
                try:
                    server.serve_forever()
                except KeyboardInterrupt:
                    pass


if __name__ == "__main__":
    main()
