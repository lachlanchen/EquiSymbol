"""Return a drawing from a printed sentence using a temporary alphabet.

Use a page of upright horizontal text with small inline drawings. One request
selects one drawing. Check the saved crop, the marked passages and the sites in
reply.json. A detected drawing can be irrelevant to the question.
"""

import argparse
from pathlib import Path
import json
from . import sightline
from .reading import file_input
from .visual_dialogue import ink, letter_reader, temporary_letters, reading

CHANNELS = ("text", "image", "glyphs", "tokens")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--page", required=True, help="Page photo, .eqg or directory of page material"
    )
    request = parser.add_mutually_exclusive_group(required=True)
    for name in CHANNELS:
        request.add_argument("--" + name)
    parser.add_argument("--method", choices=temporary_letters.METHODS, default="cycle")
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Read the question in a second image even when typed",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("0", "1", "cpu"), default="0")
    parser.add_argument("--folder", type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Choose a new folder for this reading")
    return args


def materials(args):
    page = file_input("--page", args.page)
    if isinstance(page, bytes):
        # Preserve original pixel coordinates after EXIF orientation, with no reflow.
        page = ink.photo(page)
    name = next(k for k in CHANNELS if getattr(args, k) is not None)
    question = file_input("--" + name, getattr(args, name))
    return page, question


def quote(engine, question, page, path, *, method="cycle", visual=False):
    evidence = engine.ask(question, page=page, method=method, visual=visual)
    meta = evidence.save(path, method)
    packet = reading.opaque((Path(path) / "answer.eqg").read_bytes())
    out = meta["output"]
    if out["box"] is None:
        if len(packet) or out["stop"] != "abstain":
            raise ValueError("Unexpected answer without a source")
    else:
        expected = evidence.page.original.crop(out["box"]).convert("RGB")
        if (
            len(packet) != 1
            or packet.cells[0].original().convert("RGB").tobytes() != expected.tobytes()
            or packet.cells[0].original().size != expected.size
        ):
            raise ValueError("Saved glyph differs from its source")
    return meta


def main(argv=None):
    args = arguments(argv)
    page, question = materials(args)
    with sightline.opened(args.device, args.folder) as reader:
        info = quote(
            letter_reader.Reader(reader),
            question,
            page,
            args.out,
            method=args.method,
            visual=args.visual,
        )
    print(
        json.dumps(
            dict(
                channel=info["question"],
                sites=len(info["sites"]),
                answer=info["output"],
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
