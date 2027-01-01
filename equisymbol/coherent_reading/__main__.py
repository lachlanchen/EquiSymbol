"""Read text, pictures and portable glyphs with the published page model."""

import argparse
import json
from pathlib import Path
import sys

from .reader import Reader


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Read a page or quote an answer. The model stays on this machine."
    )
    for key, field, text, help_ in [
        ("page", "--page", "--text", "Page image, .txt, JSON token IDs, EQG or EQR"),
        ("question", "--question", "--ask", "Question in the same formats"),
    ]:
        group = parser.add_mutually_exclusive_group(required=key == "page")
        group.add_argument(field, type=Path, help=help_)
        group.add_argument(text, help=f"Type the {key}")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for the visible marks, reading packet and record",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Request a weak-evidence warning and keep the proposed quote",
    )
    args = parser.parse_args(argv)
    value = args.page if args.page is not None else args.text
    q = args.question if args.question is not None else args.ask
    if args.check and q is None:
        parser.error("--check requires a question")
    try:
        if args.out.exists():
            raise ValueError("Choose a new output directory")
        with Reader() as reader:
            if args.check and reader.floor is None:
                raise ValueError("No qualified support check")
            item = reader.read(value, q)
            item.save(args.out)
            if reader.read(item.eqr).eqr != item.eqr:
                raise ValueError("The saved stream cannot be recovered")
        held = args.check and not item.record["accepted"]
        print(
            json.dumps(
                dict(
                    text=None if held else item.text,
                    warning=held,
                    marks=item.record["count"],
                    sha256=item.record["eqr_sha256"],
                    bounds=item.record.get("bounds"),
                    output=str(args.out),
                ),
                ensure_ascii=False,
            )
        )
        if held:
            print(
                "Weak evidence. Check the proposed quotation in the saved stream.",
                file=sys.stderr,
            )
            return 3
        return 0
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as e:
        print(str(e), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
