"""Open a local session and let a learned decision read a paragraph."""

import argparse
import json
import sys
from equisymbol.glyph_studio import __main__ as old


def parse(argv):
    special = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    special.add_argument(
        "--paragraph",
        action="store_true",
        help="Select the type of print and choose words or a drawing",
    )
    args, rest = special.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(special.format_help())
    p, q, opt = old.parse(rest)
    from . import release

    eligible = p is not None and opt.mode in ("read", "answer") and opt.layout is None
    if args.paragraph and not eligible:
        special.error("Supply one page for --paragraph, with no --find or --layout")
    if eligible and (args.paragraph or release.RECOMMENDED):
        opt.layout = "paragraph"
    return p, q, opt


def main(argv=None):
    p, q, opt = parse(sys.argv[1:] if argv is None else argv)
    with old.workspace(p, q, opt) as (p, q):
        return run(p, q, opt)


def run(p, q, opt):
    try:
        from equisymbol.studio_ink.strip import with_drawings
        from equisymbol.glyph_studio import session
        from .studio import Paragraph

        if opt.drawing:
            from PIL import Image

            images = []
            for file in opt.drawing:
                if not 1 <= file.stat().st_size <= 16 << 20:
                    raise ValueError("Check drawing size")
                with Image.open(file, formats=("PNG", "JPEG", "WEBP", "BMP")) as im:
                    if max(im.size) > 512:
                        raise ValueError("Inline drawings have a 512 pixel side limit")
                    images.append(im.copy())
            p = with_drawings(p, images)
        with session(p is None or opt.mode != "read") as gx:
            app = Paragraph(gx)
            if p is None:
                from .interface import serve

                serve(app, opt.port, not opt.no_open)
                return 0
            result = app.submit(
                p, opt.mode, q, layout=opt.layout or "rows", temporary=opt.temporary
            )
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
            if (
                result.report.get("status") in ("limit", "empty")
                or result.report.get("translation", {}).get("complete") is False
            ):
                return 3
            return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as err:
        print("Glyph Studio · " + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
