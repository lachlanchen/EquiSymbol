"""One optional launcher for the current set of fitted visual decisions."""

import argparse
import json
import sys

from . import profile


def parse(argv):
    profile.enable()
    from equisymbol.studio_ink import cli

    if not profile.DRAWINGS:
        return cli.parse(argv)
    extra = argparse.ArgumentParser(allow_abbrev=False, add_help=False)
    extra.add_argument(
        "--find",
        choices=("latin", "han"),
        help="Read an illustrated paragraph and select one drawing for the question",
    )
    opt, rest = extra.parse_known_args(argv)
    if "--help" in rest or "-h" in rest:
        print(extra.format_help().strip() + "\n")
    p, q, base = cli.parse(rest)
    if opt.find:
        if p is None or base.mode not in ("read", "answer") or base.layout is not None:
            extra.error("Choose --find with a paragraph instead of --layout")
        base.layout = "art" + opt.find
    return p, q, base


def main(argv=None):
    p, q, opt = parse(sys.argv[1:] if argv is None else argv)
    try:
        from equisymbol.studio_ink.strip import with_drawings
        from . import session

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
        with session(p is None or opt.mode != "read") as app:
            if p is None:
                from .serve import serve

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
