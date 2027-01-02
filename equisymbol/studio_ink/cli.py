"""Run one request, or open the bilingual workstation application."""

from pathlib import Path
import argparse
import json
import sys

from . import active


def parse(argv):
    ap = argparse.ArgumentParser(
        description="Read a picture or text into glyphs and write with them. No arguments opens the local application.",
        allow_abbrev=False,
    )
    data = ap.add_mutually_exclusive_group()
    data.add_argument("--text", help="Type a passage or a problem")
    data.add_argument(
        "--file", type=Path, help="Picture, TXT, native IDs as JSON, EQG or EQR file"
    )
    ask = ap.add_mutually_exclusive_group()
    ask.add_argument("--question", help="Quotation question")
    ask.add_argument(
        "--question-file",
        type=Path,
        help="Supply the question using any accepted format",
    )
    ap.add_argument(
        "--mode",
        choices=["read", "answer", "translate", *active.WRITING],
        help="With no mode, ask if a question is present, otherwise read only",
    )
    ap.add_argument(
        "--layout",
        choices=["rows", "columns", "strokes", "letters"]
        + (["spaces"] if active.GAPS else []),
    )
    ap.add_argument(
        "--drawing",
        type=Path,
        action="append",
        help="Add one original picture per option at {1}, {2}, and so on in typed text",
    )
    ap.add_argument(
        "--temporary",
        action="store_true",
        help="Give unlisted visual forms temporary addresses in a quotation",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="Create a new folder for images, glyphs, available IDs and the trace",
    )
    ap.add_argument(
        "--no-open", action="store_true", help="Serve locally without opening a browser"
    )
    ap.add_argument("--port", type=int, default=0)
    opt = ap.parse_args(argv)
    page = opt.text if opt.file is None else opt.file
    question = opt.question if opt.question_file is None else opt.question_file
    if page is None:
        if (
            opt.out
            or opt.layout
            or opt.mode
            or opt.drawing
            or opt.temporary
            or question is not None
        ):
            ap.error("Supply --text or --file")
        if not 0 <= opt.port <= 65535:
            ap.error("Bad local port")
    else:
        opt.mode = opt.mode or ("answer" if question is not None else "read")
        if (opt.mode == "answer") != (question is not None):
            ap.error("Supply a question only for answer mode")
        if opt.temporary and opt.mode != "answer":
            ap.error("Temporary addresses are for quotations")
        if opt.drawing and (opt.text is None or len(opt.drawing) > 8):
            ap.error("Use one to eight drawings with --text")
        if opt.drawing and opt.mode == "translate":
            ap.error("Use the short message translator for drawings in translation")
        if opt.layout in ("strokes", "letters", "spaces") and opt.mode not in (
            "answer",
            "read",
        ):
            ap.error("Use standard print for this writer")
        if opt.port or opt.no_open:
            ap.error("Application options take no input")
        if opt.out and (opt.out.exists() or opt.out.is_symlink()):
            ap.error("Choose a new output directory")
    return page, question, opt


def main(argv=None):
    page, q, opt = parse(argv)
    try:
        from .desk import session

        if opt.drawing:
            from PIL import Image
            from .strip import with_drawings

            photos = []
            for path in opt.drawing:
                if not 1 <= path.stat().st_size <= 16 << 20:
                    raise ValueError("Check the file size")
                with Image.open(path, formats=("PNG", "JPEG", "WEBP", "BMP")) as photo:
                    if max(photo.size) > 512:
                        raise ValueError("Inline drawings have a 512 pixel side limit")
                    photos.append(photo.copy())
            page = with_drawings(page, photos)
        with session(page is None or opt.mode != "read") as engine:
            if page is None:
                from .server import serve

                serve(engine, opt.port, not opt.no_open)
                return 0
            result = engine.submit(
                page, opt.mode, q, layout=opt.layout or "rows", temporary=opt.temporary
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
            incomplete = result.report.get("translation", {}).get(
                "complete"
            ) is False or result.report.get("status") in ("limit", "empty")
            return 3 if incomplete else 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, KeyError, TypeError, RuntimeError, OSError) as err:
        print("Glyph Studio · " + str(err), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
