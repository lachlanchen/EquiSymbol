"""Package the book reader. One canonical copy of the browser weights lives on the public site."""

import argparse
import base64
import json
import re
from pathlib import Path

from . import build_column_filter as sensor
from .build_column_filter import HOME, hash_bytes as sha
from .build_pocket import replace1
from .stream_ink_sheet import _HEAD

ROOT = HOME.parent.parent
LOCAL = ROOT / ".local/stream-v1/column-phase"
PHASE = ROOT / "evidence/stream-v1/column-phase"
READER = "81d1d2abd60e797ae3bac1d5b00b48f153da548378b4159445dd2236737ea3cd"
LEAF = "f4f6909692441d5d158d3daef38a0590aeba9137ce4fc1638a390cf3c9278cc9"
FIT = "06bc32651931e953bc8b4065bbbe4e3ed597a1c34c1594f23cd71a91921b3494"
DECISION = "c3a6f8fad940ccd66ce11e0b6ede384ec481315615f138b13449fab58fe37755"


def original(path, expected):
    data = path.read_bytes()
    if not expected or sha(data) != expected:
        raise ValueError(f"Expected signed source {path.name}")
    return data


def b64(raw):
    return base64.b64encode(raw).decode("ascii")


def assets(preview):
    reader = original(ROOT / "docs/reader.html", READER)
    pack = (
        reader.decode()
        .split('<script type="application/json" id="pack">', 1)[1]
        .split("</script>", 1)[0]
    )
    json.loads(pack)
    leaf = original(LOCAL / "examples/001_001_2.jpg", LEAF)
    meta = dict(
        modelFile=READER, modelJson=sha(pack.encode()), leaf=b64(leaf), leafPin=LEAF, preview=preview
    )
    if not preview:
        fit = json.loads(original(PHASE / "fit.json", FIT))
        original(PHASE / "result.json", DECISION)
        kernel = sensor.compile_filter()
        state = original(LOCAL / "columns.f32", fit["deploy"])
        if len(state) != 34276 * 4:
            raise ValueError("Unexpected column weights")
        meta.update(
            kernel=b64(kernel),
            state=b64(state),
            statePin=sha(state),
            kernelPin=sha(kernel),
            fit=FIT,
            decision=DECISION,
        )
    return meta, pack


def program():
    def js(name):
        return (HOME / name).read_text()

    glyphs = replace1(
        js("glyphs.js"),
        'cells.length < 959, "At most 959 marks in one field"',
        'cells.length < 4096, "At most 4,096 marks in one field"',
    )
    src = "\n".join(
        [
            '"use strict";',
            "const BookCarrierHead=" + json.dumps(_HEAD.decode()) + ";",
            js("core.js"),
            js("frame.js"),
            sensor.camera(),
            glyphs,
            js("columns.js"),
            js("book_score.js"),
            js("book_sheet.js"),
            js("book.js"),
        ]
    )
    if re.search(r"</script", src, re.I):
        raise ValueError("HTML delimiter in program")
    return src


def build(*, preview=False, offline=False):
    meta, pack = assets(preview)
    html = replace1(
        (HOME / "book.html").read_text(),
        "<!--STYLE-->",
        "<style>\n" + (HOME / "book.css").read_text() + "</style>",
    )
    html = replace1(html, "<!--ASSETS-->", json.dumps(meta, separators=(",", ":")))
    if offline:
        html = replace1(html, "connect-src 'self'", "connect-src 'none'")
        html = replace1(html, 'id="base">null</script>', 'id="base">' + pack + "</script>")
    return replace1(html, "<!--PROGRAM-->", program()).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--preview", action="store_true", help="local layout test with projection alone")
    args = p.parse_args()
    path = args.out.resolve()
    if path.is_relative_to((ROOT / "docs").resolve()) and (
        path != ROOT.resolve() / "docs/book.html" or args.offline or args.preview
    ):
        p.error("Only the hosted book reader goes to docs/book.html")
    raw = build(preview=args.preview, offline=args.offline)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(raw)
    print(
        json.dumps(
            {"sha256": sha(raw), "bytes": len(raw), "portable": args.offline, "preview": args.preview}
        )
    )


if __name__ == "__main__":
    main()
