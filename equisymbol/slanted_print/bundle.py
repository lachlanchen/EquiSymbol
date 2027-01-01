"""Build the public worker on the same signed engine and model bytes."""

from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "open_reading"
SOURCE = [
    PARENT.parent / "portable_lines/page.js",
    *(PARENT / (k + ".js") for k in ("join", "packets", "kernels", "session", "open")),
]
PART = HERE / "incline.js"
BASE_SHA = "fa2d86f24266c26ac597327dd0d246cc2ab163212336f636a03ae7ceac374923"


def base():
    src = "\n".join(p.read_text() for p in SOURCE)
    if sha256(src.encode()).hexdigest() != BASE_SHA:
        raise ValueError("The reference reader changed")
    return src


def one(src, key, value):
    if src.count(key) != 1:
        raise ValueError(f"Missing unique site {key!r}")
    return src.replace(key, value)


def js():
    original = base()
    start = original.index("function scanPrint(")
    head, body = original[:start], original[start:]
    for k, v in (
        (
            """const p = plane(image),
      lines = rows(p);""",
            """const raw = plane(image);
    const before=performance.now();
    const tilt=alignRows(raw);
    const p=liftPaper(raw,tilt.d);
    tilt.ms=performance.now()-before;
    const lines=rows(p);""",
        ),
        (
            "return { cuts, keys: cuts.map((x) => x[4]), lines: lines.length };",
            """return {
             cuts: cuts.map(c=>restoreBox(c,tilt.d,raw.w,raw.h)),
             lines: lines.length, keys: cuts.map(c=>c[4]),
             aligned: tilt.d?cuts:null, tilt
         };""",
        ),
        (
            "{ cuts: v.cuts, lines: v.lines }",
            "{ cuts: v.cuts, lines: v.lines, aligned:v.aligned, tilt:v.tilt }",
        ),
        ("rows: v.lines ?? 0,", "rows: v.lines ?? 0, tilt:v.tilt,"),
    ):
        body = one(body, k, v)
    return (PART.read_text() + "\n" + head + body).encode()
