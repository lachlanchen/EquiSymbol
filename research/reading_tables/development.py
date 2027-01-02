"""Measure layout and cell transcription before fitting on any new examples."""

from collections import Counter
from time import perf_counter
import sys
from . import study as s
from .study import c
from .panel import slim
from equisymbol.reading_tables import stream
from equisymbol.coherent_reading.reader import Reader

SIGN = "e7b48af46e97743d8c244b9c319962c0ed966e919ec43873f951b5fab68e97e0"


def sources(pin):
    panel = s.read("panel", pin)
    capture = s.read("capture", panel["capture"])
    old = c.BASE / "service-rows/capture.json"
    legacy = c.read(old, SIGN)
    assert legacy["verified"]
    base = c.HOME / "service-rows"
    rows = c.read(base / "captures.json", legacy["files"]["captures.json"])
    for i, page in enumerate(rows):
        assert page["index"] == i
        name = page["sha"] + ".png"
        yield base / name, legacy["files"][name], page, "swim"
    for page in c.read(s.W / "dev.json", capture["files"]["dev.json"]):
        assert page["district"] <= 3 and page["part"] == "dev"
        name = page["sha"] + ".png"
        yield s.W / name, capture["files"][name], page, "hall"


def check(page, key, out):
    label = key + "_" + page["lang"]
    fields = s.CELLS if key == "hall" else ("name", "address", "phone")
    rows = [page["header"], *page["rows"]] if key == "hall" else page["rows"]
    g = Counter()
    g["panels"] = 1
    proper = len(out.rows) == len(rows) and len(out.rows[0]) == len(fields)
    if proper:
        g["dimensions"] = 1
    whole = True
    for i, row in enumerate(rows):
        for j, field in enumerate(fields):
            g["cells"] += 1
            role = "label" if row is page.get("header") else field
            g[role] += 1
            if not proper:
                continue
            value = row[field]
            x, y, r, b = value["box"]
            cell = out.rows[i][j]
            loc = out.picture["cuts"][cell.begin : cell.end]
            valid = all(
                x - 4 <= (a + u) / 2 <= r + 4 and y - 4 <= (c + d) / 2 <= b + 4
                for mark, (a, c, u, d) in zip(cell.text, loc, strict=True)
                if not mark.isspace()
            )
            if valid:
                g["located"] += 1
            else:
                whole = False
            if valid and slim(value["text"]) == slim(cell.text):
                g["read"] += 1
                g["read_" + role] += 1
    if proper and whole:
        g["all_located"] = 1
    return label, g


def main(pin):
    t, b, _ = s.begin(
        "development",
        [
            s.R / "development.py",
            s.R / "panel.py",
            s.E / "__init__.py",
            s.E / "stream.py",
            s.E / "layout.py",
            c.BASE / "service-rows/capture.json",
            "equisymbol/coherent_reading/reader.py",
            "equisymbol/column_reading/scan.py",
            "equisymbol/letter_parts/port.py",
        ],
        "panel",
        pin,
    )
    counts = {}
    files = {}
    book = []
    with Reader() as eye:
        for fs, digest, page, key in sources(pin):
            clock = perf_counter()
            out, before = stream.arrange(eye, stream.picture(c.check(fs, digest)))
            assert before.eqr == out.doc.eqr and digest == page["sha"]
            archive = stream.obtain(None, before.eqr)
            assert archive.rows == out.rows and archive.doc.eqr == out.doc.eqr
            label, g = check(page, key, out)
            counts.setdefault(label, Counter()).update(g)
            stem = "development/" + digest
            (s.W / "development").mkdir(exist_ok=True)
            for name, raw in [(stem + ".eqr", out.doc.eqr)]:
                if (s.W / name).exists():
                    c.check(s.W / name, c.digest(raw))
                else:
                    c.install(s.W / name, lambda f: f.write(raw))
                files[name] = c.sha(s.W / name)
            book.append(
                dict(
                    source=digest,
                    label=label,
                    slot=page["index"],
                    picture=out.picture,
                    trace=out.trace,
                )
            )
            print(
                label,
                page["index"],
                len(out.doc.text),
                g["read"],
                g["cells"],
                round(perf_counter() - clock, 2),
                flush=True,
            )
        model, update = eye.model, eye.patch
    files["development.json"] = c.save(s.W / "development.json", book)
    assert len(book) == 28
    s.finish(
        "development",
        t,
        b,
        files,
        panel=pin,
        swim=SIGN,
        panels=len(book),
        counts=counts,
        replayed=len(book),
        model=model,
        patch=update,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
