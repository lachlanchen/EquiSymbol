"""Second calculation by stamping the delivered glyphs on a full blank sheet."""

from collections import Counter, defaultdict
from itertools import product
import sys
import zipfile
import re
import numpy as np
from PIL import Image
from equisymbol.visual_dialogue import reading
from research.twin_print import draw
from research.whole_passage import grade as bgrade
from research.unseen_exams import grade as egrade
from . import study as s, grade, read, panels
from .study import c


def authentic(page, targets, layout, size):
    # Independent typesetting without the layout/column routines used by the grader.
    x = y = 0
    body = []
    for i, ch in enumerate("資料：" + page):
        tile = draw.tile(ch, layout)
        if x + tile.width > 1024:
            x = 0
            y += 32
        if i >= 3 and not ch.isspace():
            body.append((ch, tile, (x, y)))
        x += tile.width
    raw = "".join(ch for ch, _, _ in body)
    expected = set()
    for name in targets:
        for match in re.finditer("(?=" + re.escape(name) + ")", raw):
            piece = Image.new("L", size, 255)
            for _, tile, pt in body[match.start() : match.start() + len(name)]:
                piece.paste(tile, pt)
            expected.add(c.digest(piece.tobytes()))
    assert expected
    return expected


def stamp(answer, output, size):
    if answer["status"] != "complete":
        return None
    a, b = answer["span"]
    data = output.read(answer["eqg"] + ".eqg")
    cells = reading.opaque(data).cells
    sheet = Image.new("L", size, 255)
    for xy, cell in zip(answer["passage"][a:b], cells, strict=True):
        pixels = cell.pixels()
        assert np.all(pixels[:, :, 3] == 255)
        assert np.all(pixels[:, :, :3] == pixels[:, :, :1])
        sheet.paste(Image.fromarray(pixels[:, :, 0]), tuple(xy))
    return c.digest(sheet.tobytes())


def originals():
    bm = grade.source_pin(s.BIPAR, s.BOOKS)
    _, z = bgrade.evaluate(c.read(panels.DATA, s.COURSE), bm)
    books = {
        (i, j, f): a["exact"]
        for (mode, v, i, j, f), a in z.items()
        if mode == "plane" and v == "normal"
    }
    em = grade.source_pin(s.EXAMS, s.TEST)
    m = c.read(panels.EXAM, s.C3)
    x = panels.exams
    raw = list(c.consume(x.LEDGER, em["ledger"]))
    g = egrade.table(
        list(c.consume(x.PAGES, m["files"][x.PAGES.name])),
        list(c.consume(x.KEYS, m["files"][x.KEYS.name])),
        raw,
    )
    exams = {
        (i, j, f): a["credit"]
        for (mode, v, f, i, j), a in g.items()
        if mode == "plane" and v == "normal"
    }
    return dict(novels=books, exams=exams)


def contrast(summary, matrix):
    N = summary["documents"]
    resampler = np.random.default_rng(20261231).choice(N, size=(10000, N), replace=True)
    wins = {}
    for key, value in matrix.items():
        book = np.array(value, dtype=np.int64).reshape(N, 2, 2)
        whole = book.min(axis=(1, 2))
        result = summary["all"][key]
        assert int(whole.sum()) == result["pages"]
        if key == "typed":
            assert book[:, :, 0].sum() == result["total"]
        else:
            assert book.sum() == result["total"]
            assert np.array_equal(book.sum((0, 1)), result["each"])
            assert np.array_equal(book.min(1).sum(0), result["both"])
            assert book.min(2).sum() == result["question_both"]
        wins[key] = whole
    for name, v in summary["paired"].items():
        u, w = name.split("_vs_")
        d = wins[u] - wins[w]
        assert v["wins"] == int((d > 0).sum()) and v["losses"] == int((d < 0).sum())
        assert abs(float(d.mean()) - v["delta"]) < 1e-14
        span = np.percentile(d[resampler].sum(1), [2.5, 97.5]) / N
        assert np.max(abs(span - v["interval"])) < 1e-14
    return len(summary["paired"])


def main(pin):
    t, b = s.begin(
        "recount",
        s.file("result"),
        s.R / "recount.py",
        s.R / "grade.py",
        "research/whole_passage/grade.py",
        "research/novel_pages/grade.py",
        "research/unseen_exams/grade.py",
        "research/twin_print/draw.py",
        "equisymbol/visual_dialogue/reading.py",
    )
    result = s.load("result", pin)
    receipt = s.load("closed", result["closed"])
    rows, answers, vision, text = grade.alternatives(receipt, receipt["plain"])
    orig = originals()
    ledger = {
        (p["corpus"], p["i"], p["j"], p["face"]): p
        for p in c.consume(grade.FLAGS, result["observations"])
    }
    entries = defaultdict(list)
    for r in c.consume(read.LEDGER, vision["ledger"]):
        entries[r["corpus"], r["i"], r["j"], r["face"]].append(r)
    tokens = {
        (r["corpus"], r["i"], r["j"]): r["answer"]
        for r in c.consume(read.TEXT, text["ledger"])
    }
    matrix = {k: defaultdict(list) for k in panels.SIZES}
    checks = Counter()
    with zipfile.ZipFile(read.OUTPUT) as outputs:
        for row in rows:
            name, i = row["corpus"], row["i"]
            dest = matrix[name]
            for j, f in product((0, 1), s.STYLES):
                key = name, i, j, f
                case = ledger[key]
                ok = orig[name][i, j, f]
                assert ok == case["plane"]
                dest["plane"].append(ok)
                a = tokens[name, i, j]
                text_ok = (
                    a["status"] == "complete"
                    and "".join(row["passage"][a["left"] : a["right"]].split())
                    in answers[name, i, j]
                )
                assert text_ok == case["typed"]
                dest["typed"].append(text_ok)
                size = draw.page(row["passage"], row["queries"][j], f).size
                targets = authentic(row["passage"], answers[name, i, j], f, size)
                checks["sheets"] += 1
                for rec in entries[key]:
                    question = rec["arm"] + "_" + rec["view"]
                    value = stamp(rec["reply"], outputs, size)
                    hit = value in targets
                    assert hit == case["outputs"][question]["exact"]
                    dest[question].append(hit)
                    checks["responses"] += 1
                    checks["rendered"] += int(value is not None)
                    checks["exact"] += int(hit)
            if not (i + 1) % 50:
                print("verified", name, i + 1, dict(checks), flush=True)
    assert checks["sheets"] == 1100 and checks["responses"] == 8800
    total = sum(contrast(result["corpora"][k], matrix[k]) for k in panels.SIZES)
    assert total == 14
    s.publish(
        "recount",
        t,
        b,
        result=pin,
        checks=checks,
        intervals=total,
        text=len(tokens),
        matched=True,
        qualified=result["qualified"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
