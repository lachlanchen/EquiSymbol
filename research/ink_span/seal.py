"""Close every printed and plain response before reference access."""

import sys
from io import BytesIO
from collections import Counter
import zipfile
from PIL import Image
from radial.stream_folio import Glyph, Folio
from equisymbol.visual_dialogue import reading, print_run
from . import panels, read, study as s
from .study import c


def recover(sheet, ans, archive):
    p, q = ans["passage"], ans["question"]
    if ans["cuts"] is not None:
        cuts = ans["cuts"]
        assert cuts[0] == 0 and len(cuts) == 6 and sorted(cuts) == cuts
        assert (cuts[2] - cuts[1], cuts[4] - cuts[3]) == (len(p), len(q))
    y0 = x0 = -1
    for x, y, z, t in p + q:
        assert (
            0 <= x < z <= sheet.width
            and 0 <= y < t <= sheet.height
            and y % 32 == 0
            and t - y == 32
        )
        assert y > y0 or (y == y0 and x >= x0)
        x0, y0 = z, y
    if ans["status"] != "complete":
        assert all(ans[k] is None for k in ("eqg", "png", "places", "score", "span"))
        assert (
            (not p and ans["status"] == "no_passage")
            or (not q and ans["status"] == "no_question")
            or (len(q) > 128 and ans["status"] == "question_limit")
        )
        return 0
    i, j = ans["span"]
    assert 0 <= i < j <= len(p) and j - i <= 128 and 0 < len(q) <= 128
    for k in ("eqg", "png"):
        blob = archive.read(ans[k] + "." + k)
        assert c.digest(blob) == ans[k]
        if k == "eqg":
            packet = reading.opaque(blob)
        else:
            with Image.open(BytesIO(blob)) as page:
                paper = print_run.recover(page, ans["places"])
    positions = Folio(tuple(Glyph.from_image(sheet.crop(rect)) for rect in p[i:j]))
    assert packet == paper == positions
    return len(packet)


def closure(stamp):
    text = s.load("plain", stamp)
    vision = s.load("vision", text["vision"])
    data = s.load("panels", vision["roster"])
    c.check(read.LEDGER, vision["ledger"])
    c.check(read.OUTPUT, vision["pictures"])
    c.check(read.TEXT, text["ledger"])
    c.check(panels.PHOTOS, data["archive"])
    c.check(panels.ORDER, data["record"])
    return data, vision, text


def main(stamp):
    t, b = s.begin(
        "closed",
        s.file("vision"),
        s.file("plain"),
        s.file("panels"),
        s.R / "panels.py",
        s.R / "read.py",
        s.R / "seal.py",
        "equisymbol/visual_dialogue/reading.py",
        "equisymbol/visual_dialogue/print_run.py",
        "radial/stream_folio.py",
    )
    data, vision, text = closure(stamp)
    marks = Counter()
    natural = Counter()
    ledger = iter(c.consume(read.LEDGER, vision["ledger"]))
    pages = panels.sheets(data)
    expected = set()
    with zipfile.ZipFile(read.OUTPUT) as answers, zipfile.ZipFile(panels.PHOTOS) as src:
        for arm in read.ARMS:
            for field in read.sequence(pages):
                if field["view"] != "normal" and arm not in read.PRIMARY:
                    continue
                r = next(ledger)
                assert (
                    r["arm"] == arm
                    and all(r[k] == v for k, v in field.items())
                    and r["time"] > 0
                )
                ink = panels.photo(src, r["source"])
                n = recover(ink, r["reply"], answers)
                marks[arm] += n
                if n:
                    natural[arm] += 1
                    expected.update(r["reply"][k] + "." + k for k in ("eqg", "png"))
            print(arm, "verified", natural[arm], marks[arm], flush=True)
        assert next(ledger, None) is None
        assert (
            len(expected) == vision["stored"] == len(answers.namelist())
            and set(answers.namelist()) == expected
        )
    rows = iter(c.consume(read.TEXT, text["ledger"]))
    typed = 0
    for p in panels.sources(data):
        for j, _ in enumerate(p["queries"]):
            row = next(rows)
            a = row["answer"]
            assert (row["corpus"], row["i"], row["j"]) == (p["corpus"], p["i"], j)
            if a["status"] == "complete":
                assert a["answer"] == p["passage"][a["left"] : a["right"]] != ""
                typed += 1
            else:
                assert a["status"] == "abstain" and (
                    a["q"] > 128 or min(a["q"], a["p"]) == 0
                )
    assert next(rows, None) is None
    s.publish(
        "closed",
        t,
        b,
        plain=stamp,
        vision=text["vision"],
        roster=vision["roster"],
        n=vision["n"],
        n_text=text["n"],
        natural=natural,
        marks=marks,
        typed=typed,
        packets=len(expected),
        closed=True,
        joined=False,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
