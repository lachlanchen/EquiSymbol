"""Reserve the next original questions, without reference wording."""

from collections import Counter
import sys
from zipfile import ZipFile

from research.open_questions import questions as earlier
from research.open_questions.questions import (
    records as records,
    ROWS as ROWS,
    PICS as PICS,
)
from . import study as s
from .study import c

FILES = (*earlier.FILES, earlier.s.R / "study.py", s.R / "questions.py")


def order(i):
    k = i % len(s.ARMS)
    return list(s.ARMS[k:] + s.ARMS[:k])


def read(pin, *, reproduce=False):
    doc = s.read("questions", pin)
    assert doc["archive"] == s.ARCHIVE
    items = list(s.rows(doc, ROWS))
    assert len(items) == s.SIZE * 3 and len(set(q["id"] for q in items)) == s.SIZE
    with ZipFile(s.file(doc, PICS)) as z:
        assert sorted(z.namelist()) == sorted({r["photo"] for r in items if r["photo"]})
        if reproduce:
            press = {k: earlier.fonts.printer(k, "sans") for k in ("en", "zh")}
        for i, r in enumerate(items):
            tag = r["photo"]
            img = None if tag is None else z.read(tag)
            if tag:
                assert c.digest(img) == tag
            if reproduce:
                assert earlier.picture(press[r["lang"][:2]], r["question"]) == img
            assert (r["ordinal"], r["group"], r["lang"], r["arm_order"]) == (
                i,
                i // 3,
                s.LANGS[i % 3],
                order(i),
            )
            assert r["digest"] == earlier.key(r["id"])
    return items, s.file(doc, PICS)


def main(pin):
    assert pin == s.PLAN
    t, b = s.begin("questions", *FILES, c.check(s.FILE, s.ARCHIVE))
    before, _ = earlier.read(s.EARLIER)
    _, original = earlier.project(records())
    assert [(r["id"], r["question"]) for r in before] == [
        (group["id"], q) for group in original for q in group["variants"]
    ]
    drop = {g["id"] for g in original}
    counts, best = earlier.project(
        item for item in records() if item["example_id"] not in drop
    )
    assert len(best) == s.SIZE and not drop.intersection(g["id"] for g in best)
    assert original[-1]["digest"] < best[0]["digest"]
    press = {k: earlier.fonts.printer(k, "sans") for k in ("en", "zh")}
    rows = []

    def write(fd):
        rows.extend(earlier.build(best, press, fd))
        for i, row in enumerate(rows):
            row["arm_order"] = order(i)

    pics = c.install(s.W / PICS, write)
    files = {PICS: pics, ROWS: c.rows(s.W / ROWS, rows)}
    summary = {}
    for lang in s.LANGS:
        used = {r["question"] for r in before if r["lang"] == lang}
        new = [r for r in rows if r["lang"] == lang]
        summary[lang] = dict(
            previous=sum(r["question"] in used for r in new),
            distinct=len({r["question"] for r in new}),
            printable=sum(bool(r["photo"]) for r in new),
        )
    s.finish(
        "questions",
        t,
        b,
        groups=len(best),
        classes=Counter(g["category"] for g in best),
        source_counts=counts,
        same_chinese=sum(r["variants"][1] == r["variants"][2] for r in best),
        earlier=s.EARLIER,
        archive=s.ARCHIVE,
        files=files,
        variants=summary,
        fonts={lang: c.sha(o.path) for lang, o in press.items()},
    )


if __name__ == "__main__":
    main(sys.argv[1])
