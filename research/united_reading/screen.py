"""Cross-check exposure of both older passage rosters in the added course."""

from collections import Counter

from research.ink_span import panels
from research.novel_pages.reserve import normal
from research.whole_intervals.reserve import chunks
from . import study as u
from .study import b, c, s, w


def check(pages, records):
    questions, passages, overlap = set(), set(), set()
    needles = set(x for a in pages for x in chunks(normal(a["passage"])))
    for r in records:
        p, q = map(normal, r["fields"][:2])
        questions.add(q)
        if p not in passages:
            passages.add(p)
            overlap.update(x for x in chunks(p) if x in needles)
    out = []
    for a in pages:
        p = normal(a["passage"])
        reasons = dict(
            passage=p in passages,
            question=any(normal(q) in questions for q in a["queries"]),
            window=any(x in overlap for x in chunks(p)),
        )
        out.append(
            dict(corpus=a["corpus"], i=a["i"], flags=[k for k in reasons if reasons[k]])
        )
    return out


def main():
    t, bound = u.begin(
        "screen",
        u.R / "screen.py",
        w.R / "reserve.py",
        b.R / "reserve.py",
        s.R / "panels.py",
        panels.ORDER,
        s.file("panels"),
        "research/novel_pages/reserve.py",
        b.path("roster"),
        b.path("course"),
        w.path("course"),
        b.path("full"),
        w.path("whole"),
        b.W / "train.gz",
        b.W / "manifest.gz",
    )
    p = s.load("panels", w.SPLIT[0])
    pages = list(c.consume(panels.ORDER, p["record"]))
    assert Counter(x["corpus"] for x in pages) == panels.SIZES
    raw = b.read("course", u.OPTION)
    assert w.read("course", u.SPAN)["views"] == 60422
    archive = b.read("roster", raw["roster"])
    used = Counter(
        x["id"] for x in c.consume(b.W / "manifest.gz", raw["files"]["manifest.gz"])
    )
    assert len(used) == 9857 and set(used.values()) == {2}
    records = [
        r
        for r in c.consume(b.W / "train.gz", archive["files"]["train.gz"])
        if r["id"] in used
    ]
    assert len(records) == len(used) == len(set(r["id"] for r in records))
    flags = check(pages, records)
    excluded = [x for x in flags if x["flags"]]
    count = Counter(r["corpus"] for r in flags if not r["flags"])
    print("eligible", count, flush=True)
    assert len(flags) == 275
    a, f = u.teachers()
    u.emit(
        "screen",
        t,
        bound,
        clean=count,
        overlaps=excluded,
        panels=w.SPLIT[0],
        courses=[u.SPAN, u.OPTION],
        teachers=[a["state"], f["state"]],
        identifiers=c.digest(c.orjson.dumps(flags)),
    )


if __name__ == "__main__":
    main()
