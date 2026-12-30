"""Only original questions, images, identities and previous source checks."""

from collections import Counter
from zipfile import ZipFile
from research.screen_energy import emit as screens, select
from research.two_questions import reserve as both
from research.document_reading import enroll
from research.observed_pages import study as other
from . import study as s
from .study import c

SOURCES = (
    "research/reading_switch/inputs.py",
    "research/screen_energy/emit.py",
    "research/screen_energy/select.py",
    "research/screen_energy/study.py",
    "research/two_questions/reserve.py",
    "research/two_questions/study.py",
    "research/document_reading/enroll.py",
    "research/observed_pages/study.py",
)


def binding():
    return (
        *SOURCES,
        c.check(screens.s.path("render"), s.GP),
        c.check(both.s.path("source"), s.TW),
        c.check(enroll.PUBLIC, s.DV),
        c.check(other.path("reserve"), s.OP),
        c.check(c.BASE / "one-field/choice.json", s.CHOICE),
    )


def original():
    from equisymbol.reading_switch import observe

    rows = []
    media = {}

    def add(family, group, unit, idx, part, slot, view, key, data, q):
        assert (
            isinstance(data, bytes)
            and key == c.digest(data)
            and isinstance(q, (str, bytes))
            and q
        )
        assert media.setdefault(key, data) == data
        rows.append(
            dict(
                family=family,
                group=str(group),
                unit=str(unit),
                id=str(idx),
                part=part,
                slot=slot,
                view=view,
                page=key,
                question=q,
                pictured=isinstance(q, bytes),
            )
        )

    original = screens.s.read("render", s.GP)
    pages = list(
        screens.s.rows(screens.s.read("source", original["source"]), select.SOURCES)
    )
    calls, pictures = screens.queries(s.GP)
    for r in calls["intact"]:
        if r["slot"] != 0:
            continue
        i = r["position"]
        doc = pages[i]
        assert (
            r["id"] == doc["id"]
            and r["source"] == i
            and c.digest(pictures[r["question"]]) == r["question"]
        )
        add(
            "screens",
            doc["corpus"],
            doc["id"],
            doc["id"],
            i,
            0,
            r["view"],
            r["page"],
            pictures[r["page"]],
            pictures[r["question"]],
        )
    del pictures
    counts = Counter()
    with ZipFile(both.RAW) as z:
        for i, d in enumerate(both.sources(both.s.read("source", s.TW))):
            group = d["key"]
            j = counts[group]
            face = both.FACES[(j // 2) % 2]
            key = d["media"][face]
            add(
                "printed",
                group,
                d["id"],
                d["id"],
                i,
                j % 2,
                face,
                key,
                z.read(key),
                d["questions"][j % 2],
            )
            counts[group] += 1
    assert counts == {k: 64 for k in both.NAMES}
    book, data = enroll.originals(s.DV)
    for r in enroll.selected(book):
        add(
            "forms",
            "DocVQA",
            r["document"],
            r["id"],
            r["index"],
            0,
            "original",
            r["encoded"],
            data[r["page"]],
            r["question"],
        )
    del book, data
    cases, questions = other.inputs(other.read("reserve", s.OP))
    for i, (r, q) in enumerate(zip(cases, questions, strict=True)):
        add(
            "other",
            r["dataset"],
            r["source"],
            r["id"],
            i,
            0,
            "original",
            r["source"],
            other.img(r["source"]),
            q,
        )
    s.check(rows)
    for r in rows:
        assert observe(media[r["page"]]).marks is None
        seen = observe(r["question"])
        assert (seen.marks is None) == r["pictured"]
        if seen.marks is not None:
            assert len(seen.marks.ink) <= 2048
    return rows, media


def locked(pin):
    doc = s.read("source", pin)
    items, raw = original()
    a = s.addresses(items)
    assert (
        a == list(c.consume(s.WORK / s.TABLE, doc["table"]))
        and s.sign(a) == doc["address"]
    )
    assert s.sign(list(s.blocks())) == doc["plan"]
    return items, raw


def main():
    t, b = s.begin("source", *binding())
    items, raw = original()
    a = s.addresses(items)
    table = c.rows(s.WORK / s.TABLE, a)
    assert a == list(c.consume(s.WORK / s.TABLE, table))
    totals = {}
    for name in s.GROUPS:
        block = [r for r in items if r["family"] == name]
        totals[name] = dict(
            questions=len(block),
            units=len({r["unit"] for r in block}),
            groups=Counter(d["group"] for d in block),
            pictured=sum(d["pictured"] for d in block),
            max_query=max(
                (len(d["question"]) for d in block if not d["pictured"]), default=None
            ),
        )
    s.end(
        "source",
        t,
        b,
        table=table,
        address=s.sign(a),
        plan=s.sign(list(s.blocks())),
        seed=s.SEED,
        workloads=totals,
        unique_pictures=len(raw),
        largest_bytes=max(map(len, raw.values())),
        calls=len(a),
        batches=s.N // s.BATCH,
    )


if __name__ == "__main__":
    main()
