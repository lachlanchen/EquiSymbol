"""Freeze both input pictures and the cyclic substitutions before evaluation."""

from zipfile import ZipFile
from collections import Counter
from research.visual_reading import reserve as printing
from . import study as s
from .study import c


def exchange(rows):
    """Next distinct first-seen document in each language, per group."""
    by = {}
    for i, row in enumerate(rows):
        by.setdefault(row["language"], {}).setdefault(row["group"], i)
    mapping = {}
    for k, values in by.items():
        if len(values) < 2:
            raise ValueError("Need two documents per language")
        pages = list(values.values())
        for i, j in zip(pages, pages[1:] + pages[:1], strict=True):
            if rows[i]["images"]["clean"] == rows[j]["images"]["clean"]:
                raise ValueError("Repeating an image cannot test displacement")
            mapping[k, rows[i]["group"]] = j
    return [mapping[x["language"], x["group"]] for x in rows]


def main(images):
    assert images == s.PICTURES
    t, b = s.start(
        "panel",
        s.R / "panel.py",
        s.old.path("pictures"),
        s.old.R / "pictures.py",
        "research/answer_transfer/printer.py",
        "research/visual_reading/reserve.py",
    )
    doc, data = s.sources()
    fonts = {k: printing.Print(k) for k in s.LANG}
    records = []
    selected = Counter()
    counts = Counter()

    def build(f):
        seen = set()
        with ZipFile(f, "w") as out, ZipFile(s.page_bank(doc)) as pages:
            for i, target in enumerate(exchange(data)):
                row = data[i]
                donor = data[target]
                assert (
                    row["group"] != donor["group"]
                    and row["language"] == donor["language"]
                )
                p, q = row["images"]["clean"], donor["images"]["clean"]
                assert (
                    p != q
                    and c.digest(pages.read(p)) == p
                    and c.digest(pages.read(q)) == q
                )
                k = row["language"]
                try:
                    sh, _ = fonts[k].print(row["question"])
                    raw = printing.encode(sh, "clean")
                except (ValueError, AssertionError):
                    token = None
                    counts[k + "_missing"] += 1
                else:
                    token = c.digest(raw)
                    if token not in seen:
                        out.writestr(token, raw)
                        seen.add(token)
                name = (k, row["group"])
                if name not in selected:
                    selected[name] = len([u for u in selected if u[0] == k]) + 1
                counts[k] += 1
                records.append(
                    dict(
                        i=i,
                        group=row["group"],
                        language=k,
                        id=row["id"],
                        page=p,
                        donor=q,
                        ordinal=selected[name],
                        question=c.digest(row["question"]),
                        picture=token,
                    )
                )

    files = {
        s.ASKS: c.install(s.W / s.ASKS, build),
        s.SOURCES: c.rows(s.W / s.SOURCES, records),
    }
    sample = [r["i"] for r in records if r["ordinal"] <= 2]
    assert len(sample) == 8 and counts["en"] == 256 and counts["zh"] == 248
    s.finish(
        "panel",
        t,
        b,
        source=images,
        n=len(records),
        counts=dict(counts),
        sample=sample,
        files=files,
    )


def inputs(doc, *, sample=False):
    original, source = s.sources()
    with ZipFile(s.page_bank(original)) as pages, ZipFile(s.file(doc, s.ASKS)) as asks:
        for slot, (r, txt) in enumerate(
            zip(s.rows(doc, s.SOURCES), source, strict=True)
        ):
            assert (
                r["i"] == slot
                and txt["id"] == r["id"]
                and r["question"] == c.digest(txt["question"])
            )
            if sample and slot not in doc["sample"]:
                continue
            prompt = asks.read(r["picture"]) if r["picture"] is not None else None
            assert prompt is None or c.digest(prompt) == r["picture"]
            for mode in ["pictured"] if sample else s.VIEWS:
                px = r["donor" if mode == "moved" else "page"]
                page = pages.read(px)
                assert c.digest(page) == px
                yield r, mode, page, txt["question"] if mode == "typed" else prompt


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
