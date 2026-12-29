"""Authentication and model-independent address selection for local books."""

from collections import defaultdict
from pathlib import Path
import json
import sqlite3
import re

from . import study as b
from .study import c

ILM = Path("../ImagizedLanguageModel")
SOURCES = ILM / "datasets/ilm_etym/reference_shelf_counts.json"
PRIVATE = ILM / "data/etym/private/reference_shelf"
RULE = "7c64110afb7faf832a8ada35c7d018f1621e4cbc53577d77025b2771683b31ef"
ENGLISH = ("ayto", "jin-root", "jin-affix", "new-oriental")
CHINESE = ("dou", "evolution-2", "illustrated", "evolution-supplement", "thousand")
ALL = ENGLISH + CHINESE
HEADINGS = "entry-pages.gz"


def begin(stage, *files, gpu=False):
    c.check(b.A / "application.md", RULE)
    return b.start(stage, b.A / "application.md", b.R / "editions.py", *files, gpu=gpu)


def book(key):
    assert key in ALL
    row = c.read(SOURCES)[key]
    path = (
        Path.home()
        / ("Nutstore Files/Share/Books" if key == "evolution-2" else "Downloads")
        / row["title"]
    )
    return c.check(path, row["sha256"])


def choose(key, count):
    if key not in ALL or not 0 < count <= 2048:
        raise ValueError("Unexpected edition")
    eligible = [i for i in range(1, count + 1) if count <= 10 * i <= 9 * count]
    return sorted(eligible, key=lambda p: c.digest(f"BookReading1/{key}/{p}"))[:8]


def entries(key):
    database = PRIVATE / (key + ".sqlite3")
    counts = defaultdict(set)
    with sqlite3.connect(
        "file:" + str(database) + "?mode=ro&immutable=1", uri=True
    ) as db:
        for raw, locator in db.execute(
            "SELECT head,locator FROM text WHERE kind='entry' "
        ):
            if not raw or not re.fullmatch("[A-Za-z]{5,16}", raw):
                continue
            counts[raw.lower()].update(json.loads(locator)["pages"])
    taken = set()
    for word in sorted(counts, key=lambda w: c.digest(f"BookSearch1/{key}/{w}")):
        if len(counts[word]) != 1:
            continue
        p = next(iter(counts[word]))
        if p in taken:
            continue
        taken.add(p)
        yield dict(edition=key, page=p, head=word)
        if len(taken) == 128:
            return


def inventory():
    from equisymbol.document_eye import library

    data = c.read(SOURCES)
    books = {}
    assert data["dou-nutstore"]["sha256"] == data["dou"]["sha256"]
    assert set(ALL) == {
        key
        for key, item in data.items()
        if item["title"].endswith(".pdf") and "same_file_as" not in item
    }
    assert len(set(data[k]["sha256"] for k in ALL)) == 9
    for k in ALL:
        path = book(k)
        with library.pdf(library.source(path)) as doc:
            n = len(doc)
            assert n == data[k]["pages_or_spine_items"]
        books[k] = dict(
            sha256=data[k]["sha256"],
            pages=n,
            bytes=path.stat().st_size,
            sample=choose(k, n),
        )
    return books


def main():
    clock, bindings = begin("editions", SOURCES, b.S / "library.py")
    editions = inventory()
    headings = []
    for k in ENGLISH[:3]:
        rows = list(entries(k))
        assert len(rows) == 128 and all(
            1 <= r["page"] <= editions[k]["pages"] for r in rows
        )
        editions[k]["addresses"] = len(rows)
        headings.extend(rows)
    files = {HEADINGS: c.rows(b.W / HEADINGS, headings)}
    assert list(c.consume(b.W / HEADINGS, files[HEADINGS])) == headings
    b.publish(
        "editions",
        clock,
        bindings,
        books=editions,
        files=files,
        inventory=c.sha(SOURCES),
        pages=sum(it["pages"] for it in editions.values()),
        addresses=len(headings),
    )


if __name__ == "__main__":
    main()
