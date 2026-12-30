"""Read the old unlabeled source roster. Measure overlap with every supervised page."""

from collections import Counter, defaultdict
from hashlib import sha256
import sys
import unicodedata
from zipfile import ZipFile

from research.reading_confirmation import requests as q
from research.reading_windows import build
from research.turn_memory import census
from . import study as s
from .study import c, old

FIRST = "205eb9495521050ac39a275a251105acd68a21017eadbaa1ec45d9fc36417120"
NAMES = q.r.NAMES
FACES = q.r.VIEWS
RAW = q.r.PRIVATE / "uncut/pages.zip"
ROWS = "source.jsonl.gz"
FILES = (
    s.R / "reserve.py",
    "research/reading_confirmation/requests.py",
    "research/reading_confirmation/reserve.py",
    "research/reading_confirmation/exposure.py",
    "research/answer_transfer/printer.py",
    census.s.R / "census.py",
    census.s.R / "study.py",
    old.R / "build.py",
    old.R / "reserve.py",
    old.path("course"),
    census.s.path("census"),
    q.LEDGER,
    RAW,
    s.A / "measurement.md",
)


def norm(text):
    return "".join(
        x for x in unicodedata.normalize("NFKC", text).casefold() if x.isalnum()
    )


def phrases(text):
    for j in range(len(text) - 46):
        yield text[j : j + 47]


def donate(names):
    values = defaultdict(list)
    for i, k in enumerate(names):
        values[k].append(i)
    target = [None] * len(names)
    for v in values.values():
        if len(v) < 2:
            raise ValueError("A collection needs a second article")
        for j, i in enumerate(v):
            target[i] = v[(j + 1) % len(v)]
    return target


def overlap(docs, texts):
    full = defaultdict(set)
    grams = defaultdict(set)
    for i, row in enumerate(docs):
        key = norm(row["passage"])
        assert key
        full[key].add(i)
        for part in phrases(key):
            grams[part].add(i)
    whole = set()
    shared = set()
    seen = set()
    for text in texts:
        if text in seen:
            continue
        seen.add(text)
        key = norm(text)
        whole.update(full.get(key, ()))
        for part in phrases(key):
            if part in grams:
                shared.update(grams[part])
    return len(seen), whole, shared


def pages():
    _, docs = q.inputs(s.PAGES)
    photos = c.read(q.LEDGER)
    assert len(docs) == len(photos) == 256
    assert Counter(d["key"] for d in docs) == {k: 64 for k in NAMES}
    other = donate([d["key"] for d in docs])
    ids = set()
    with ZipFile(RAW) as old_pages:
        for j, (d, p) in enumerate(zip(docs, photos, strict=True)):
            assert d["id"] == p["id"] and len(d["questions"]) == 2
            assert d["passage"] != docs[other[j]]["passage"]
            for v in FACES:
                assert p[v] not in ids and p[v] != photos[other[j]][v]
                assert c.digest(old_pages.read(p[v])) == p[v]
                ids.add(p[v])
        assert len(ids) == len(old_pages.namelist()) == 512
    return docs, photos, other


def sources(release):
    records = list(s.rows(release, ROWS))
    assert len(records) == 256
    return records


def main(pin):
    now, bind = s.begin("source", *FILES)
    assert pin == FIRST and c.sha(s.A / "measurement.md") == pin
    docs, photos, other = pages()
    census_doc = census.s.read("census", s.CENSUS)
    courses = {}
    courses["coqa"] = overlap(
        docs, (item["story"] for item in census.s.rows(census_doc, census.FIT))
    )
    before = old.read("course", s.COURSE)
    items, counts = build.filtered()
    assert counts == before["unavailable"]
    train = items["train"]
    ids = sha256()
    for r in train:
        ids.update(r["id"].encode())
    assert ids.hexdigest() == before["source_order"]["train"] and len(train) == 162549
    courses["joint"] = overlap(docs, (r["passage"] for r in train))
    del items, train
    rows = []
    for i, d in enumerate(docs):
        row = dict(**d, ordinal=i, donor=other[i], media=photos[i])
        row["training"] = {
            k: dict(equal=i in full, shared=i in shared)
            for k, (_, full, shared) in courses.items()
        }
        rows.append(row)
    totals = {}
    for k, (n, full, shared) in courses.items():
        totals[k] = dict(
            pages=n,
            whole=len(full),
            shared=len(shared),
            touched={
                label: sum(docs[i]["key"] == label for i in full | shared)
                for label in NAMES
            },
        )
    files = {ROWS: c.rows(s.W / ROWS, rows)}
    assert sources(dict(files=files)) == rows
    s.finish(
        "source",
        now,
        bind,
        documents=len(rows),
        photos=512,
        questions=512,
        files=files,
        exposure=totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
