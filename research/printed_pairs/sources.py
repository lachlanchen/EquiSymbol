"""Seal a second uncut print for each question in the screened article panel."""

from pathlib import Path
from hashlib import sha256
from collections import Counter
from time import perf_counter
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import os
import sys
from research.evidence_geometry import requests as q
from research.reading_confirmation import reserve as printer
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.question_change import paths as d

PUBLIC = Path("evidence/stream-v1/printed-pairs/")
HOME = Path(".local/stream-v1/printed-pairs/")
PLAN = "acf10c820b236e819bbbbeb5d93e6f632b839da5b5b236fcad7af091ee5bd6d5"
PREVIOUS = "ed368ff9294957aa29aa3083d97679a3229beace642a22ab43f90d5beb79d79d"
INBOX = HOME / "cases.jsonl.gz"
PAGES = HOME / "images.zip"
FILES = (INBOX, PAGES)
OUT = PUBLIC / "sources.json"
VIEWS = ("clean", "jpeg")


def bind():
    d.check(PUBLIC / "protocol.md", PLAN)
    d.check(q.OUT, PREVIOUS)
    return dict(
        plan=PLAN,
        inputs=PREVIOUS,
        programs={
            k: sha(k)
            for k in (
                "research/printed_pairs/sources.py",
                "research/evidence_geometry/requests.py",
                "research/reading_confirmation/reserve.py",
                "research/reading_confirmation/requests.py",
                "research/answer_transfer/printer.py",
                "research/visual_reading/reserve.py",
            )
        },
    )


def digest(x):
    return sha256(x).hexdigest()


def generate(docs, pages, store):
    registered = set()
    photos = read(q.LEDGER)
    presses = {(lang, f): printer.printer(lang, f) for lang in printer.FONTS for f in printer.VIEWS}

    def add(blob):
        pin = digest(blob)
        if pin not in registered:
            registered.add(pin)
            store.writestr(pin, blob)
        return pin

    assert len(docs) == len(photos) == 357 and len(pages) == 714
    for i, (item, pictures) in enumerate(zip(docs, photos, strict=True)):
        assert item["id"] == pictures["id"] and len(item["questions"]) == 2
        for face, opposite in [("sans", "serif"), ("serif", "sans")]:
            raw = pages[pictures[face]]
            assert add(raw) == pictures[face]
            press = presses[q.prompt(item)["key"][:2], opposite]
            for j, question in enumerate(item["questions"]):
                supported = press.supports(question)
                if supported:
                    image, loc = press.print(question)
                    assert len(loc) == len(question)
                for variant in VIEWS:
                    prompt = add(printer.old.encode(image, variant)) if supported else None
                    yield dict(
                        article=i,
                        key=item["key"],
                        id=item["id"],
                        slot=j,
                        face=face,
                        question_face=opposite,
                        quality=variant,
                        question=digest(question.encode()),
                        image=prompt,
                        source=pictures[face],
                    )


def verify(pin):
    r = d.read(OUT, pin)
    assert r["bindings"] == bind()
    assert r["files"] == {k.name: sha(k) for k in FILES}
    return r


def cases(r):
    return load_rows(INBOX, r["files"][INBOX.name])


def main(plan):
    start = perf_counter()
    root = bounds(8, False)
    if plan != PLAN or not __debug__ or any(k.exists() for k in (*FILES, OUT)):
        raise ValueError("Require new case archive")
    os.umask(0o077)
    b = bind()
    _, docs = q.inputs(PREVIOUS)
    pages = q.page_bytes(docs)
    HOME.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=HOME) as td:
        archive = Path(td) / PAGES.name
        with ZipFile(archive, "w") as z:
            rows = list(generate(docs, pages, z))
        count = Counter(x["key"] for x in rows)
        mask = Counter(x["key"] for x in rows if x["image"] is None)
        assert sum(count.values()) == 2856 and sorted(count.values()) == [296, 512, 1024, 1024]
        with ZipFile(archive) as z:
            names = z.namelist()
            assert len(names) == len(set(names)) and all(digest(z.read(f)) == f for f in names)
            assert set(names) == set(pages) | {x["image"] for x in rows if x["image"]}
        table = Path(td) / INBOX.name
        save_rows(table, rows)
        assert rows == list(load_rows(table, sha(table)))
        table.rename(INBOX)
        archive.rename(PAGES)
    info = dict(
        bindings=b,
        files={k.name: sha(k) for k in FILES},
        images=len(names),
        articles=len(docs),
        known_pages=len(pages),
        counts=dict(count),
        missing=dict(mask),
        cost=receipt(root, start),
    )
    write(OUT, info)
    assert verify(sha(OUT)) == info
    print(count, mask, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
