"""Bind each original question to a pair of complete pages and a question-only call."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
import sys
from time import perf_counter

from research.emit_stream_inline import cpu, receipt
from research.printed_questions import prepare as prep
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.reading_confirmation import requests as previous
from . import reserve as r, exposure

EARLIER = "f6cefe410fc194a03b92dd8b04b00f330e8f7361cc024c6a860627d6d84213ba"
OUT = r.PUBLIC / "requests.json"
BODIES = r.PRIVATE / "requests.jsonl.gz"
FORMATS = (*r.VIEWS, "question")
TAKE = 16


LEDGER = r.PRIVATE / "print.json"


def binding(source, screen):
    if not __debug__ or sha(prep.OUT) != EARLIER:
        raise ValueError("Original generator instructions required")
    if sha(r.OUT) != source or sha(exposure.PUBLIC) != screen:
        raise ValueError("Require full source qualification")
    assert read(prep.OUT)["bindings"] == prep.binding(prep.RULE)
    return dict(
        selection=source,
        exposure=screen,
        earlier=EARLIER,
        views=list(FORMATS),
        first=TAKE,
        code=sha(__file__),
        source_code=sha(r.__file__),
        exposure_code=sha(exposure.__file__),
        external=sha(prep.__file__),
        painter=sha(previous.__file__),
    )


def verified(b):
    docs = exposure.verify(b["exposure"], b["selection"])
    counts = Counter(d["key"] for d in docs)
    assert set(counts).issubset(set(r.NAMES)) and all(counts[k] <= r.KEEP[k] for k in r.NAMES)
    assert {k: counts[k] for k in r.NAMES} == {
        k: v["kept"] for k, v in read(exposure.PUBLIC)["collections"].items()
    }
    return docs


def prompt(doc):
    """Only selects the instruction language and printing alphabet. No string translation."""
    return dict(doc, key="en-writing") if doc["key"] == "de-writing" else doc


def paint(documents):
    return previous.paint([prompt(x) for x in documents])


def measure(proc, document, slot, view, png, timed):
    record = prep.measure(proc, prompt(document), slot, view, png, timed)
    return dict(record, key=document["key"])


def expected(documents):
    return (
        2 * len(r.VIEWS) * 3 * sum(min(TAKE, n) for n in Counter(x["key"] for x in documents).values())
    )


def page_bytes(documents):
    photos, pages = paint(documents)
    assert read(OUT)["pages"] == sha(LEDGER) and photos == read(LEDGER)
    return pages


def addresses(documents, photos):
    counts = Counter()
    for doc, photo in zip(documents, photos, strict=True):
        k = doc["key"]
        assert photo["id"] == doc["id"] and len(doc["questions"]) == 2
        timed = counts[k] < TAKE
        counts[k] += 1
        for j in (0, 1):
            for v in FORMATS:
                yield doc, j, v, photo.get(v), timed and v != "question"
    assert all(counts[k] <= r.KEEP[k] for k in r.NAMES)


def sweeps(rows):
    for view in r.VIEWS:
        indices = [i for i, rec in enumerate(rows) if rec["clock"] and rec["format"] == view]
        assert len(indices) == len(set(indices))
        for j in range(3):
            for i in indices[:: 1 if j % 2 == 0 else -1]:
                yield j, i


def inputs(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Unconfirmed requests")
    info = read(OUT)
    assert info["bindings"] == binding(info["bindings"]["selection"], info["bindings"]["exposure"])
    docs = verified(info["bindings"])
    photos = read(LEDGER)
    assert sha(LEDGER) == info["pages"]
    calls = list(load_rows(BODIES, info["bodies"]))
    for call, (d, s, v, image, t) in zip(calls, addresses(docs, photos), strict=True):
        assert (d["id"], d["key"], s, v, image, t) == tuple(
            call[k] for k in ("id", "key", "slot", "format", "raster", "clock")
        )
        assert ("question" if v == "question" else "image") == call["view"]
        assert sha256(d["questions"][s].encode("utf8")).hexdigest() == call["question"]
    assert len(list(sweeps(calls))) == expected(docs)
    return calls, docs


def main(source, screen):
    start = perf_counter()
    c = cpu()
    if any(p.exists() for p in (OUT, BODIES, LEDGER)):
        raise ValueError("Need original roster and a fresh output")
    b = binding(source, screen)
    docs = verified(b)
    photos, picture = paint(docs)
    proc = prep.processor()
    records = []
    for doc, j, v, h, clock in addresses(docs, photos):
        call = measure(proc, doc, j, "question" if h is None else "image", picture.get(h), clock)
        assert call["raster"] == h and call["clock"] == clock
        records.append(dict(**call, format=v))
    assert len(records) == 6 * len(docs) and len(list(sweeps(records))) == expected(docs)
    summary = {}
    for v in FORMATS:
        rows = [x for x in records if x["format"] == v]
        summary[v] = dict(
            n=len(rows),
            pieces=sum(x["pieces"] for x in rows),
            max_pieces=max(x["pieces"] for x in rows),
            visual=sum(x["visual"] for x in rows),
        )
    assert all(summary[v]["visual"] > 0 for v in r.VIEWS) and not summary["question"]["visual"]
    h = save_rows(BODIES, records)
    assert records == list(load_rows(BODIES, h)) and b == binding(source, screen)
    write(LEDGER, photos)
    changed = sum(x["sizes"]["serif"] != x["sizes"]["sans"] for x in photos)
    write(
        OUT,
        dict(
            bindings=b,
            bodies=h,
            pages=sha(LEDGER),
            different_height=changed,
            counts=summary,
            cost=receipt(c, start),
        ),
    )
    assert inputs(sha(OUT)) == (records, docs)
    print("prepared", summary, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
