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
    if sha(r.OUT) != source or sha(exposure.PUBLIC) != screen or not read(exposure.PUBLIC)["qualified"]:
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
    )


def verified(b):
    docs = exposure.verify(b["exposure"], b["selection"])
    counts = Counter(d["key"] for d in docs)
    assert all(r.MIN <= counts[k] <= r.KEEP for k in r.NAMES) and set(counts) == set(r.NAMES)
    return docs


def paint(documents):
    # The paragraph reflows independently. Never reuse the other face's boxes.
    fonts = {(lang, v): r.printer(lang, v) for lang in r.FONTS for v in r.VIEWS}
    photos, pages = [], {}
    for d in documents:
        row = dict(id=d["id"], sizes={})
        for v in r.VIEWS:
            page, positions = fonts[d["key"][:2], v].print(d["passage"])
            assert len(positions) == len(d["passage"])
            raw = r.old.encode(page, "clean")
            h = sha256(raw).hexdigest()
            assert h not in pages
            row["sizes"][v] = list(page.size)
            row[v] = h
            pages[h] = raw
        photos.append(row)
    return photos, pages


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
    assert all(r.MIN <= counts[k] <= r.KEEP for k in r.NAMES)


def sweeps(rows):
    for view in r.VIEWS:
        indices = [i for i, rec in enumerate(rows) if rec["clock"] and rec["format"] == view]
        assert len(indices) == 2 * TAKE * len(r.NAMES)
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
    assert len(list(sweeps(calls))) == 768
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
        call = prep.measure(proc, doc, j, "question" if h is None else "image", picture.get(h), clock)
        assert call["raster"] == h and call["clock"] == clock
        records.append(dict(**call, format=v))
    assert len(records) == 6 * len(docs) and len(list(sweeps(records))) == 768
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
