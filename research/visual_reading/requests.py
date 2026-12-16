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
from . import reserve as r, check

SOURCE = "7bf937095d6f9520817ce55997aa9a28ed3a8b2a5a2dfd135cd623a4eacf3a16"
PHOTOS = "ec7e759904f8137ddf617e31dc9961c049c5139bd574ee775fd450fe3b798578"
EARLIER = "f6cefe410fc194a03b92dd8b04b00f330e8f7361cc024c6a860627d6d84213ba"
OUT = r.PUBLIC / "requests.json"
BODIES = r.PRIVATE / "requests.jsonl.gz"
FORMATS = (*r.VIEWS, "question")
TAKE = 16


def images():
    if not __debug__ or sha(check.OUT) != PHOTOS or sha(r.OUT) != SOURCE:
        raise ValueError("Need unaltered publication and image audit")
    a = read(check.OUT)
    assert (
        a["selection"] == SOURCE
        and sha(check.LEDGER) == a["ledger"]
        and sha(check.__file__) == a["code"]
    )
    result = read(check.LEDGER)
    assert len(result) == len({row["id"] for row in result}) == r.LIMIT * len(r.NAMES)
    return result


def binding():
    if not __debug__ or sha(prep.OUT) != EARLIER:
        raise ValueError("Earlier generator instructions missing")
    assert read(prep.OUT)["bindings"] == prep.binding(prep.RULE)
    images()
    return dict(
        selection=SOURCE,
        print_audit=PHOTOS,
        earlier=EARLIER,
        views=list(FORMATS),
        first=TAKE,
        code=sha(__file__),
        source_code=sha(r.__file__),
        external=sha(prep.__file__),
    )


def addresses(documents):
    counts = Counter()
    for doc, photo in zip(documents, images(), strict=True):
        key = doc["key"]
        assert photo["id"] == doc["id"] and len(doc["questions"]) == 2
        clock = counts[key] < TAKE
        counts[key] += 1
        for slot in (0, 1):
            for view in FORMATS:
                yield doc, slot, view, photo.get(view), clock and view != "question"
    assert counts == {key: r.LIMIT for key in r.NAMES}


def page_bytes(documents):
    fonts = {lang: r.Print(lang) for lang in r.FONTS}
    photos = {}
    for doc, photo in zip(documents, images(), strict=True):
        image, _ = fonts[doc["key"][:2]].print(doc["passage"])
        assert list(image.size) == photo["size"] and doc["id"] == photo["id"]
        for view in r.VIEWS:
            payload = r.encode(image, view)
            assert sha256(payload).hexdigest() == photo[view] and photo[view] not in photos
            photos[photo[view]] = payload
    return photos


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
    assert info["bindings"] == binding()
    docs = r.inputs(SOURCE)
    calls = list(load_rows(BODIES, info["bodies"]))
    for call, (d, s, v, image, t) in zip(calls, addresses(docs), strict=True):
        assert (d["id"], d["key"], s, v, image, t) == tuple(
            call[k] for k in ("id", "key", "slot", "format", "raster", "clock")
        )
        assert ("question" if v == "question" else "image") == call["view"]
        assert sha256(d["questions"][s].encode("utf8")).hexdigest() == call["question"]
    assert len(list(sweeps(calls))) == 768
    return calls, docs


def main(source, photos):
    start = perf_counter()
    c = cpu()
    if source != SOURCE or photos != PHOTOS or OUT.exists() or BODIES.exists():
        raise ValueError("Need original roster and a fresh output")
    b = binding()
    docs = r.inputs(SOURCE)
    picture = page_bytes(docs)
    proc = prep.processor()
    records = []
    for doc, j, v, h, clock in addresses(docs):
        call = prep.measure(proc, doc, j, "question" if h is None else "image", picture.get(h), clock)
        assert call["raster"] == h and call["clock"] == clock
        records.append(dict(**call, format=v))
    assert len(records) == 3072 and len(list(sweeps(records))) == 768
    summary = {}
    for v in FORMATS:
        rows = [x for x in records if x["format"] == v]
        summary[v] = dict(
            n=len(rows),
            pieces=sum(x["pieces"] for x in rows),
            max_pieces=max(x["pieces"] for x in rows),
            visual=sum(x["visual"] for x in rows),
        )
    assert summary[r.VIEWS[0]] == summary[r.VIEWS[1]] and not summary["question"]["visual"]
    h = save_rows(BODIES, records)
    assert records == list(load_rows(BODIES, h)) and b == binding()
    write(OUT, dict(bindings=b, bodies=h, counts=summary, cost=receipt(c, start)))
    assert inputs(sha(OUT)) == (records, docs)
    print("prepared", summary, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
