"""Read real images with the mounted library. No labels, source titles or questions in the model."""

from __future__ import annotations
import gzip
import sys
from time import perf_counter
from collections import Counter
import numpy as np
import orjson
import torch
from PIL import ImageOps, Image

from radial.stream_drawing_book import Book, fingerprint
from radial.stream_example_bank import CLOSE, manifest
from radial.stream_folio import png
from research import stream_drawing_questions as data
from research.stream_history_pairs import h
from research.stream_legend import read, write, sha
from research.emit_stream_inline import cpu, receipt

SAMPLE = "c2210f5133747568f15d83f783da70a131510ee6d9d597d017c0d7b2eb8f3f6b"
SCOPE = data.OUT / "protocol.md"
METHOD = "32324ce55fe52a01279b66938f9633562a97c3bcd240a778e7a48af7effa693a"
DIRECTORY = data.OUT / "directory.json"
LINK = "4fb40f02f2591253c51df9037250fb2bccf7abba41a0b35cfd6d1f71508fd02c"
ORIGINAL = data.ink.PUBLIC / "test.json"
OLD = "26ab48058d50c21e4ac46cc2a0b7aec4951e27513ffee8c132778e3c12bcef49"
EARLIER = data.ink.TARGET / "test-raw.jsonl.gz"
RAW = data.LOCAL / "readings.json"
REPORT = data.OUT / "readings.json"
VIEWS = ("original", "margin", "invert", "double")


def bindings(pin):
    if (
        not __debug__
        or sha(data.REPORT) != SAMPLE
        or sha(SCOPE) != METHOD
        or sha(DIRECTORY) != LINK
        or sha(ORIGINAL) != OLD
    ):
        raise ValueError("Unknown study")
    release = manifest(".", pin)
    if release["directory"] != LINK or sha(EARLIER) != read(ORIGINAL)["predictions"]:
        raise ValueError("Missing input release")
    return {
        str(k): sha(k)
        for k in (data.REPORT, SCOPE, DIRECTORY, CLOSE, ORIGINAL, "research/identify_stream_drawing.py")
    }


def predict(model, source):
    im = source.original().convert("L")
    raw = {}
    for name, plane in zip(
        VIEWS,
        (
            im,
            ImageOps.expand(im, border=17, fill=255),
            ImageOps.invert(im),
            im.resize((2 * im.width, 2 * im.height), Image.Resampling.NEAREST),
        ),
        strict=True,
    ):
        t = perf_counter()
        r = model.read(png(plane))
        elapsed = perf_counter() - t
        # Preserve the first choice even if the actual product would refuse to open the reference.
        page = None if r.match is None else model.page_at(r.match.slot)
        if r.accepted:
            assert page == r.page
        raw[name] = dict(
            **r.report(), seconds=elapsed, first=fingerprint(page), lookup=page.head if page else None
        )
    assert raw["original"]["source"] == source.digest
    return raw


def compare(bank, shelf):
    queries = {}
    for i, c in enumerate(bank):
        im = np.asarray(c.original().convert("L"))
        assert (im.shape == (32, 32) or im.shape == (64, 64)) and np.isin(im, [0, 255]).all()
        key = h(np.packbits(im == 0).tobytes())
        assert key not in queries
        queries[key] = i
    out = [None] * len(bank)
    with gzip.open(EARLIER, "rb") as fp:
        for line in fp:
            r = orjson.loads(line)
            if r["source"] not in queries or r["tag"] not in {"hanziyuan", "evobc", "obimd"}:
                continue
            i = queries[r["source"]]
            assert out[i] is None
            page = shelf.lookup(r["labels"][0])
            out[i] = dict(
                key=r["labels"][0],
                lookup=page.head if page else None,
                first=fingerprint(page),
                binary=r["source"],
                confidence=r["confidence"],
            )
    if not all(out):
        raise RuntimeError("No corresponding earlier input")
    return out


def open_readings(pin):
    if not pin or sha(REPORT) != pin:
        raise ValueError("Supply the signed visual lookup")
    result = read(REPORT)
    assert result["assets"] == bindings(result["release"]) and result["ledger"] == sha(RAW)
    data_rows = data.requests(SAMPLE)
    ledger = read(RAW)
    for r, row in zip(ledger, data_rows, strict=True):
        assert r["index"] == row["index"] and r["original"]["source"] == row["glyph"]
        assert set(r) == set(VIEWS) | {"index", "earlier"}
    return data_rows, ledger


def main(pin):
    t = perf_counter()
    cg = cpu()
    torch.set_num_threads(1)
    if RAW.exists() or REPORT.exists():
        raise FileExistsError(REPORT)
    bound = bindings(pin)
    # Read only images and ordinal order at the call boundary.
    bank = [data.decoded(row) for row in data.requests(SAMPLE)]
    with data.written.reader() as lib:
        mark = perf_counter()
        model = Book.load(lib, pin)
        loaded = perf_counter() - mark
        started = perf_counter()
        runs = [predict(model, cell) for cell in bank]
        reading = perf_counter() - started
        earlier = compare(bank, lib)
    lookup = [dict(index=i, earlier=v, **a) for i, (v, a) in enumerate(zip(earlier, runs, strict=True))]
    write(RAW, lookup)
    stats = {
        key: dict(
            status=Counter(r[key]["status"] for r in runs),
            n=len(runs),
            median=float(np.median([r[key]["seconds"] for r in runs])),
            seconds=sum(r[key]["seconds"] for r in runs),
        )
        for key in VIEWS
    }
    write(
        REPORT,
        dict(
            assets=bound,
            release=pin,
            ledger=sha(RAW),
            restore=loaded,
            total_reading=reading,
            measurements=stats,
            cost=receipt(cg, t),
        ),
    )
    assert open_readings(sha(REPORT))[1] == orjson.loads(orjson.dumps(lookup))
    print(sha(REPORT), stats, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
