"""Authenticate both ledgers, physical streams and every view decision before scoring."""

from collections import Counter
from io import BytesIO
from pathlib import Path
from math import isclose
import sys
from PIL import Image
from radial.ilm.paper import BookInput
from radial.stream_folio import Folio
from research.reading_windows.seal import accepted
from research.visual_desk.nhc_score import recovered
from equisymbol.glyphs import Strip
from . import panel, pictures, source, study as s
from .study import c


def original(photo, raw):
    with Image.open(BytesIO(raw)) as source_image:
        assert (
            source_image.size == photo.size
            and source_image.convert("RGBA").tobytes() == photo.tobytes()
        )


def winner(n, q, views, index, start, stop, mass):
    choice = accepted(n, q, views, "joint", [0.0, 0.0])
    assert choice["best"] == index and (choice["left"], choice["right"]) == (
        start,
        stop,
    )
    empty = choice["probability_empty"]
    if empty < 0.9999999:
        assert isclose(choice["probability"] / (1 - empty), mass, abs_tol=1e-7)
    assert 0 < mass <= 1.00001


def typed(mechanism):
    data, counts = source.assemble(False)
    assert (
        counts == mechanism["source"]
        and c.digest("".join(r["key"] for r in data)) == mechanism["order"]
    )
    painter = BookInput("trained")
    checked = 0
    for method in s.METHODS:
        path = s.WORK / "typed" / method
        for row, entry in zip(
            data, s.entries(mechanism, "typed/" + method + ".gz"), strict=True
        ):
            assert entry["condition"] == method and entry["id"] == row["key"]
            a, b = entry["start"], entry["end"]
            winner(
                len(row["passage"]),
                len(row["question"]),
                entry["views"],
                entry["index"],
                a,
                b,
                entry["probability"],
            )
            h = entry["strip"]
            blobs = {
                h[k]: c.check(path / h[k], h[k]).read_bytes()
                for k in ("packet", "png", "framed")
                if k in h
            }
            strip = Strip._unpack(h, blobs)
            assert strip.ink == Folio(
                painter.stream(row["passage"][a:b]).blind().visual.cells
            )
            checked += 1
    assert checked == 3 * len(data)
    return checked


def photos(release):
    requests = pictures.requests()
    records = iter(s.entries(release, pictures.LEDGER))
    seen = set()
    for method in panel.READERS:
        for q in requests:
            meta, page, ask = pictures.input_images(q, method)
            r = next(records)
            assert all(r[k] == v for k, v in meta.items()) and r["seconds"] > 0
            if r["error"] is not None:
                assert r["folder"] is None
                yield r, None, None
                continue
            assert r["folder"] == method + "-" + q["id"] and r["folder"] not in seen
            seen.add(r["folder"])
            where = pictures.FOLDER / r["folder"]
            doc = c.read(where / "record.json", r["packet"])
            assert (
                doc["native"]
                and doc["release"] == release["methods"][method]["release"]
            )
            assert doc["reader"] == (
                "printed" if method == "Screenshots" else "article"
            )
            assert (
                doc["input"] == "image"
                and not doc["offered_previous"]
                and not doc["used_previous"]
            )
            assert all(
                Path(k).name == k and c.sha(where / k) == v
                for k, v in doc["files"].items()
            )
            cells = {name: recovered(doc, where, name) for name in doc["strips"]}
            original(cells["page"][1], page)
            original(cells["capture"][1], ask)
            assert len(cells["question"][0].ink) == len(cells["capture"][0].ink)
            answer = cells["answer"][0]
            paper = cells["page"][0]
            quotes = [a for a in doc["locations"] if a["kind"] == "quote"]
            if doc["action"] == "quote":
                (quote,) = quotes
                i, j = quote["start"], quote["stop"]
                actual = cells.get("original", cells["answer"])[0]
                assert 0 <= i < j <= len(paper.ink) and len(answer.ink) == len(
                    actual.ink
                )
                assert paper.ink.cells[i:j] == actual.ink.cells
                if method != "Screenshots":
                    m = doc["strips"]
                    qsize = m["question"]["marks"]
                    from equisymbol.window_reader import windows

                    owners = [
                        k
                        for k, w in enumerate(windows(len(paper.ink), qsize))
                        if w.first <= i < w.stop
                    ]
                    (index,) = owners
                    winner(
                        len(paper.ink), qsize, doc["views"], index, i, j, doc["mass"]
                    )
            else:
                assert method == "Screenshots" and not quotes
            yield r, doc, answer
    assert next(records, None) is None
    assert set(p.name for p in pictures.FOLDER.iterdir()) == seen


def main(pin):
    t, b = s.begin(
        "seal",
        s.ROOT / "seal.py",
        s.path("pictures"),
        s.path("mechanism"),
        "research/reading_windows/seal.py",
        "research/visual_desk/nhc_score.py",
        "radial/stream_folio.py",
        "equisymbol/page_packets.py",
    )
    x = s.read("pictures", pin)
    y = s.read("mechanism", x["mechanism"])
    count = Counter()
    success = Counter()
    for row, meta, _ in photos(x):
        count[row["method"]] += 1
        success[row["method"]] += int(meta is not None)
    assert all(
        count[k] == 66 and success[k] == x["methods"][k]["saved"] for k in panel.READERS
    )
    a = typed(y)
    s.finish(
        "seal",
        t,
        b,
        pictures=pin,
        mechanism=x["mechanism"],
        attempts=dict(count),
        records=dict(success),
        typed=a,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
