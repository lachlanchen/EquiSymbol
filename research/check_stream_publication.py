"""Check the digital reader on the immutable paragraph inventory before any reflow."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
import hashlib
import time
from zipfile import ZipFile
import numpy as np
from PIL import Image
import lxml
from radial.stream_publication import Book, SourceError
from radial.stream_actions import Alphabet, Spellings
from radial.stream_tape import Joint
from radial.stream_codec import StreamCodec
from radial.stream_folio import Folio
from radial.stream_raster import Tiles
from radial.stream_exchange import dumps, loads
from research.stream_legend import sha, read, write, ROOT, EVIDENCE, ASSETS
from research.stream_inline_material import BOOK
from research.emit_stream_inline import receipt, cpu

P = EVIDENCE / "inline"
D = ROOT / "inline"
DEST = P / "source/result.json"
HIDDEN = D / "source-audit.json"
PINS = {
    P / "source/plan.md": "108a04b297233b74b55f867ae255a2c07bc2baf334df49c11df5d18fb19bbc4f",
    P / "sources.json": "4fe83e786bd6f2b3af5aca92a7b88f5271072f5ebd46d01b759628f86b93a0c9",
    P / "print/sources.json": "38efcd70b447a3ac53fc7455f053f31176cddcd3ec242f3be42d9a165f9e7637",
    P / "contrast/sources.json": "19dfb33b3608ae191e6fe9b6b9ccb9f735aa2b95da846df2ff8966918f2405c8",
    P / "regions/sources.json": "f012a3d666f518c4b5bdb93c17648edb81fe969b54cfcc320fb852b0ef8b8b05",
}


def h(blob):
    return hashlib.sha256(blob).hexdigest()


def bindings():
    if not __debug__ or any(sha(k) != v for k, v in PINS.items()):
        raise ValueError("Wrong source evidence")
    return {str(k): v for k, v in PINS.items()} | {
        k: sha(k)
        for k in (
            "research/check_stream_publication.py",
            "radial/stream_publication.py",
            "radial/stream_exchange.py",
            "radial/stream_folio.py",
            "radial/stream_actions.py",
            "radial/stream_tape.py",
            "radial/stream_raster.py",
            "models/glyph-stream/bytes.json",
            "models/glyph-stream/tiles/manifest.json",
        )
    }


def chinese():
    info = read(P / "sources.json")
    assert sha(BOOK) == info["source"]
    z = ZipFile(BOOK)
    raw = BOOK.read_bytes()
    rows = []
    for filename in ("calibration.json", "evaluation.json"):
        assert sha(D / filename) == info["files"][filename]
        rows.extend(d for d in read(D / filename) if "locator" in d)
    start = time.perf_counter()
    book = Book.epub(raw)
    elapsed = time.perf_counter() - start
    # Original panel numbers p,h1,h2,h3 in spine order. Reconcile extra headings.
    indices = Counter()
    lookup = {}
    for i, m in enumerate(book.entries):
        if m.kind in {"p", "h1", "h2", "h3"}:
            lookup[m.member + "#block-" + str(indices[m.chapter])] = i
            indices[m.chapter] += 1
    return "epub", "zh", book, [(lookup[r["locator"]], r) for r in rows], z.read, elapsed


def english(collection):
    meta = read(P / collection / "sources.json")
    base = collection == "print"
    if base:
        roster = ROOT / "inline-pages/material.json"
        assert sha(roster) == meta["reference_file"]
    else:
        roster = D / collection / "books/placement.json"
        assert sha(roster) == meta["placement"]
    by = defaultdict(list)
    for r in read(roster):
        by[str(r["book"])].append(r)
    sources = meta["books" if base else "works"]
    assert set(sources) == set(by)
    for k, source in sources.items():
        path = ROOT / ("inline-pages" if base else "more-print") / k
        data = (path.parent if base else path) / (k + "-h.htm")
        assert sha(data) == source["html"]
        charset = "latin-1" if k in ("19499", "36372") else "utf-8"
        pages = {key: (path / key).read_bytes() for key in source["files"]}
        assert all(h(pages[key]) == v for key, v in source["files"].items())
        start = time.perf_counter()
        book = Book.html(data.read_bytes(), pages, encoding=charset)
        elapsed = time.perf_counter() - start
        lookup = {m.paragraph: i for i, m in enumerate(book.entries) if m.kind == "p"}
        yield (
            collection,
            k,
            book,
            [(lookup[r["paragraph"]], r) for r in by[k]],
            lambda member: (path / member).read_bytes(),
            elapsed,
        )


def image(source, raw, meta):
    assert h(raw) == meta.get("file", meta.get("content"))
    with Image.open(BytesIO(raw)) as src:
        # The two source studies used different digests before display.
        rgba = src.convert("RGBA")
        if source == "epub":
            from radial.stream_folio import Glyph

            v = Glyph.from_image(src).digest
        else:
            white = Image.new("RGB", src.size, "white")
            white.paste(rgba, mask=rgba.getchannel("A"))
            a = np.asarray(white.convert("L"))
            v = h(a.tobytes() + np.asarray(a.shape, "<u4").tobytes())
        assert v == meta["raster"] and list(src.size) == meta["size"]
        return rgba


def verify(line, row, source, fetch, routes):
    f = line.surface
    assert line.entry.text == f.project() == row["text"]
    indices = [i for i, c in enumerate(row["text"]) if c == "\ufffc"]
    pics = []
    for i, x, w in zip(indices, line.pictures, row["drawings"], strict=True):
        assert x.index == i and x.file == w["addr"]
        blob = fetch(w["addr"])
        expect = image(source, blob, w)
        g = f.cells[i]
        assert g.rgba == expect.tobytes() and (g.width, g.height) == expect.size and x.sha256 == h(blob)
        pics.append((i, x.glyph))
    frame_bytes = 0
    raws = []
    for p in f.pages():
        frame_bytes += len(p)
        raws.extend(Folio.read(p).cells)
    assert Folio(tuple(raws)).strip_labels() == f.strip_labels()
    info = dict(fingerprint=f.fingerprint, positions=pics, frame_bytes=frame_bytes)
    for name, j in routes.items():
        record = line.tape(j)
        binary = dumps(record)
        replay = j.read(loads(binary, j))
        assert replay.cells.strip_labels() == f.strip_labels() and replay.cells.project() == row["text"]
        assert [i for i, _ in replay.objects] == indices
        assert tuple(replay.addresses) == j.code.recover(record.words).ids
        assert not any(x or y for x, y in replay.errors)
        # Independently interleave the two text vocabularies with first-occurrence local codes.
        seq = []
        bank = {}
        for n, run in enumerate(row["text"].split("\ufffc")):
            if n:
                key = pics[n - 1][1]
                seq.append(bank.setdefault(key, j.start + len(bank)))
            if run:
                seq.extend(j.alphabet.encode(run))
        assert tuple(seq) == replay.addresses
        info[name] = dict(addresses=len(seq), unique=len(record.bank), bytes=len(binary), sha=h(binary))
    return info


def run(source, k, book, rows, fetch, elapsed, routes):
    start = time.perf_counter()
    unique = {}
    for index, row in rows:
        if index in unique:
            # 'placed' is a destination rectangle on each rendered page.
            # Everything describing the actual digital image must agree.
            a, b = unique[index], row
            assert a["text"] == b["text"]
            for left, right in zip(a["drawings"], b["drawings"], strict=True):
                assert {k: v for k, v in left.items() if k != "placed"} == {
                    k: v for k, v in right.items() if k != "placed"
                }
        unique[index] = row
    out = []
    counts = Counter(
        indexed=len(book.entries),
        paragraphs=sum(m.kind == "p" for m in book.entries),
        pictured=sum(bool(m.sources) for m in book.entries),
        references=sum(len(m.sources) for m in book.entries),
        unsupported_markup=sum(bool(m.issue) for m in book.entries),
        panel=len(unique),
        repeated_views=len(rows) - len(unique),
    )
    images = Counter()
    for idx, row in unique.items():
        counts["positive" if row["drawings"] else "negative"] += 1
        counts["occurrences"] += len(row["drawings"])
        counts["letters"] += len(row["text"]) - len(row["drawings"])
        try:
            result = verify(
                book.at(idx, routes["native"].alphabet.spelling.tiles), row, source, fetch, routes
            )
        except (ValueError, SourceError, AssertionError, KeyError) as ex:
            import traceback

            counts["failure"] += 1
            which = traceback.extract_tb(ex.__traceback__)[-1]
            out.append(dict(index=idx, error=type(ex).__name__, line=which.lineno, where=which.name))
            if counts["failure"] <= 2:
                print("error", k, idx, type(ex).__name__, which.lineno, which.name)
            continue
        out.append(dict(index=idx, **result))
        counts["exact"] += 1
        counts["png_bytes"] += result["frame_bytes"]
        images.update(x for i, x in result["positions"])
        for name in routes:
            for u in ("addresses", "bytes", "unique"):
                counts[name + "_" + u] += result[name][u]
    print(k, counts["exact"], counts["failure"], round(time.perf_counter() - start, 2))
    return (
        dict(
            collection=source,
            book=k,
            counts=dict(counts),
            distinct_pictures=len(images),
            index_s=elapsed,
            replay_s=time.perf_counter() - start,
        ),
        images,
        out,
    )


def main():
    start = time.perf_counter()
    cg = cpu()
    assert (
        int((cg / "memory.max").read_text()) <= 4 * 2**30 and not DEST.exists() and not HIDDEN.exists()
    )
    pins = bindings()
    spec = Spellings(Tiles.load())
    routes = dict(
        native=Joint(Alphabet.native(spec, StreamCodec.load(ASSETS / "bytes.json"))),
        qwen=Joint(Alphabet.qwen(spec)),
    )
    totals = defaultdict(Counter)
    rasters = defaultdict(Counter)
    rows = {}
    details = []

    def sources():
        yield chinese()
        for collection in ("print", "contrast", "regions"):
            yield from english(collection)

    for source in sources():
        rec, pix, out = run(*source, routes)
        rows[rec["book"]] = out
        details.append(rec)
        for label in (rec["collection"], "all"):
            totals[label].update(rec["counts"])
            rasters[label].update(pix)
    assert len(rows) == len(details) == 20 and bindings() == pins
    write(HIDDEN, rows)
    write(
        DEST,
        dict(
            bindings=pins,
            private=sha(HIDDEN),
            views=details,
            counts=totals,
            distinct={k: len(v) for k, v in rasters.items()},
            lxml=lxml.__version__,
            vocabulary={k: j.vocab for k, j in routes.items()},
            agreement=totals["all"]["exact"] == totals["all"]["panel"],
            cost=receipt(cg, start),
        ),
    )
    print("terminal", sha(DEST), totals["all"])


if __name__ == "__main__":
    main()
