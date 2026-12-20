"""Page addresses and the original raster in training archives.

Only source columns are opened. The independent word recognition and validation
questions are never compared with reference answers here.
"""

from __future__ import annotations
from hashlib import sha256
import os
import sys
from time import perf_counter

from equisymbol import visual_trace as trace
from . import population as p

PARTS = 12
INDEX = p.PUB / "page-index.json"
ADDRESS = p.LOCAL / "page-index.gz"


def supervised(train):
    return [
        r | dict(queries=[q for q in r["queries"] if q["targets"]])
        for r in train
        if any(q["targets"] for q in r["queries"])
    ]


def groups(train):
    items = supervised(train)
    return [
        items[k * len(items) // PARTS : (k + 1) * len(items) // PARTS]
        for k in range(PARTS)
    ]


def size(records):
    return dict(
        pages=len(records),
        words=sum(len(r["boxes"]) for r in records),
        paired_queries=sum(len(r["queries"]) for r in records),
        pairs=sum(len(r["boxes"]) * len(r["queries"]) for r in records),
    )


def bind(population):
    if population != "e1a655d3af231a65f84659032ef1fba38f9f4cb22dfeee61a2ae2408ebd44ca0":
        raise ValueError("Unverified answer locations")
    return dict(
        population=population,
        projection=p.PINS["projection"],
        font=p.sha(trace.FONT),
        code={
            s: p.sha(s)
            for s in (
                "research/visual_localization/sources.py",
                "research/visual_localization/population.py",
                "research/document_reading/archives.py",
                "research/document_reading/projection.py",
                "equisymbol/visual_trace.py",
            )
        },
        parts=PARTS,
    )


def block_indices(rows):
    pages = {}
    for j, (path, _, spec) in enumerate(p.projection.a.entries("training")):
        for k, x in enumerate(
            p.projection.open_shard(path, spec, ["docId", "ucsf_document_id"])
        ):
            key = int(x["docId"])
            if key not in pages:
                pages[key] = dict(
                    page=key,
                    document=x["ucsf_document_id"],
                    shard=j,
                    row=k,
                    index=len(pages),
                )
            if pages[key]["document"] != x["ucsf_document_id"]:
                raise ValueError("Conflicting document")
    if len(pages) != 10194:
        raise ValueError("Training source discrepancy")
    for r in sorted(rows, key=lambda x: x["index"]):
        loc = pages.pop(r["page"])
        if any(r[k] != loc[k] for k in ("page", "document", "index")):
            raise ValueError("Original order changed")
        yield loc
    if pages:
        raise ValueError("Address coverage")


def verify(pin):
    if not pin or p.sha(INDEX) != pin:
        raise ValueError("Require committed checksum of source index")
    v = p.read(INDEX)
    if v["binding"] != bind(v["binding"]["population"]):
        raise ValueError("Address release changed")
    pp = v["binding"]["population"]
    given, diag = p.enrolled(pp)
    a = list(p.load_rows(ADDRESS, v["records"]))
    assert len(a) == 10194 and all(x["index"] == i for i, x in enumerate(a))
    g = groups(given)
    assert list(map(size, g)) == v["sizes"]
    return g, diag, a


def scans(rows, addresses):
    """Yield each requested page once. Only the index and image bytes are projected."""
    indexed = sorted(rows, key=lambda x: x["index"])
    if indexed != rows:
        raise ValueError("Expected source order")
    chosen = {}
    for r in rows:
        item = addresses[r["index"]]
        if any(r[k] != item[k] for k in ("page", "index", "document")):
            raise ValueError("Page mismatch")
        chosen.setdefault(item["shard"], {})[item["row"]] = r
    yielded = 0
    for j, (path, _, spec) in enumerate(p.projection.a.entries("training")):
        if j not in chosen:
            continue
        pending = chosen.pop(j)
        for k, item in enumerate(
            p.projection.open_shard(path, spec, ["docId", "image"])
        ):
            if k not in pending:
                continue
            r = pending.pop(k)
            data = item["image"]["bytes"]
            if (
                int(item["docId"]) != r["page"]
                or sha256(data).hexdigest() != r["encoded"]
            ):
                raise ValueError("Image substitution")
            assert r["index"] == rows[yielded]["index"]
            yielded += 1
            yield r, data
            if not pending:
                break
        if pending:
            raise ValueError("Missing archive entry")
    if yielded != len(rows) or chosen:
        raise ValueError("Incomplete page read")


def validation():
    requests = p.enroll.selected(p.enroll.verify(p.PINS["validation"]))
    assert (
        p.digest([(r["index"], r["id"], r["encoded"]) for r in requests])
        == p.read(p.OUT)["subset"]
    )
    return [
        dict(
            index=r["index"],
            page=r["page"],
            document=r["document"],
            encoded=r["encoded"],
            queries=[dict(id=r["id"], question=r["question"])],
        )
        for r in requests
    ]


def check_alphabet(groups):
    from fontTools.ttLib import TTFont

    with TTFont(str(trace.FONT)) as font:
        glyphs = font.getBestCmap()
        results = {}
        for name, rows in groups.items():
            qs = [q["question"] for r in rows for q in r["queries"]]
            chars = {c for s in qs for c in s if not c.isspace()}
            if any(
                ord(c) not in glyphs or not font.getGlyphID(glyphs[ord(c)])
                for c in chars
            ):
                raise ValueError("Incomplete font")
            if any(not q.strip() or "<|" in q or len(q) > 512 for q in qs):
                raise ValueError("Unprintable")
            results[name] = dict(
                queries=len(qs), characters=len(chars), max_length=max(map(len, qs))
            )
        return results


def main(pin):
    start = perf_counter()
    os.umask(0o077)
    root = p.bounds(6, False)
    if ADDRESS.exists() or INDEX.exists():
        raise ValueError("Existing addresses")
    b = bind(pin)
    train, diag = p.enrolled(pin)
    sizes = list(map(size, groups(train)))
    val = validation()
    letters = check_alphabet(
        dict(training=supervised(train), diagnostic=diag, validation=val)
    )
    entries = list(block_indices(train + diag))
    first = groups(train)[0][:3]
    for _, raw in scans(first, entries):
        assert trace.picture(raw).mode == "RGB"
    records = p.save_rows(ADDRESS, entries)
    assert list(p.load_rows(ADDRESS, records)) == entries
    cost = p.receipt(root, start)
    assert cost["seconds"] < 1500 and not cost["swap_bytes"]
    p.write(
        INDEX,
        dict(binding=b, sizes=sizes, alphabet=letters, records=records, cost=cost),
    )
    print("terminal", p.sha(INDEX), letters, sizes[0], cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
