"""Reserve unseen single-article pages and store only anonymous ink at the reader boundary."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
import struct
import sys
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

from radial.stream_folio import Folio, Glyph
from radial.stream_shaping import Shaper, UnavailableOutline, versions
from research import enroll_stream_written_transfer as prior
from research import reserve_stream_shaped as foreign
from research.compile_stream_thumbnails import PUBLIC, PRIVATE
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import sha, read, write

PLAN = PUBLIC / "comparison.md"
METHOD = "242990d26a5969a441de8f09b45e13fc6cf6b8f0e96336eb38bf771407e555f7"
SCREENED = "f82aaf1eb7b8ed432c0b4eed769c904fea17608524f77fc4b58e5bec88a5d371"
PREVIOUS = "27b3d850f27efe77f7365653931e647428a3e9c3f7b13468434fa43b9b042a9f"
REPORT = PUBLIC / "fresh.json"
STUDY = PRIVATE / "extra"
SOURCES = STUDY / "pages.json"
IMAGES = STUDY / "pixels.zip"
RESPONSE = STUDY / "keys.json"
FILES = (
    "research/reserve_stream_glance.py",
    "research/reserve_stream_shaped.py",
    "radial/stream_folio.py",
    "radial/stream_shaping.py",
    "research/compile_stream_thumbnails.py",
    "research/stream_legend.py",
)
LANG = prior.first.LANGUAGES


def bindings():
    if (
        not __debug__
        or sha(PLAN) != METHOD
        or sha(prior.census.OUTPUT) != SCREENED
        or sha(prior.STUDY) != PREVIOUS
    ):
        raise ValueError("changed methods or admission")
    return dict(
        plan=METHOD,
        previous=PREVIOUS,
        overlap=SCREENED,
        files={f: sha(f) for f in FILES},
        fonts=versions(),
    )


def previous(a, b, sources, owners):
    taken = set()
    index = {s["rank"]: s for s in a + b}
    assert len(index) == len(a) + len(b)
    for source, owner in zip(sources, owners, strict=True):
        parts = [index[k] for k in owner["source_ranks"]]
        assert [part["group"] for part in parts] == owner["components"]
        assert "\n\n".join(s["context"] for s in parts) == source["context"]
        taken.add(("passage", prior.base.norm(source["context"])))
        for part in parts:
            if "questions" not in part:
                part = prior.individual(part)
            assert all(v in owner["ids"] for v in part["ids"])
            assert all(v in source["questions"] for v in part["questions"])
            taken.update(prior.fields(part))
    return taken


def body(g):
    return struct.pack("<II", g.width, g.height) + g.rgba


class Palette:
    def __init__(self):
        self.table = {}
        self.cells = []

    def add(self, folio):
        ids = []
        for g in folio.cells:
            k = (g.width, g.height, g.rgba)
            if k not in self.table:
                self.table[k] = len(self.cells)
                self.cells.append(g.anonymous())
            ids.append(self.table[k])
        return ids

    def export(self, path):
        with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
            for i, g in enumerate(self.cells):
                z.writestr(str(i), body(g))


def restore(z):
    cells = []
    for i, name in enumerate(z.namelist()):
        if name != str(i):
            raise ValueError("altered table")
        v = z.read(name)
        cells.append(Glyph(*struct.unpack("<II", v[:8]), v[8:]))
    return cells


def boundaries(shaped, rule):
    first = rule["answers"][0]
    x, y = rule["offset"]
    assert shaped.text[x:y] == first and shaped.text.index(first) == x
    one = shaped.locate(x, y)
    if not one or one[1] - one[0] > 96:
        return None
    candidates = {form: foreign.occurrences(shaped, form) for form in rule["answers"]}
    if list(one) not in candidates[first]:
        return None
    return {word: v for word, v in candidates.items() if v}


def trace(entries, keys, old):
    painter = Shaper()
    book = Palette()
    counts = {lang: Counter() for lang in LANG}
    new = set()
    seen = set()
    pts = []
    targets = []
    papers = []
    for source in sorted(entries, key=lambda x: x["rank"]):
        lang = source["language"]
        group = source["group"]
        counter = counts[lang]
        counter["screened"] += 1
        names = set(prior.fields(prior.individual(source)))
        if names & old:
            counter["previous"] += 1
            continue
        if names & new:
            counter["repeated"] += 1
            continue
        try:
            q, p = map(painter, (source["question"], source["context"]))
        except UnavailableOutline:
            counter["no_outline"] += 1
            continue
        except ValueError:
            counter["rendering"] += 1
            continue
        if len(q.cells) + len(p.cells) > 960:
            counter["size"] += 1
            continue
        answers = boundaries(p, keys[source["rank"]])
        if not answers:
            counter["edges"] += 1
            continue
        pair = (q.fingerprint, p.fingerprint)
        if pair in seen:
            counter["same_pixels"] += 1
            continue
        seen.add(pair)
        new.update(names)
        counter["admitted"] += 1
        set_name = "reserve" if counter["admitted"] % 4 == 0 else "current"
        counter[set_name] += 1
        meta = dict(
            index=len(pts),
            language=lang,
            panel=set_name,
            rank=source["rank"],
            group=group,
            q_pixels=pair[0],
            p_pixels=pair[1],
            sizes=[len(q.cells), len(p.cells)],
            addresses=sha256(source["id"].encode()).hexdigest(),
        )
        pts.append(dict(**meta, question=book.add(q.cells), passage=book.add(p.cells)))
        targets.append(dict(**meta, text=source["context"], offsets=p.offsets, answers=answers))
        papers.append(meta)
        if len(pts) % 256 == 0:
            print("admitted", len(pts), flush=True)
    for lang, c in counts.items():
        assert c["screened"] == sum(
            v for k, v in c.items() if k not in ("screened", "current", "reserve")
        )
        assert c["admitted"] == c["current"] + c["reserve"]
    return book, pts, targets, papers, counts


def read_source(pin, *, future=False):
    if not __debug__ or sha(REPORT) != pin:
        raise ValueError("missing external source digest")
    study = read(REPORT)
    if (
        study["bindings"] != bindings()
        or sha(SOURCES) != study["sources"]
        or sha(IMAGES) != study["ink"]
    ):
        raise ValueError("changed visual inputs")
    rows = read(SOURCES)
    with ZipFile(IMAGES) as z:
        cells = restore(z)
    assert len(cells) == study["palette"] and len(rows) == len(study["pages"])
    assert len({s["group"] for s in rows}) == len(rows)
    for i, (row, info) in enumerate(zip(rows, study["pages"], strict=True)):
        assert (
            i == info["index"]
            and set(row) == set(info) | {"question", "passage"}
            and all(row[k] == v for k, v in info.items())
        )
        if (info["panel"] != "current") and not future:
            continue
        pair = []
        for slot, pix, n in zip(
            ("question", "passage"), ("q_pixels", "p_pixels"), info["sizes"], strict=True
        ):
            assert len(row[slot]) == n and all(
                isinstance(x, int) and not isinstance(x, bool) and 0 <= x < len(cells) for x in row[slot]
            )
            val = Folio(tuple(cells[j] for j in row[slot]))
            assert val.fingerprint == info[pix]
            pair.append(val)
        yield info, *pair


def main(pin):
    cg = cpu()
    start = perf_counter()
    if pin != METHOD or any(p.exists() for p in (REPORT, SOURCES, IMAGES, RESPONSE)):
        raise ValueError("check prior reservation and output paths")
    bind = bindings()
    a, b = prior.census.screened(SCREENED)
    src, manifest = prior.requests(PREVIOUS)
    blocked = previous(a, b, src, manifest["cases"])
    keys = prior.separate.KEY
    assert sha(keys) == read(prior.separate.SIGNED)["references"]
    book, inputs, answers, pages, counts = trace(b, read(keys), blocked)
    assert len(b) == sum(c["screened"] for c in counts.values())
    assert len(inputs) == len(pages) == len(answers) == len({v["group"] for v in inputs})
    write(SOURCES, inputs)
    write(RESPONSE, answers)
    book.export(IMAGES)
    cost = receipt(cg, start)
    assert cost["swap_bytes"] == 0 and cost["seconds"] < 5400
    write(
        REPORT,
        dict(
            bindings=bind,
            counts=counts,
            palette=len(book.cells),
            sources=sha(SOURCES),
            ink=sha(IMAGES),
            references=sha(RESPONSE),
            pages=pages,
            cost=cost,
        ),
    )
    print(counts, len(book.cells), sha(REPORT), flush=True)
    assert sum(1 for _ in read_source(sha(REPORT), future=True)) == len(inputs)
    print("every original request decoded", receipt(cg, start), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
