"""Authenticate original training IDs and compile anonymous pages and address sets."""

from __future__ import annotations

from array import array
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import gzip

import numpy as np
from PIL import Image

from equisymbol.quotation import occurrences
from radial import stream_written_page as native
from radial.stream_atlas import normalize, luminance
from radial.stream_folio import Glyph
from radial.stream_selection_base import lexicon
from research.emit_stream_inline import receipt
from research.stream_legend import write, sha
from research.glyph_law.quotation import data as d

SEED = 8125939
CODE = (
    "research/glyph_law/quotation/data.py",
    "research/glyph_law/quotation/prepare.py",
    "equisymbol/quotation.py",
    "radial/stream_atlas.py",
    "radial/stream_raster.py",
    "radial/stream_actions.py",
    "radial/stream_selection_base.py",
    "radial/stream_folio.py",
    "radial/stream_written_page.py",
    "research/stream_held.py",
)


def bindings():
    return {f: sha(f) for f in CODE}


def recipe():
    return dict(
        protocol=d.PLAN,
        parent=d.PARENT,
        spans=d.DOCS,
        drawings=d.ILLUSTRATIONS,
        exposure=d.CONTROL,
        code=bindings(),
    )


def photo(ink):
    return Glyph.from_image(Image.fromarray(255 - ink))


def assign(n, images, record):
    known = {p for r in record["cases"] for p in r["planes"]}
    raw = {p for r in record["cases"] for p in r["pictures"]}
    used = set()
    result = []
    skipped = Counter()
    for i in np.random.Generator(np.random.PCG64(SEED)).permutation(len(images)):
        ink = images[i]
        g = photo(ink)
        converted = normalize(luminance(g))
        a, b = (sha256(v.tobytes()).hexdigest() for v in (ink, converted))
        if not ink.any() or not converted.any():
            skipped["blank"] += 1
        elif g.digest in raw or a in known or b in known:
            skipped["held"] += 1
        elif a in used or b in used:
            skipped["alias"] += 1
        else:
            used.update([a, b])
            result.append(int(i))
            if len(result) == n:
                break
    if len(result) != n:
        raise ValueError("Too few distinct training images")
    return result, dict(skipped)


class Pool:
    """Identity is by physical image, including dimensions, before measurement."""

    def __init__(self):
        self.marks = d.marked_views()
        self.spelling = lexicon()[1].alphabet.spelling
        self.map = {}
        self.values = []
        self.lookup = {}
        self.fallback = 0

    def glyph(self, key):
        if isinstance(key, str):
            return self.spelling.cell(key).anonymous()
        return photo(self.marks[key])

    def index(self, key):
        if key not in self.map:
            value = self.glyph(key)
            raw = (value.width, value.height, value.rgba)
            if raw in self.lookup:
                raise ValueError("Unexpected physical alias among source pictures")
            at = len(self.values)
            self.lookup[raw] = self.map[key] = at
            self.values.append(value)
            self.fallback += int(isinstance(key, str) and key not in self.spelling.tiles.table)
        return self.map[key]

    def digest(self):
        return sha256(b"".join(bytes.fromhex(g.digest) for g in self.values)).hexdigest()

    def restore(self, keys, expected):
        for i, key in enumerate(keys):
            k = int(key)
            assert self.index(chr(k) if k >= 0 else -k - 1) == i
        assert self.digest() == expected
        return self.values


def positions(question, passage):
    return (
        -native.START,
        -native.USER,
        *question,
        -native.END,
        -native.SOURCE,
        *passage,
        -native.END,
        -native.ASSISTANT,
    )


def pack(lessons, pool):
    ink, addresses, rows = array("i"), [], []
    batches = []
    group = Counter()
    members = Counter()
    distinct = set()
    chars = 0
    for lesson in lessons:
        group[lesson.language + "/" + lesson.layout] += 1
        distinct.update(lesson.ids)
        views = list(lesson.views())
        for qidx, question in enumerate(lesson.questions):
            offset = len(question) + 4
            question = tuple(map(pool.index, question))
            refs = []
            for text, answers in views:
                page = tuple(map(pool.index, text))
                answer = tuple(map(pool.index, answers[qidx]))
                route = [(a + offset, b + offset) for a, b in occurrences(page, answer)]
                assert not any(True for _ in occurrences(question, answer))
                if lesson.layout == "repeat":
                    assert len(route) >= 2
                else:
                    assert len(route) == 1
                query = positions(question, page)
                assert len(query) <= d.PLATE and all(query[i : j + 1] == answer for i, j in route)
                refs.append(len(rows))
                rows.append((len(ink), len(query), len(addresses), len(route)))
                ink.extend(query)
                addresses.extend(route)
                members[len(route)] += 1
                chars += len(answer)
            # The paired training conditions share the examples and the
            # padding even when the pictured reply is substantially shorter.
            for v in refs:
                batches.append((refs[0], v))
    out = dict(
        positions=np.asarray(ink, dtype="<i4"),
        rows=np.asarray(rows, dtype="<i8"),
        targets=np.asarray(addresses, dtype="<i4"),
        aligned=np.asarray(batches, dtype="<i4"),
        dictionary=np.asarray([ord(k) if isinstance(k, str) else -k - 1 for k in pool.map], dtype="<i4"),
    )
    assert len(rows) == len(batches) and out["aligned"][:, 1].tolist() == list(range(len(rows)))
    stats = dict(
        sources=group,
        questions=len(distinct),
        training_decisions_per_pass=len(batches),
        ink_addresses=len(ink),
        alternatives=dict(sorted(members.items())),
        reply_cells=chars,
        all_intervals=len(addresses),
        dictionary=len(pool.values),
        escapes=pool.fallback,
        marks=sum(isinstance(k, int) for k in pool.map),
        longest=int(out["rows"][:, 1].max()),
        pictures_sha256=pool.digest(),
    )
    return out, stats


def validate(pin):
    f = d.checked(d.PREP, pin)
    d.verify()
    if f["bindings"] != recipe() or not f["qualified"]:
        raise ValueError("Material is not authenticated or did not qualify")
    if sha(d.PRIVATE) != f["sources"] or sha(d.MATERIAL) != f["pages"]:
        raise ValueError("Changed private source or compiled page")
    return f


def run():
    start = perf_counter()
    cg = d.src.bounds(8, False)
    if d.PREP.exists():
        raise FileExistsError("Already sealed")
    identity = recipe()
    held = d.verify()
    selection = []
    fit = {}
    for lang in d.TITLES:
        rows = list(d.corpus(lang))
        fit[lang] = dict(
            filtered=len(rows),
            questions=len({x.id for x in rows}),
            articles=len({x.family for x in rows}),
        )
        selection.extend(d.lessons(lang, rows))
    count = Counter((r.language, r.layout) for r in selection)
    enough = all(
        count[lang, layout] >= minimum
        for lang in d.TITLES
        for layout, minimum in (("same", 256), ("separate", 256), ("repeat", 128))
    )
    pool = Pool()
    n = sum(r.layout != "repeat" for r in selection)
    images, skipped = assign(2 * n, pool.marks, held)
    it = iter(images)
    lessons = [replace(r, marks=(next(it), next(it))) if r.layout != "repeat" else r for r in selection]
    assert next(it, None) is None
    compiled, recount = pack(lessons, pool)
    d.HOME.mkdir(exist_ok=True, parents=True)
    with d.PRIVATE.open("wb") as fd, gzip.GzipFile(
        filename="", fileobj=fd, mode="wb", compresslevel=3, mtime=0
    ) as output:
        for row in lessons:
            output.write(d.card(row))
    np.savez(d.MATERIAL, **compiled)
    assert d.read(d.ENROLMENT) == held and identity == recipe()
    cost = receipt(cg, start)
    assert cost["seconds"] < 5400 and not cost["swap_bytes"]
    evidence = dict(
        bindings=identity,
        eligible=fit,
        qualified=enough,
        omitted=skipped,
        **recount,
        sources=sha(d.PRIVATE),
        pages=sha(d.MATERIAL),
        cost=cost,
    )
    write(d.PREP, evidence)
    print(
        sha(d.PREP),
        "qualified",
        enough,
        len(lessons),
        recount["training_decisions_per_pass"],
        flush=True,
    )


if __name__ == "__main__":
    run()
