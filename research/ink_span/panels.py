"""Regenerate the exact old sheet from its source-only roster.

Identify the two previously selected prompts by the intact hash. Do not
choose among new questions or pass any reference field to an inference run.
"""

from collections import defaultdict
import json
import itertools
import zipfile
from io import BytesIO
from PIL import Image
from radial.stream_folio import png
from research.whole_passage import study as base
from research.novel_pages import study as novels, reserve
from research.unseen_exams import study as exams
from equisymbol.visual_dialogue import ink
from . import study as s
from .study import c

VIEWS = ("normal", "no_question", "no_passage")
SIZES = {"novels": 182, "exams": 93}
PHOTOS = s.SOURCE / "photographs.zip"
ORDER = s.SOURCE / "pages.jsonl.gz"
DATA = s.BIPAR / "data.json"
EXAM = s.EXAMS / "reservation.json"


def clean_object(o):
    return {
        k: v
        for k, v in o.items()
        if k not in ("answers", "answer_start", "is_impossible", "plausible_answers")
    }


def reconstruct(meta):
    scans = defaultdict(dict)
    codes = {}
    for item in c.consume(base.BOOK, meta["files"][base.BOOK.name]):
        i = item["index"]
        k = (item["question"], item["layout"], item["mode"])
        assert item["article"] == i + 192 and k not in scans[i]
        assert codes.setdefault(i, item["id"]) == item["id"]
        scans[i][k] = item["source"]
    assert len(scans) == len(set(codes.values())) == 182
    pages = json.loads(
        c.check(novels.TRIAL, novels.SOURCE).read_bytes(), object_hook=clean_object
    )["data"]
    raw = defaultdict(list)
    for book in pages:
        for row in book["paragraphs"]:
            raw[reserve.rank(row["context"])].append(row)
    for i in range(len(scans)):
        pair = []
        pool = raw[codes[i]]
        assert len(pool) == 1
        p = pool[0]["context"]
        for j in (0, 1):
            matches = []
            for query in pool[0]["qas"]:
                assert "answers" not in query
                text = query["question"]
                try:
                    plane = reserve.printed(p, text, s.STYLES[0], "normal")
                except ValueError:
                    continue
                if ink.visual_hash(plane) == scans[i][j, s.STYLES[0], "normal"]:
                    matches.append(text)
            assert len(set(matches)) == 1
            pair.append(matches[0])
        assert len(set(pair)) == 2
        yield dict(i=i, id=codes[i], passage=p, queries=pair), scans[i]


def school(meta):
    for i, page in enumerate(c.consume(exams.PAGES, meta["files"][exams.PAGES.name])):
        assert i == page["index"] and len(page["prompts"]) == 2
        scans = {
            (j, f, m): p["hashes"][f][m][0]
            for j, p in enumerate(page["prompts"])
            for f in s.STYLES
            for m in VIEWS
        }
        yield (
            dict(
                i=i,
                id=page["id"],
                passage=page["passage"],
                queries=[q["question"] for q in page["prompts"]],
            ),
            scans,
        )


def views(page):
    return itertools.product((0, 1), s.STYLES, VIEWS)


def picture(page, j, face, view):
    source = reserve.printed(page["passage"], page["queries"][j], face, view)
    assert ink.visual_hash(source) == page["hashes"][j][face][view]
    return source


def main():
    t, b = s.begin(
        "panels",
        s.R / "panels.py",
        DATA,
        EXAM,
        novels.TRIAL,
        "research/novel_pages/study.py",
        "research/novel_pages/reserve.py",
        "research/whole_passage/study.py",
        "research/unseen_exams/study.py",
        "research/twin_print/draw.py",
        "equisymbol/visual_dialogue/ink.py",
    )
    b.update(s.fonts())
    s.SOURCE.mkdir(mode=0o700)
    rows = []
    digests = []
    checks = defaultdict(int)
    written = set()
    archive = zipfile.ZipFile(PHOTOS, "x")
    for name, gen in (
        ("novels", reconstruct(c.read(DATA, s.COURSE))),
        ("exams", school(c.read(EXAM, s.C3))),
    ):
        for r, known in gen:
            hashes = [{f: {} for f in s.STYLES} for j in (0, 1)]
            for j, face, view in views(r):
                page = reserve.printed(r["passage"], r["queries"][j], face, view)
                key = ink.visual_hash(page)
                if (j, face, view) in known:
                    assert key == known[j, face, view]
                    checks[name + "_bound"] += 1
                else:
                    assert name == "novels" and view != "normal" and r["i"] >= 64
                    checks[name + "_new_erasure"] += 1
                if key not in written:
                    archive.writestr(zipfile.ZipInfo(key + ".png"), png(page))
                    written.add(key)
                hashes[j][face][view] = key
            checks[name] += 1
            digests.append(dict(corpus=name, i=r["i"], id=r["id"], hashes=hashes))
            rows.append(r | digests[-1])
    assert len(rows) == len({r["id"] for r in rows}) == 275
    assert all(checks[k] == v for k, v in SIZES.items())
    archive.close()
    with zipfile.ZipFile(PHOTOS) as images:
        assert set(images.namelist()) == {k + ".png" for k in written}
        assert images.testzip() is None
    outputs = c.rows(ORDER, rows)
    assert list(c.consume(ORDER, outputs)) == rows
    public = c.rows(s.A / "sheets.jsonl.gz", digests)
    print("complete panel", dict(checks), flush=True)
    s.publish(
        "panels",
        t,
        b,
        archive=c.sha(PHOTOS),
        distinct=len(written),
        counts=dict(checks),
        record=outputs,
        pictures=public,
        documents=len(rows),
        primary_images=4 * len(rows),
    )


def sources(d):
    rows = list(c.consume(ORDER, d["record"]))
    public = list(c.consume(s.A / "sheets.jsonl.gz", d["pictures"]))
    assert len(rows) == len(public) == d["documents"] == 275
    for r, p in zip(rows, public, strict=True):
        assert {k: r[k] for k in p} == p
    return rows


def sheets(d):
    return list(c.consume(s.A / "sheets.jsonl.gz", d["pictures"]))


def photo(zipper, identity):
    with Image.open(BytesIO(zipper.read(identity + ".png"))) as im:
        assert im.width == 1024 and im.height <= 2560 and im.mode == "RGB"
        frame = im.copy()
    assert ink.visual_hash(frame) == identity
    return frame


if __name__ == "__main__":
    main()
