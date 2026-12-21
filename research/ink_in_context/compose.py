"""Compose only from published cohorts. Keep placement records out of model inputs."""

from __future__ import annotations
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZipInfo
from itertools import cycle
import sys

import numpy as np
from PIL import Image
from research.follow_ink import sources as old
from research.reading_confirmation import reserve as initial
from research import stream_kana_material as kana
from . import press
from .study import (
    E,
    R,
    CACHE,
    LANGS,
    c,
    base,
    admission,
    original,
    rank,
    publish,
    pins,
    receive,
)

TWO = c.HOME / "inline-reading"
DEST = CACHE / "course"
STYLES = ("sans", "serif")
SIDE = 24


def ink(b):
    with Image.open(BytesIO(b)) as im:
        assert im.mode == "L"
        return 255 - np.asarray(im)


def get(z, key, old=False):
    b = z.read(key if old else key + ".png")
    assert c.digest(b) == key
    return b


def put(z, image):
    b = press.png(image)
    key = c.digest(b)
    assert key + ".png" not in z.NameToInfo
    z.writestr(ZipInfo(key + ".png"), b)
    return key


def course(src, field):
    return list(c.consume(base.W / (field + ".jsonl.gz"), src["private"][field]))


def hide(pages, asks, doc, questions):
    pages.add(base.norm(doc))
    asks.update(map(base.norm, questions))


def point(img, box):
    x, y, r, b = box
    z = img[y:b, x:r]
    assert z.size > 0 and z.shape == (b - y, r - x)
    a, d, j, k = press.tight(z)
    return dict(rect=(x + a, y + d, x + j, y + k), key=press.signature(z))


def earlier(pages, requests, shapes):
    lock = original("inline-reading/sources")
    earlier_pin = c.read(c.BASE / "reading-confirmation/sources.json")
    c.check(
        c.BASE / "reading-confirmation/sources.json",
        "0d355be4fb1de43132ba1b929b3d9ec0bc5ab9e5b74eb3f0d838669d6489c759",
    )
    raw = c.read(initial.X, earlier_pin["inputs"])
    index = {r["id"]: r for r in raw}
    assert len(index) == len(raw) == 288
    xs = c.consume(TWO / "inputs.jsonl.gz", lock["prompts"])
    ys = c.consume(TWO / "placements.jsonl.gz", lock["placements"])
    cases = []
    targets = []
    with ZipFile(c.check(TWO / "pixels.zip", lock["pixels"])) as z:
        for n, (row, reference) in enumerate(zip(xs, ys, strict=True)):
            assert row["id"] == reference["id"] and n == reference["i"] == row["i"]
            item = index[row["id"]]
            questions = row["questions"]
            assert item["questions"] == questions and item["key"] == row["key"]
            hide(pages, requests, item["passage"], questions)
            for style in STYLES:
                pics = row["views"][style]
                plain = get(z, pics["plain"], True)
                assert len(plain) > 0
                d = dict(
                    source="two",
                    key=row["id"],
                    lang=row["key"][:2],
                    style=style,
                    asks=questions,
                    views=pics,
                    collection=row["key"],
                )
                labels = {}
                for mode in ("first", "second"):
                    plan = reference["views"][style][mode]
                    a = ink(get(z, pics[mode], True))
                    locs = [point(a, b) for b in plan["rectangles"]]
                    for t, b in zip(plan["tiles"], plan["rectangles"], strict=True):
                        assert (
                            c.digest(press.chip(a, b).tobytes())
                            == reference["tiles"][t]
                        )
                    labels[mode] = locs
                    shapes.update(o["key"] for o in locs)
                verify_swap(labels)
                cases.append(d)
                targets.append(labels)
    assert len(cases) == 256 and len(shapes) == 256
    return cases, targets


def verify_swap(ref):
    a, b = ref["first"], ref["second"]
    left = [x["key"] for x in a]
    right = [x["key"] for x in b]
    assert len(left) == len(set(left)) and right == [left[1], left[0], *left[2:]]


def components():
    # Link translated articles by original question IDs, before eligibility.
    owners = {}
    parent = {}

    def root(key):
        while key != parent[key]:
            key = parent[key]
        return key

    with ZipFile(old.files()[2]) as z:
        for lang in LANGS:
            for article in old.mlqa(z, lang):
                # Legacy source rows retain the normalized title digest only.
                k = rank(lang, c.digest(base.norm(article["title"])))
                parent.setdefault(k, k)
                for paragraph in article["paragraphs"]:
                    for v in paragraph["qas"]:
                        q = v["id"]
                        ref = owners.setdefault(q, k)
                        a, b = root(ref), root(k)
                        if a != b:
                            parent[max(a, b)] = min(a, b)
    return {k: root(k) for k in parent}


def hands(exclude):
    bank = original("interleaved/kana")
    path = kana.LOCAL / kana.FILES["imgs"][0]
    x = kana.array(c.check(path, bank["files"]["imgs"]["sha256"]).read_bytes())
    assert x.shape == (38547, 28, 28) and x.dtype == np.uint8
    for i in sorted(range(len(x)), key=lambda j: rank("K", j)):
        a = press.stroke(x[i], SIDE)
        if a is None:
            continue
        h = press.signature(a)
        if h not in exclude:
            exclude.add(h)
            yield i, a


def further(src, pages, asks, forbidden, z):
    origins = course(src, "panel")
    labels = course(src, "references")
    assert len(origins) == len(labels) == 338
    groups = components()
    pool = hands(forbidden)
    counts = Counter()
    unique = set()
    cases = []
    targets = []
    for doc, ref in zip(origins, labels, strict=True):
        k = doc["key"]
        assert ref["key"] == k
        lang = doc["lang"]
        i = rank(lang, doc["title"])
        spans = press.sites(doc, ref["sites"], 4)
        if spans is None:
            counts[lang + "_no_four"] += 1
            continue
        assert i not in unique
        unique.add(i)
        a = groups[i]
        questions = [q["ask"] for q in doc["questions"]]
        hide(pages, asks, doc["page"], questions)
        sources = [next(pool) for _ in range(4)]
        order = sorted(range(4), key=lambda j: rank(k, "glyph", j))
        images = {}
        truth = {}
        intact, _ = press.compose(doc, [], [], False)
        images["plain"] = put(z, intact)
        outside = []
        for mode in ("first", "second"):
            if mode == "second":
                order[0], order[1] = order[1], order[0]
            tiles = [sources[j][1] for j in order]
            changed, boxes = press.compose(doc, spans, tiles, False)
            v = 255 - np.asarray(changed)
            truth[mode] = [
                point(v, r) | dict(original=sources[j][0])
                for j, r in zip(order, boxes, strict=True)
            ]
            for r in boxes:
                press.chip(v, r).fill(0)
            outside.append(c.digest(v.tobytes()))
            images[mode] = put(z, changed)
        assert outside[0] == outside[1]
        verify_swap(truth)
        targets.append(truth)
        cases.append(
            dict(
                source="four",
                key=k,
                article=a,
                lang=lang,
                style="upright",
                asks=questions,
                views=images,
                collection="MLQA",
            )
        )
        counts[lang] += 1
    return cases, targets, dict(counts)


def cursive():
    h = original("handwriting/inputs")
    with np.load(
        c.check(c.HOME / "handwriting/practice.npz", h["bank"]), allow_pickle=False
    ) as a:
        x = a["train"]
        y = a["labels"]
    assert x.shape == (36367, 48, 48) and x.dtype == np.uint8
    assert c.digest(x.tobytes()) == h["train"]
    indices = np.flatnonzero(y >= h["partition"])
    assert len(x) - len(indices) == h["rehearsal_rows"]
    return x, cycle(sorted(indices.tolist(), key=lambda i: rank("ink", i)))


def practice(source, pages, asks, forbidden, z):
    count = Counter()
    train = course(source, "training")
    assert len(train) == 3472
    cells, stream = cursive()
    used = set()
    for i, row in enumerate(train):
        questions = row["questions"]
        k = row["key"]
        if base.norm(row["page"]) in pages or any(
            base.norm(q["ask"]) in asks for q in questions
        ):
            count["held_overlap"] += 1
            continue
        total = 2 + (int(rank(k, "count")[:8], 16) % 3)
        spans = press.sites(row, [q["sites"] for q in questions], total)
        if spans is None:
            count["no_span"] += 1
            continue
        picked = []
        source_positions = []
        for j in range(total):
            length = 18 + int(rank(k, "size", j)[:8], 16) % 12
            for _ in range(len(cells)):
                slot = next(stream)
                paper = press.stroke(cells[slot], length)
                if paper is None:
                    count["empty"] += 1
                    continue
                h = press.signature(paper)
                if h in forbidden or h in used:
                    count["ink_overlap"] += 1
                    continue
                picked.append(paper)
                used.add(h)
                source_positions.append(slot)
                break
            else:
                raise ValueError("Cursive supply insufficient")
        photo, box = press.compose(row, spans, picked, True)
        picture = put(z, photo)
        raw = 255 - np.asarray(photo)
        locs = [point(raw, r) for r in box]
        idx = sorted(range(total), key=lambda t: spans[t])
        assert all(b["key"] not in forbidden for b in locs)
        course_entry = dict(
            key=k,
            ordinal=i,
            lang=row["lang"],
            asks=[q["ask"] for q in questions],
            ids=[q["id"] for q in questions],
            image=picture,
            spans=[spans[j] for j in idx],
            locations=[locs[j] for j in idx],
            positions=[source_positions[j] for j in idx],
            answers=[idx.index(0), idx.index(1)],
        )
        count[row["lang"]] += 1
        count[str(total) + "_signs"] += 1
        yield course_entry, count


def main(expected):
    start = admission("sources")
    c.check(E / "protocol.md", expected)
    if DEST.exists():
        raise FileExistsError(DEST)
    src = original("follow-ink/sources")
    assert old.atlas() == src["fonts"] and src["originals"] == old.FILES
    pages, asks, forbidden = set(), set(), set()
    previous, labels = earlier(pages, asks, forbidden)
    print("earlier", len(previous), len(pages), len(asks), len(forbidden), flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as scratch:
        d = Path(scratch) / "edition"
        d.mkdir()
        with ZipFile(d / "four.zip", "x") as test:
            extra, truth, summary = further(src, pages, asks, forbidden, test)
        print("additional", summary, len(pages), len(asks), len(forbidden), flush=True)
        groups = defaultdict(Counter)
        for r in extra:
            groups[r["article"]][r["lang"]] += 1
        with ZipFile(d / "course.zip", "x") as z:
            rows = []
            for item, n in practice(src, pages, asks, forbidden, z):
                rows.append(item)
                if len(rows) % 500 == 0:
                    print("training", len(rows), flush=True)
        assert len(rows) == n["en"] + n["zh"] and min(n["en"], n["zh"]) >= 1000
        private = {}
        for name, records in (
            ("teaching", rows),
            ("questions", previous + extra),
            ("reference", labels + truth),
        ):
            private[name] = c.rows(d / (name + ".jsonl.gz"), records)
        archive = {f: c.sha(d / f) for f in ("course.zip", "four.zip")}
        given = []
        for rec in previous + extra:
            given.append(
                dict(
                    lang=rec["lang"],
                    source=rec["source"],
                    collection=rec["collection"],
                    style=rec["style"],
                    key=c.digest(rec["key"]),
                    article=rec.get("article"),
                    images=rec["views"],
                    ask=[c.digest(s) for s in rec["asks"]],
                )
            )
        assert len({y["image"] for y in rows}) == len(rows)
        d.rename(DEST)
    public = c.rows(E / "cases.jsonl.gz", given)
    publish(
        "sources",
        dict(
            histories=pins(),
            two=len(previous),
            four=summary,
            eligible=all(summary.get(lang, 0) >= 40 for lang in LANGS),
            n=len(given),
            cases=public,
            private=private,
            archives=archive,
            training=dict(n),
            education=len(rows),
            by_article=len(groups),
            same_article_across_languages=sum(len(g) > 1 for g in groups.values()),
            excluded=dict(pages=len(pages), requests=len(asks), shapes=len(forbidden)),
        ),
        start,
        E / "printing.md",
        R / "compose.py",
        R / "press.py",
        "research/follow_ink/paper.py",
        "research/follow_ink/sources.py",
        "research/stream_kana_material.py",
        "research/visual_dialogue/common.py",
    )


def serving(source, which):
    if which not in ("teaching", "questions"):
        raise ValueError("Only inputs")
    folder = receive("sources", source)
    return list(c.consume(DEST / (which + ".jsonl.gz"), folder["private"][which]))


def archive(source, which):
    if which not in ("course.zip", "four.zip", "two"):
        raise ValueError("Unknown images")
    src = receive("sources", source)
    if which == "two":
        return ZipFile(
            c.check(TWO / "pixels.zip", original("inline-reading/sources")["pixels"])
        )
    return ZipFile(c.check(DEST / which, src["archives"][which]))


if __name__ == "__main__":
    main(*sys.argv[1:])
