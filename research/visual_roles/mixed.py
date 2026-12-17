"""Prospective mixed-question panel. Source-only placement, scoring metadata separate."""

from collections import Counter
from pathlib import Path
import os
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from research.visual_boundaries import sources as v, drawings as a, grade as previous
from research.inline_reading import sources as s
from research.question_change import paths as d
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, write

RULE = "87d0338cefdb660928b7629377ddc0afebcdab9b5f64e52b929b20f28b379c0e"
PRIOR = "37b9d344c75d6ac2e38f946d094d42a238bfc069559e9a440740ff69c1f99bf3"
STOCK = "e14563517084992ef018f0c0c27be33354e88b6195cc22ee3a2c1a8cbc93e158"
OLD = "ad3f186d7cd339f8f525412803d07d3446c5419ba2292ffcefc3dada1dade4f8"
CODE = Path("research/visual_roles")
PUBLIC = a.PUBLIC.parent / "visual-roles"
HOME = a.LOCAL.parent / "visual-roles"
OUT = PUBLIC / "mixed.json"
INPUTS = HOME / "pages.jsonl.gz"
LABELS = HOME / "poses.jsonl.gz"
PHOTOS = HOME / "pixels.zip"
DIRECTIONS = ("left", "right")
MODES = ("plain", "distractors", "both", "exchange", "left", "left-swap", "right", "right-swap")
ACTIVE = ((), (2, 3), (0, 1, 2, 3), (0, 1, 2, 3), (0, 2, 3), (0, 2, 3), (1, 2, 3), (1, 2, 3))
COLLECT = tuple(zip(MODES, ACTIVE, strict=True))


def bind():
    d.check(PUBLIC / "protocol.md", RULE)
    d.check(previous.OUT, OLD)
    d.check(a.OUT, STOCK)
    d.check(v.OUT, PRIOR)
    return dict(
        rule=RULE,
        previous=OLD,
        illustrations=STOCK,
        articles=PRIOR,
        code={
            str(f): sha(f)
            for f in (
                CODE / "mixed.py",
                "research/inline_reading/sources.py",
                "research/visual_boundaries/sources.py",
                "research/visual_boundaries/drawings.py",
                "research/evidence_geometry/requests.py",
            )
        },
    )


def selection():
    counts, _, feed = v.renew(STOCK)
    raw, available = v.screen(100000)
    seen = {r["id"] for r in v.inputs(PRIOR)}
    assert len(seen) == 128 and available == counts and seen <= {r[0]["id"] for r in raw}
    rows = [r for r in raw if r[0]["id"] not in seen]
    assert len(raw) == len(seen) + len(rows) == len({r[0]["id"] for r in raw})
    return rows, feed, available


def shape(text, spans, focus):
    """Return an order-preserving map of the original text, including surviving whitespace."""
    current = text
    lengths = np.ones(len(text), np.int32)
    used = np.zeros(len(text), bool)
    for k in sorted(focus, key=spans.__getitem__, reverse=True):
        i, j = spans[k]
        assert 0 <= i < j <= len(text) and not used[i:j].any()
        current = current[:i] + v.SLOTS[k] + current[j:]
        lengths[i + 1 : j] = 0
        used[i:j] = True
    starts = np.append(0, np.cumsum(lengths))
    assert starts[-1] == len(current)
    for k, (i, j) in enumerate(spans):
        if k in focus:
            assert current[starts[i]] == v.SLOTS[k]
        else:
            assert current[starts[i] : starts[j]] == text[i:j]
    return current, starts


def layouts(datum, pose, face, tiles):
    text = datum["passage"]
    assert all(k not in text for k in v.SLOTS)
    stored = {}
    for mode, focus in COLLECT:
        printed, starts = shape(text, pose["spans"], focus)
        twin = {"exchange": "both", "left-swap": "left", "right-swap": "right"}.get(mode)
        assignments = list(range(4))
        if twin:
            i, j = focus[:2]
            assignments[i], assignments[j] = j, i
        page = v.Page(face, [tiles[m] for m in assignments], pose["gap"])
        image, places = page.print(printed)
        ink = np.asarray(image).copy()
        expected = []
        where = []
        boxes = []
        for k, (i, j) in enumerate(pose["spans"]):
            u, w = int(starts[i]), int(starts[j])
            if k < 2:
                expected.append([u, w])
            if k not in focus:
                where.append(None)
                continue
            assert w == u + 1
            where.append(u)
            glyph = places[u]
            x, y = glyph.x, glyph.y
            z = tiles[assignments[k]]
            b = ink[y : y + len(z), x : x + len(z)]
            assert np.array_equal(255 - b, z)
            boxes.append([x, y, x + len(z), y + len(z)])
            if k in focus[:2]:
                b.fill(255)
        exterior = s.h(ink.tobytes())
        pose_key = (where, expected, boxes, image.size, exterior)
        if twin:
            assert stored[twin] == pose_key
        stored[mode] = pose_key
        note = dict(address=expected, sites=where, slots=assignments, boxes=boxes, outside=exterior)
        yield mode, image, places, note


def build():
    start = perf_counter()
    root = bounds(8, False)
    locked = bind()
    roster, feed, counts = selection()
    if any(f.exists() for f in (OUT, INPUTS, LABELS, PHOTOS)):
        raise FileExistsError("Preserve existing cases")
    HOME.mkdir(parents=True, exist_ok=True, mode=0o700)
    fonts = s.fonts()
    rows, poses = [], []
    unique = set()
    stamps = set()
    tight = set()
    use = Counter()
    partial = PHOTOS.with_suffix(".part")
    with ZipFile(partial, "x") as images:
        for pose, doc, tiles, _ in v.placed(roster, feed):
            lang = doc["key"][:2]
            sheet = dict(i=pose["i"], id=doc["id"], key=doc["key"], questions=doc["questions"], views={})
            stamps.update(pose["tiles"])
            tight.update(map(s.crop_key, tiles))
            use[f'{lang}/{pose["side"]}/{pose["gap"]}'] += 1
            for face in s.rr.VIEWS:
                views, truth = {}, {}
                for kind, photo, _, note in layouts(doc, pose, fonts[lang, face], tiles):
                    raw = s.png(photo)
                    code = s.h(raw)
                    if code not in unique:
                        unique.add(code)
                        images.writestr(code, raw)
                    views[kind] = code
                    truth[kind] = note
                assert tuple(views) == MODES and len(set(views.values())) == len(MODES)
                sheet["views"][face] = views
                pose["views"][face] = truth
            rows.append(sheet)
            poses.append(pose)
    assert len(rows) == len(roster)
    sizes = Counter(x["key"][:2] for x in rows)
    summary = dict(
        total=len(rows),
        eligible=counts,
        by_book=Counter(r["key"] for r in rows),
        by_language=sizes,
        photos=len(unique),
        layouts=len(rows) * 2 * len(MODES),
        questions=4 * len(rows) * len(MODES),
        distinct_tiles=len(stamps),
        distinct_tight=len(tight),
        design=use,
        earlier_articles=0,
        reused_illustration_pool=True,
        qualified=len(sizes) == 2 and min(sizes.values()) >= 24,
    )
    partial.replace(PHOTOS)
    files = dict(
        examples=save_rows(INPUTS, rows), placements=save_rows(LABELS, poses), photos=sha(PHOTOS)
    )
    assert (
        list(load_rows(INPUTS, files["examples"])) == rows
        and list(load_rows(LABELS, files["placements"])) == poses
    )
    with ZipFile(PHOTOS) as fd:
        assert set(fd.namelist()) == unique and all(s.h(fd.read(k)) == k for k in unique)
    assert bind() == locked
    write(OUT, dict(bindings=locked, files=files, stats=summary, cost=receipt(root, start)))
    print("mixed panel", summary, sha(OUT), flush=True)


def verify(pin):
    info = d.read(OUT, pin)
    assert info["bindings"] == bind() and info["stats"]["qualified"]
    for name, path in (("examples", INPUTS), ("photos", PHOTOS), ("placements", LABELS)):
        d.check(path, info["files"][name])
    return info


def inputs(pin):
    info = verify(pin)
    for i, item in enumerate(load_rows(INPUTS, info["files"]["examples"])):
        assert item["i"] == i
        for face in s.rr.VIEWS:
            for mode in MODES:
                yield i, face, mode, item["views"][face][mode], item["questions"]
    assert i + 1 == info["stats"]["total"]


if __name__ == "__main__":
    os.umask(0o077)
    build()
