"""Audit returned pixels and test joint localization on both swap directions."""

from __future__ import annotations
from collections import defaultdict, Counter
from itertools import product
from contextlib import ExitStack
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from radial.ilm.tokens import lexicon
from radial.stream_folio import Glyph, Folio
from research.emit_stream_inline import receipt
from research.glyph_law.inputs import bounds
from research.grade_stream_glance import picture
from research.question_change.paths import save
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha
from research.visual_evidence.grade import Marks
from research.visual_reading.replay import decoder
from . import emit as e, sources as s

OUT = s.PUBLIC / "result.json"
LEDGER = s.LOCAL / "decoded.jsonl.gz"
SEEDS = {"en": 20270103, "zh": 20270104}


def tight(c):
    rect = s.box(c)
    if rect is None:
        return c[:0, :0]
    x, y, u, v = rect
    return c[y:v, x:u]


def candidates(pic, at, boxes):
    """Return every single camera index that can return the full mark with no other ink."""
    x, y, z, t = s.box(at.ink)
    mask = (
        (boxes[:, 0] <= at.x + x)
        & (boxes[:, 1] <= at.y + y)
        & (boxes[:, 2] >= at.x + z)
        & (boxes[:, 3] >= at.y + t)
    )
    intended = at.ink[y:t, x:z]
    return [
        int(i)
        for i in np.flatnonzero(mask)
        if np.array_equal(tight(255 - np.asarray(pic.crop(boxes[i].tolist()))), intended)
    ]


def blobs(archive, seen):
    def get(k):
        raw = archive.read(k)
        assert s.h(raw) == k
        seen.add(k)
        return picture(raw)

    return get


def covers(raw, box, at):
    """Check the trimmed delivered RGBA, absolute coordinates, and every nonzero target pixel."""
    assert raw.width == box[2] - box[0] and raw.height == box[3] - box[1]
    ink = 255 - raw.pixels()[:, :, 0]
    extent = s.box(ink)
    if extent is None:
        return False
    x, y, r, b = extent
    delta = s.box(at.ink)
    return (box[0] + x, box[1] + y) == (at.x + delta[0], at.y + delta[1]) and np.array_equal(
        ink[y:b, x:r], tight(at.ink)
    )


def score(act, marks, photo, boxes, expected, available, read_folio, site):
    if act.get("failure"):
        return dict(failed=True, located=False, exact=False)
    start, end = act["start"], act["stop"]
    assert 0 <= start < end <= len(boxes) and 0 <= act["probability"] <= 1
    rectangles = boxes[start:end]
    raw = read_folio(act["evidence"])
    working = read_folio(act["working"])
    assert raw == Folio(tuple(Glyph.from_image(photo.crop(box)) for box in rectangles))
    assert len(raw) == len(working) == end - start
    names = decoder(working.cells)
    assert names.text == act["spelling"] and list(names.holes) == act["holes"]
    covered = marks.covered(rectangles)
    located = bool(covered) and any(r == covered for r in expected)
    exact = False
    if site is not None:
        exact = len(raw) == 1 and covers(raw.cells[0], rectangles[0], marks.layout[site])
        assert exact == (len(raw) == 1 and start in available)
    return dict(
        failed=False,
        located=located,
        exact=exact,
        changed=working != raw,
        transcribed=names.text is not None,
        length=len(raw),
    )


def actual(pages, docs, poses, refs, labels, faces):
    counts = Counter()
    originals = s.drawings(counts)
    for source, place, (d, spans) in zip(docs, poses, refs, strict=True):
        i = source["i"]
        key = d["key"]
        assert source["id"] == place["id"] == d["id"] and source["questions"] == d["questions"]
        assert place["i"] == i and source["key"] == key and place["spans"] == spans
        book, tiles = next(originals)
        assert book == place["book"] and [s.h(x.tobytes()) for x in tiles] == place["tiles"]
        for face in s.rr.VIEWS:
            for mode, (image, locations), meta in s.sheets(d, spans, faces[key[:2], face], tiles):
                address = source["views"][face][mode]
                raw = pages.read(address)
                assert (
                    raw == s.png(image)
                    and s.h(raw) == address
                    and place["views"][face].get(mode) == meta
                )
                gold = labels[d["id"]]["targets"]
                yield source, face, mode, address, image, Marks(locations, image.size), meta, gold


def replay(release):
    return compare_archives(release["arms"], {arm: e.REPLIES / arm for arm in e.ARMS})


def compare_archives(arm_data, paths):
    assert set(arm_data) == set(paths) and len(paths) > 0
    info = read(s.OUT)
    assert sha(s.rr.Y) == read(s.rr.OUT)["targets"] and sha(s.Y) == info["placements"]
    labels = {d["id"]: d for d in read(s.rr.Y)}
    docs = list(s.inputs(e.SOURCE))
    positions = load_rows(s.Y, info["placements"])
    refs = s.enroll()[0][: len(docs)]
    faces = s.fonts()
    names = lexicon()
    streams = {}
    reads = {}
    sets = {}
    archive = {}
    alphabets = {}
    with ExitStack() as stack:
        pages = stack.enter_context(ZipFile(s.PICS))
        for arm, path in paths.items():
            streams[arm] = iter(
                load_rows(path / "cases.jsonl.gz", arm_data[arm]["files"]["cases.jsonl.gz"])
            )
            sets[arm] = set()
            archive[arm] = stack.enter_context(ZipFile(path / "answers.zip"))
            alphabets[arm] = read(path / "vocabulary.json")
            reads[arm] = blobs(archive[arm], sets[arm])
        for source, face, mode, address, image, marks, meta, gold in actual(
            pages, docs, positions, refs, labels, faces
        ):
            first = None
            for arm in paths:
                y = next(streams[arm])
                i = source["i"]
                assert (y["i"], y["face"], y["mode"], y["page"]) == (i, face, mode, address)
                camera = y["camera"]
                boxes = camera["boxes"] if camera else []
                coords = np.asarray(boxes, np.int32).reshape((-1, 4))
                if camera is not None:
                    if first is not None:
                        assert boxes == first
                    first = boxes
                for q, (ask, trace) in enumerate(zip(source["questions"], y["queries"], strict=True)):
                    assert s.h(ask.encode()) == trace["question"]
                    site = meta["indices"][q] if meta else None
                    expected = (
                        [set(range(a, b)) & marks.visible for a, b in gold[q]]
                        if meta is None
                        else [{site}]
                    )
                    legal = []
                    spelled = []
                    if site is not None:
                        legal = candidates(image, marks.layout[site], coords)
                        for j in legal:
                            index = camera["choices"][j]
                            text = (
                                alphabets[arm][index]
                                if index >= 0
                                else names.known(Glyph.from_image(image.crop(boxes[j])))
                            )
                            if text is not None:
                                spelled.append(j)
                    routes = {}
                    for route in e.ROUTES:
                        reply = trace if trace.get("failure") else trace["answers"][route]
                        routes[route] = score(
                            reply, marks, image, boxes, expected, legal, reads[arm], site
                        )
                    yield dict(
                        i=i,
                        language=source["key"][:2],
                        collection=source["key"],
                        arm=arm,
                        face=face,
                        mode=mode,
                        q=q,
                        possible=bool(legal),
                        transcribed=bool(spelled),
                        **routes,
                    )
        for k in paths:
            assert next(streams[k], None) is None and set(archive[k].namelist()) == sets[k]


def row_counts(moved, plain, route):
    yes = [r[route] for r in moved if r[route]["exact"]]
    return dict(
        intact_total=len(plain),
        intact_location=sum(r[route]["located"] for r in plain),
        marked=len(moved),
        location=sum(r[route]["located"] for r in moved),
        exact=len(yes),
        different_working=sum(z["changed"] for z in yes),
        transcribed=sum(z["transcribed"] for z in yes),
        technical_misses=sum(r[route]["failed"] for r in [*plain, *moved]),
    )


def panel(rows, seed):
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"], r["i"]].append(r)
    ids = sorted(set(r["i"] for r in rows))
    n = len(ids)
    matrix = {}
    totals = {}
    for arm in e.ARMS:
        part = [r for r in rows if r["arm"] == arm]
        plain = [r for r in part if r["mode"] == "plain"]
        moved = [r for r in part if r["mode"] != "plain"]
        assert len(moved) == 4 * n and len(plain) == 2 * n
        data = dict(
            supported=sum(r["possible"] for r in moved), transcribed=sum(r["transcribed"] for r in moved)
        )
        vectors = defaultdict(list)
        for i in ids:
            marked = [z for z in groups[arm, i] if z["mode"] != "plain"]
            assert {(z["q"], z["mode"]) for z in marked} == set(product((0, 1), s.MODES[1:]))
            vectors["possible"].append(all(z["possible"] for z in marked))
            for path in e.ROUTES:
                vectors[path].append(all(z[path]["exact"] for z in marked))
                vectors[path + "_location"].append(all(z[path]["located"] for z in marked))
                assert not vectors[path][-1] or vectors["possible"][-1]
        data["possible_four"] = sum(vectors["possible"])
        for path in e.ROUTES:
            matrix[arm, path] = np.array(vectors[path], int)
            data[path] = dict(
                **row_counts(moved, plain, path),
                joint=sum(vectors[path]),
                located_four=sum(vectors[path + "_location"]),
            )
        totals[arm] = data
    if not ids:
        return dict(paragraphs=0, models=totals, strong=False, predictive=False)
    indices = np.random.Generator(np.random.PCG64(seed)).integers(0, n, (10000, n))

    def compare(a, b):
        diff = matrix[a] - matrix[b]
        ci = np.quantile(diff[indices].mean(axis=1), [0.025, 0.975])
        return dict(
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            rate=float(diff.mean()),
            interval=ci.tolist(),
        )

    blind = {k: compare((k, "asked"), (k, "erased")) for k in e.ARMS}
    predictive = {k: compare(("forecast", "asked"), (k, "asked")) for k in ("posterior", "shifted")}
    return dict(
        paragraphs=n,
        models=totals,
        asked_minus_erased=blind,
        forecast_minus=predictive,
        strong=totals["bound"]["asked"]["joint"] * 2 > n and blind["bound"]["interval"][0] > 0,
        predictive=all(v["interval"][0] > 0 for v in predictive.values()),
    )


def reduce_rows(rows):
    results = {}
    for lang, seed in SEEDS.items():
        by_view = {}
        for f in s.rr.VIEWS:
            by_view[f] = panel([r for r in rows if (r["language"], r["face"]) == (lang, f)], seed)
        results[lang] = by_view
    all_panels = [z for g in results.values() for z in g.values()]
    decision = {
        k: all(a["paragraphs"] >= 32 and a[k] for a in all_panels) for k in ("strong", "predictive")
    }
    return dict(conditions=results, decision=decision)


def main(pin):
    t = perf_counter()
    root = bounds(8, False)
    doc = e.validate(pin)
    assert not OUT.exists() and not LEDGER.exists()
    rows = list(replay(doc))
    assert len(rows) == sum(read(s.OUT)["by_language"].values()) * 12 * len(e.ARMS)
    scores = reduce_rows(rows)
    save_rows(LEDGER, rows)
    bindings = dict(
        verification=sha(__file__),
        inputs=e.SOURCE,
        freeze=pin,
        areas=sha("research/visual_evidence/grade.py"),
        decoding=sha("research/visual_reading/replay.py"),
        image=sha("research/grade_stream_glance.py"),
    )
    save(OUT, dict(bindings=bindings, ledger=sha(LEDGER), **scores, cost=receipt(root, t)))
    print(scores["decision"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
