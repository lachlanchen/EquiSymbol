"""Reconstruct original ink before scoring. Publish only collection-level results."""

from collections import Counter
from itertools import product
from math import isfinite
import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from radial.stream_folio import Folio, Glyph
from research.answer_transfer import verify, sources, grade as before
from research.grade_stream_glance import picture
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import emit, train, geometry

OUT = train.PUBLIC / "result.json"
LEDGER = train.PRIVATE / "grades.gz"
EARLIER = ("predict", "pages")
ARMS = (*emit.VIEWS, *EARLIER)
RULES = "371e3f7376b037c34b984bec448e1365dd48237483f2f9ada264dc297df9954d"
CODE = sorted(
    set(
        [
            *verify.FILES,
            "research/answer_transfer/grade.py",
            "research/visual_anchors/geometry.py",
            "research/visual_anchors/grade.py",
        ]
    )
)


def authenticate(pin, previous):
    if not __debug__ or sha(before.OUTPUT) != previous or sha(train.PUBLIC / "geometry.md") != RULES:
        raise ValueError("Need original page results and physical criterion")
    doc, cases = emit.closed(pin)
    full = read(before.OUTPUT)
    assert full["answers"] == doc["bindings"]["earlier"] and full["source"] == emit.large.COHORT
    assert full["code"] == sha("research/answer_transfer/grade.py")
    _, co = verify.verified(full["answers"], full["geometry"])
    _, raw = emit.large.closed(full["answers"])
    inputs = sources.inputs(emit.large.COHORT)
    g = load_rows(before.PRIVATE, full["grades"])
    assert sha(sources.Y) == read(sources.OUT)["targets"]
    expected = read(sources.Y)
    assert len(cases) == len(co) == len(raw) == len(inputs) == len(expected) == 256
    return doc, zip(cases, inputs, expected, g, co, raw, strict=True)


def hash_cells(cells):
    # Match the public document fingerprint even if a camera over-segmented a page.
    from hashlib import sha256

    h = sha256(b"folio/1")
    for cell in cells:
        h.update(bytes.fromhex(cell.digest))
    return h.hexdigest()


def if_possible(boxes, size, layout, nq, answers):
    """Find a physical witness independently of model confidence."""
    visible = {j for j, p in enumerate(layout) if p.visible}
    witness = []
    fields = None
    if 0 < len(boxes) <= 960 - min(nq):
        fields = geometry.arrivals(layout, boxes)
    for n, spans in zip(nq, answers, strict=True):
        match = None
        if fields is not None and n + len(boxes) <= 960:
            match = geometry.reachable(fields, visible, spans)
            if match is not None:
                i, j, a, b = match
                coverage = verify.crop_coverage(size, layout, boxes[i:j])
                assert visible.intersection(coverage) == visible.intersection(range(a, b))
        witness.append(match)
    return fields, witness


def verify_links(rec, questions, pixels, typed, layout, centers):
    source = rec["link"]
    assignment = rec["assignment"]
    assert len(pixels) == len(centers) == len(assignment) == len(rec["confidence"])
    assert rec["match_ns"] > 0 and rec["count"] == sum(a is not None for a in assignment)
    q = questions[source].cells if source is not None else ()
    stats = Counter()
    working = []
    for g, index, confidence, site in zip(pixels, assignment, rec["confidence"], centers, strict=True):
        assert isfinite(confidence) and 0 <= confidence <= 1
        if index is None:
            working.append(g)
            assert confidence <= 0.5
            continue
        assert 0 <= index < len(q) and confidence > 0.5
        working.append(q[index])
        stats["links"] += 1
        if site < 0:
            stats["indeterminate"] += 1
        else:
            kind = "mark" if layout[site].visible else "gap"
            stats[kind] += 1
            stats[kind + "_right"] += int(typed.cells[site] == q[index])
    assert hash_cells(working) == rec["working"]
    return working, dict(stats)


def assess(press, answers, pictures, seen, bundle):
    page, data, target, previous, co, old = bundle
    assert previous == before.join(co, target, data)
    assert all(page[k] == data[k] == previous[k] == old[k] for k in ("key", "id"))
    typed, qs, image, layout = press.item(data)
    assert typed.fingerprint == old["typed"]
    assert [q.fingerprint for q in qs] == old["questions"] == page["questions"]
    assert old["raster"] == page["raster"] and emit.large.png(image) == verify.verified_bytes(
        pictures, page["raster"]
    )
    visible = set(co["visible"])
    fields = {}
    attainable = {}
    lengths = [len(q) for q in qs]
    for k, x in (("full", old), ("small", page)):
        rects = x["image"].get("boxes", [])
        assert bool(rects) != bool(x["image"]["error"]) and len(rects) == x["image"]["visible"]
        arr, witness = if_possible(rects, image.size, layout, lengths, target["targets"])
        fields[k] = arr
        attainable[k] = witness
    boxes = page["image"].get("boxes", [])
    pixels = [Glyph.from_image(image.crop(box)) for box in boxes]
    if pixels:
        assert hash_cells(pixels) == page["image"]["original"]
    centers = geometry.sole_center(layout, boxes) if len(boxes) <= 960 else []
    lookup = verify.ink_index(image.size, layout)
    links = {a: Counter() for a in emit.VIEWS}
    scores = {a: [] for a in ARMS}
    for r, (j, arm) in zip(page["records"], product(range(2), emit.VIEWS), strict=True):
        link = emit.pick(j, arm)
        assert (r["slot"], r["arm"], r["link"]) == (j, arm, link)
        if pixels:
            working, counts = verify_links(r, qs, pixels, typed, layout, centers or [-1] * len(boxes))
            links[arm].update(counts)
        a = r["result"]
        error = "camera" if not pixels else "width" if len(boxes) + len(qs[j]) > 960 else None
        assert error == a.get("error")
        row = dict(slot=j, failed=error, view="image")
        if not error:
            i, h = a["left"], a["right"]
            assert (
                0 <= i < h <= len(boxes) and h - i <= 96 and a["ns"] > 0 and 0 <= a["score"] <= 1.00001
            )
            raw = Folio(tuple(pixels[i:h]))
            assert (
                raw.fingerprint == a["observed"]
                and Folio(tuple(working[i:h])).fingerprint == a["visible"]
            )
            assert raw == picture(verify.verified_bytes(answers, a["rgba"]))
            seen.add(a["rgba"])
            sites = lookup(boxes[i:h])
            assert sites == verify.crop_coverage(image.size, layout, boxes[i:h])
            row.update(left=i, right=h, sites=sites)
        row["exact"], row["strict"] = before.score(row, target["targets"][j], visible)
        scores[arm].append(row)
    for r in previous["rows"]:
        if r["model"] in EARLIER and r["view"] == "image" and r["question"] == "aligned":
            scores[r["model"]].append(r)
    for arm, results in scores.items():
        which = "full" if arm in EARLIER else "small"
        assert [r["slot"] for r in results] == [0, 1]
        for r in results:
            if not r["failed"]:
                visible_sites = visible.intersection(r["sites"])
                computed = set(np.flatnonzero(fields[which][r["left"]] <= r["right"]))
                assert computed == visible_sites
            assert not r["exact"] or attainable[which][r["slot"]] is not None
    return dict(
        id=data["id"],
        key=data["key"],
        scores=scores,
        reachable=attainable,
        links=links,
        small=len(boxes),
        full=old["image"]["visible"],
        printed=len(layout),
    )


def summary(rows, reps=10000):
    panels = {}
    means = []
    intervals = []
    for i, key in enumerate(sources.COLLECTIONS):
        data = [r for r in rows if r["key"] == key]
        assert len(data) == 64
        draws = before.draws(len(data), before.SEED + i, reps)
        y = {
            arm: np.asarray([[int(a["exact"]) for a in r["scores"][arm]] for r in data]) for arm in ARMS
        }
        possible = {
            k: np.asarray([[int(w is not None) for w in r["reachable"][k]] for r in data])
            for k in ("small", "full")
        }
        tests = {}
        arms = {}
        samples = {}
        for arm in ARMS:
            sample = y[arm].mean(1)[draws].mean(1)
            samples[arm] = sample
            diff = y["linked"] - y[arm]
            if arm != "linked":
                tests["linked-" + arm] = dict(
                    delta=float(diff.mean()),
                    wins=int((diff > 0).sum()),
                    losses=int((diff < 0).sum()),
                    interval=before.interval(samples["linked"] - sample),
                )
            reach = possible["full" if arm in EARLIER else "small"]
            assert (reach >= y[arm]).all()
            actual = [a for r in data for a in r["scores"][arm]]
            arms[arm] = dict(
                n=len(actual),
                exact=int(y[arm].sum()),
                both=int(y[arm].prod(1).sum()),
                fraction=float(y[arm].mean()),
                interval=before.interval(sample),
                all_cells=sum(a["strict"] for a in actual),
                failed=dict(Counter(a["failed"] for a in actual if a["failed"])),
                reachable=int(reach.sum()),
                unreachable=int((1 - reach).sum()),
                wrong_on_reachable=int((reach - y[arm]).sum()),
            )
        result = {
            arm: dict(sum((Counter(x["links"][arm]) for x in data), Counter())) for arm in emit.VIEWS
        }
        panels[key] = dict(
            pages=len(data),
            arms=arms,
            contrasts=tests,
            links=result,
            positions={k: sum(d[k] for d in data) for k in ("small", "full", "printed")},
        )
        means.append(np.array([y[arm].mean() for arm in ARMS]))
        intervals.append(np.stack([samples[arm] for arm in ARMS]))
    pooled = np.mean(intervals, axis=0)
    macro = np.mean(means, axis=0)
    contrasts = {
        "linked-" + k: dict(
            delta=float(macro[0] - macro[i]), interval=before.interval(pooled[0] - pooled[i])
        )
        for i, k in enumerate(ARMS)
        if i
    }
    checks = {k: contrasts["linked-" + k]["interval"][0] > 0 for k in ("raw", "erased", "swapped")}
    cost = train.answers.COUNT + train.net.PARAMETERS
    full = before.emit.time.grade.BASE + 247220
    assert cost == 404954 and full == 40813398
    parity = all(v["contrasts"]["linked-pages"]["interval"][0] >= -0.03 for v in panels.values())
    return dict(
        collections=panels,
        macro=dict(zip(ARMS, macro.tolist(), strict=True)),
        macro_contrasts=contrasts,
        question_tests=checks,
        useful_links=all(checks.values()),
        parameters=dict(small=cost, full=full, ratio=full / cost),
        comparable=parity,
        smaller_100x=bool(parity and full >= 100 * cost),
    )


def main(pin, previous):
    t = perf_counter()
    c = cpu()
    if OUT.exists() or LEDGER.exists():
        raise FileExistsError(OUT)
    code = {k: sha(k) for k in CODE}
    manifest, groups = authenticate(pin, previous)
    seen = set()
    rows = []
    press = emit.large.Press()
    with ZipFile(emit.STORE / "answers.zip") as answers, ZipFile(
        emit.large.STORE / "pages.zip"
    ) as pictures:
        for i, group in enumerate(groups, 1):
            rows.append(assess(press, answers, pictures, seen, group))
            if not i % 32:
                print("checked", i, flush=True)
        assert (
            set(answers.namelist()) == seen
            and len(seen) == len(answers.namelist()) == manifest["distinct"]
        )
    results = summary(rows)
    assert len(rows) * 8 == manifest["returns"]
    h = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, h)) == rows and code == {k: sha(k) for k in CODE}
    write(
        OUT,
        dict(
            **results,
            answers=pin,
            previous=previous,
            geometry=RULES,
            rows=h,
            seed=before.SEED,
            draws=10000,
            code=code,
            cost=receipt(c, t),
        ),
    )
    print(sha(OUT), results["macro"], results["smaller_100x"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
