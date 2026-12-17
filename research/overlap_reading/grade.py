"""Assess every physical answer only after all model calls and score reconstruction."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import ceil
import os
import sys
from time import perf_counter

import numpy as np

from research.answer_transfer import verify as coordinates, grade as earlier
from research.emit_stream_inline import cpu, receipt
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from . import inputs as p, select as r, verify, emit as e, exposure


OUT = r.PUBLIC / "result.json"
RESULTS = r.PRIVATE / "grades.jsonl.gz"
SEEDS = dict(zip(p.VIEWS, (617261, 617262, 617263), strict=True))
METRICS = ("exact", "spelling", "strict", "both_criteria")
CONTRASTS = (
    ("overlap", "raw"),
    ("overlap", "local"),
    ("overlap", "first"),
    ("overlap", "overlap_erased"),
    ("raw", "first"),
    ("raw", "raw_erased"),
    ("raw", "local"),
)
NAMES = [m + k for k in ("", "_erased") for m in e.METHODS]


def join(pin, check):
    seal = e.frozen(pin)
    audit = read(verify.OUT)
    assert sha(verify.OUT) == check and audit["bindings"] == verify.binding(pin)
    assert audit["counts"]["pages"] == sum(
        v["pages"] + v.get("camera_failures", 0) for v in seal["views"].values()
    )
    assert audit["counts"]["long_decisions"] == 4 * seal["fields"]
    inputs = seal["bindings"]["inputs"]
    source = read(p.OUT)["bindings"]
    assert sha(p.OUT) == inputs and source["passages"] == sha(r.OUT)
    docs, photos, _ = p.inputs(inputs, pixels=False)
    ysha = read(r.OUT)["targets"]
    if sha(r.Y) != ysha:
        raise ValueError("Wrong reference addresses")
    targets = {a["id"]: a for a in read(r.Y)}
    assert set(targets) == set(read(r.OUT)["addresses"])
    outcomes = list(load_rows(e.FOLDER / "calls.gz", seal["files"]["calls.gz"]))
    assert len(outcomes) == len(docs) * len(p.VIEWS)
    fields = dict(
        freeze=pin,
        audit=check,
        targets=ysha,
        code=sha(__file__),
        coordinates=sha(coordinates.__file__),
        grade=sha(earlier.__file__),
    )
    return fields, docs, photos, targets, outcomes


def address(name, question):
    arm, _, kind = name.partition("_")
    return question["conditions"][kind or "question"]["answers"][arm]


def grade_view(doc, photo, y, row, fonts):
    k = row["view"]
    assert y["key"] == doc["key"] == row["key"] and doc["id"] == y["id"] == row["id"]
    assert photo[k] == row["input"]
    text = doc["passage"]
    image = k != "glyph"
    failed = row["failure"] is not None
    visible = {i for i, s in enumerate(text) if not s.isspace()}
    n = row["scan"]["n"] if not failed else 0
    if image:
        picture, layout = fonts[k].print(text)
        assert sha256(r.basis.old.encode(picture, "clean")).hexdigest() == photo[k]
        assert visible == {i for i, v in enumerate(layout) if v.visible}
        boxes = row["scan"]["boxes"] if n else []
        lookup = coordinates.ink_index(picture.size, layout)
    else:
        assert n == len(text)

    @lru_cache(maxsize=None)
    def locate(i, j):
        if not image:
            return list(range(i, j))
        sites = coordinates.crop_coverage(picture.size, layout, boxes[i:j])
        if j - i <= 96:
            assert lookup(boxes[i:j]) == sites
        return sites

    items = []
    for slot, spans in enumerate(y["targets"]):
        assert spans and all(0 <= a < b <= len(text) and b - a <= 96 for a, b in spans)
        spellings = {"".join(text[a:b].split()) for a, b in spans}
        width = 960 - photo["lengths"][slot]
        after = None
        if not failed:
            first = n if n <= width else (n - 192) // ceil((n - 192) / (width - 192)) + 192
            covered = visible.intersection(locate(0, first))
            if covered:
                after = all(min(visible.intersection(range(a, b))) > max(covered) for a, b in spans)
        scores = {}
        for name in NAMES:
            h = address(name, row["queries"][slot]) if not failed else None
            sites = locate(h["left"], h["right"]) if h else []
            exact, strict = earlier.score(
                dict(failed=failed, sites=sites, view="image" if image else k), spans, visible
            )
            display = h["spelling"] if h else None
            spelling = display is not None and "".join(display.split()) in spellings
            scores[name] = dict(
                exact=bool(exact),
                strict=bool(strict),
                spelling=spelling,
                both_criteria=bool(exact and spelling),
                positions=sites,
            )
        items.append(dict(slot=slot, late=after, scores=scores))
    return dict(id=doc["id"], key=doc["key"], view=k, marks=n, failed=failed, questions=items)


def assess(docs, photos, targets, outcomes):
    fonts = {v: r.basis.printer("en", v) for v in r.basis.VIEWS}
    it = iter(outcomes)
    for i, (doc, photo) in enumerate(zip(docs, photos, strict=True), 1):
        for k in p.VIEWS:
            row = next(it)
            assert row["view"] == k
            yield grade_view(doc, photo, targets[doc["id"]], row, fonts)
        if i % 16 == 0:
            print("graded", i, flush=True)
    assert next(it, None) is None


def array(group, name, metric="exact"):
    return np.array([[int(q["scores"][name][metric]) for q in d["questions"]] for d in group])


def count(group):
    if not group:
        return dict(documents=0)
    first = np.array([[q["late"] is True for q in d["questions"]] for d in group])
    late_unknown = sum(q["late"] is None for d in group for q in d["questions"])
    scores = {}
    for name in NAMES:
        y = array(group, name)
        scores[name] = dict(
            **{m: int(array(group, name, m).sum()) for m in METRICS},
            both=int(y.prod(1).sum()),
            beyond_first=int(y[first].sum()),
        )
    gains = {}
    for a, b in CONTRASTS:
        diff = array(group, a) - array(group, b)
        gains[a + "-" + b] = dict(gains=int((diff > 0).sum()), losses=int((diff < 0).sum()))
    return dict(
        documents=len(group),
        questions=2 * len(group),
        late=int(first.sum()),
        late_unknown=late_unknown,
        failed=sum(d["failed"] for d in group),
        methods=scores,
        changes=gains,
    )


def summarize(items, eligible):
    answer = {}
    for v in p.VIEWS:
        groups = {k: [d for d in items if d["key"] == k and d["view"] == v] for k in r.NAMES}
        counts = {k: count(group) for k, group in groups.items()}
        assert eligible == [k for k in r.NAMES if len(groups[k]) >= r.MIN[k]]
        if not eligible:
            answer[v] = dict(counts=counts, comparisons={})
            continue
        scores = []
        draws = []
        rng = np.random.Generator(np.random.PCG64(SEEDS[v]))
        for key in eligible:
            group = groups[key]
            d = np.stack([(array(group, a) - array(group, b)).mean(1) for a, b in CONTRASTS], -1)
            sample = rng.integers(len(group), size=(10000, len(group)))
            draws.append(d[sample].mean(1))
            scores.append(d.mean(0))
        ci = np.quantile(np.mean(draws, axis=0), [0.025, 0.975], axis=0)
        answer[v] = dict(
            counts=counts,
            comparisons={
                a + "-" + b: dict(mean=float(np.mean(scores, axis=0)[j]), interval=ci[:, j].tolist())
                for j, (a, b) in enumerate(CONTRASTS)
            },
        )
    return answer


def decision(metrics, qualified):
    def wins(a, b):
        return qualified and all(
            m["comparisons"][a + "-" + b]["interval"][0] > 0 for m in metrics.values()
        )

    evidence = wins("overlap", "raw") and wins("overlap", "local")
    select = evidence and wins("overlap", "first") and wins("overlap", "overlap_erased")
    raw = wins("raw", "first") and wins("raw", "raw_erased")
    return dict(
        improved_projection=evidence,
        overlap=select,
        raw=raw,
        use="overlap" if select else ("raw" if raw else None),
    )


def main(pin, check):
    started = perf_counter()
    cg = cpu()
    if OUT.exists() or RESULTS.exists():
        raise ValueError("Keep earlier grades")
    b, docs, photos, targets, rows = join(pin, check)
    digest = save_rows(RESULTS, assess(docs, photos, targets, rows))
    score = list(load_rows(RESULTS, digest))
    selection = read(exposure.PUBLIC)
    measures = summarize(score, selection["eligible"])
    verdict = decision(measures, selection["qualified"])
    cost = receipt(cg, started)
    assert not cost["swap_bytes"] and cost["seconds"] < 5400
    write(
        OUT,
        dict(
            bindings=b,
            grades=digest,
            views=measures,
            decision=verdict,
            seeds=SEEDS,
            collections=selection["eligible"],
            cost=cost,
        ),
    )
    print("terminal", verdict, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
