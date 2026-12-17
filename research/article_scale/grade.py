"""Assess every physical answer only after all model calls and score reconstruction."""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from math import ceil
import os
import sys

import numpy as np

from research.answer_transfer import verify as coordinates, grade as earlier
from research.one_field import common as c
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.overlap_reading import inputs as p
from . import sources as r, verify, emit as e


OUT = r.PUBLIC / "result.json"
RESULTS = r.HOME / "grades.jsonl.gz"
SEEDS = dict(zip(p.VIEWS, (617301, 617302, 617303), strict=True))
METRICS = ("exact", "spelling", "strict", "both_criteria")
CONTRASTS = tuple(("learned", x) for x in ("first", "raw", "local", "overlap", "zero", "learned_erased"))
NAMES = [m + k for k in ("", "_erased") for m in e.METHODS]
FRESH = "en-newsqa"


def join(pin, check):
    seal = e.frozen(pin)
    audit = read(verify.OUT)
    assert sha(verify.OUT) == check and audit["bindings"] == verify.binding(pin)
    assert audit["counts"]["pages"] == sum(
        v["pages"] + v.get("camera_failures", 0) for v in seal["views"].values()
    )
    assert audit["counts"]["long_decisions"] == len(e.METHODS) * seal["fields"]
    docs, photos, _ = e.inputs(seal["bindings"]["inputs"], pixels=False)
    assert len(docs) == audit["documents"]
    old = read(r.old.OUT)
    assert sha(r.old.OUT) == r.LONG and sha(r.old.Y) == old["targets"]
    fresh = read(r.OUT)
    assert sha(r.REF) == fresh["targets"]
    targets = {}
    wanted = set(q["id"] for q in docs)
    for handle, source in [(r.REF, fresh), (r.old.Y, old)]:
        rows = read(handle)
        assert set(o["id"] for o in rows) == {
            s if isinstance(s, str) else s["id"] for s in source["addresses"]
        }
        for t in rows:
            if t["id"] in wanted:
                assert t["id"] not in targets
                targets[t["id"]] = t
    assert len(targets) == len(docs)
    outcomes = list(load_rows(e.FOLDER / "calls.gz", seal["files"]["calls.gz"]))
    assert len(outcomes) == len(docs) * len(p.VIEWS)
    fields = dict(
        freeze=pin,
        audit=check,
        targets=fresh["targets"],
        transfer=old["targets"],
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


def summarize(items):
    observed = {}
    for v in p.VIEWS:
        rows = [row for row in items if row["view"] == v]
        primary = [r for r in rows if r["key"] == FRESH]
        older = [r for r in rows if r["key"] != FRESH]
        assert len(older) == 128
        diff = np.stack([(array(primary, a) - array(primary, b)).mean(1) for a, b in CONTRASTS], 1)
        idx = np.random.Generator(np.random.PCG64(SEEDS[v])).integers(
            len(primary), size=(10000, len(primary))
        )
        means = np.stack([d[idx].mean(1) for d in diff.T], axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
        paired = {
            a + "-" + b: dict(delta=float(diff[:, i].mean()), interval=[float(lo[i]), float(hi[i])])
            for i, (a, b) in enumerate(CONTRASTS)
        }
        observed[v] = dict(
            primary=count(primary),
            comparisons=paired,
            transfer=count(older),
            transfer_delta=float((array(older, "learned") - array(older, "overlap")).mean()),
            by_source={k: count([i for i in older if i["key"] == k]) for k in r.old.NAMES},
        )
    return observed


def decision(summary):
    def low(v, k):
        return summary[v]["comparisons"]["learned-" + k]["interval"][0]

    checks = dict(
        documents=all(s["primary"]["documents"] >= 128 for s in summary.values()),
        late=all(s["primary"]["late"] >= 32 for s in summary.values()),
        first=all(low(v, "first") > 0 for v in summary),
        erased=all(low(v, "learned_erased") > 0 for v in summary),
        zero=low("glyph", "zero") > 0,
        raw=all(low(v, "raw") >= -0.03 for v in summary),
        overlap=all(low(v, "overlap") >= -0.03 for v in summary),
        transfer=all(s["transfer_delta"] >= -0.03 for s in summary.values()),
    )
    approved = all(checks.values())
    return dict(
        criteria=checks,
        use=approved,
        improvement_over_overlap=approved and all(low(v, "overlap") > 0 for v in summary),
    )


def main(pin, check):
    cg, t = c.setup([OUT, RESULTS], cpu=True)
    bind, docs, photos, targets, outcomes = join(pin, check)
    result = save_rows(RESULTS, assess(docs, photos, targets, outcomes))
    items = list(load_rows(RESULTS, result))
    assert len(items) == len(docs) * 3
    views = summarize(items)
    decision_data = decision(views)
    write(
        OUT,
        dict(
            bindings=bind,
            seeds=SEEDS,
            views=views,
            grades=result,
            decision=decision_data,
            cost=c.cpu_cost(cg, t),
        ),
    )
    print("terminal", decision_data, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
