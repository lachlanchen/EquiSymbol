"""Reconstruct observed list credits from physical readbacks and annotator sets."""

import bisect
from collections import Counter, defaultdict
import math
import sys
import numpy as np
from research.answer_sets import sources, pictures, grade as ref
from . import study as s, seal, grade
from .study import c, old

POLS = ("mode", "parts", "existence", "required")


def canonical(word):
    return "".join(word.casefold().split()).strip(".,!。！？")


def bound(passage, labels):
    raw = ["".join(g.casefold().split()) for g in passage]
    seq = "".join(raw)
    ends = [0]
    for word in raw:
        ends.append(ends[-1] + len(word))

    def possible(t):
        if not t:
            return any(not canonical(g) for g in passage)
        i = -1
        while (i := seq.find(t, i + 1)) >= 0:
            # Shortest complete-character span containing the match.
            start = bisect.bisect_right(ends, i) - 1
            end = bisect.bisect_left(ends, i + len(t))
            if end - start <= 96 and canonical(passage[start:end]) == t:
                return True
        return False

    found = {x for x in set.union(*labels) if possible(x)}
    best = 0.0
    for r in labels:
        k = len(r.intersection(found))
        best = max(best, 1.0 if not r else 2 * k / (len(r) + k))
    return best, len(found)


def assess(items, labels):
    if items is None:
        return 0.0, False
    distinct = {canonical(w) for w in items if w is not None}
    hit = 0.0
    for terms in labels:
        common = sum(q in terms for q in distinct)
        d = len(items) + len(terms)
        hit = max(hit, (common + common) / d if d else 1.0)
    return hit, hit == 1.0


def equal(a, b):
    assert abs(a - b) < 2e-11, (a, b)
    return abs(a - b)


def intervals(data, group, scores, mix, rng):
    # Bootstrap directly with request multiplicities per document.
    labels = {}
    idx = np.array([labels.setdefault(x, len(labels)) for x in group])
    n = len(labels)
    draws = []
    for _ in range(100):
        keys = rng.integers(0, n, (100, n))
        weights = np.array([np.bincount(z, minlength=n) for z in keys])[:, idx]
        draws.append(weights @ scores / weights.sum(1, keepdims=True))
    quant = np.percentile(np.vstack(draws), [2.5, 97.5], axis=0)
    maxdiff = 0.0
    for j, (name, col) in enumerate(mix):
        claim = data[name][col]
        x = scores[:, j]
        maxdiff = max(
            maxdiff,
            equal(float(x.mean()), claim["delta"]),
            equal(quant[0, j], claim["ci"][0]),
            equal(quant[1, j], claim["ci"][1]),
        )
        assert sum(x > 0) == claim["gains"] and sum(x < 0) == claim["losses"]
    return maxdiff


def main(pin):
    t, b = s.begin(
        "check",
        s.R / "check.py",
        s.R / "grade.py",
        s.R / "seal.py",
        c.check(s.path("result"), pin),
    )
    run = s.read("result", pin)
    gate = s.read("seal", run["seal"])
    assert gate["verified"] and run["seed"] == 30270112 and run["draws"] == 10000
    prior = old.read("result", grade.REFERENCE)
    d = old.read("seal", s.STOCK)
    roster = old.read("roster", d["roster"])
    pages = list(old.rows(old.read("pictures", d["pictures"]), pictures.INDEX))
    labels = []
    rows = []
    regions = defaultdict(list)
    metrics = Counter()
    for i, (p, k, r, o) in enumerate(
        zip(
            pages,
            old.rows(roster, sources.REF),
            s.rows(run, grade.LEDGER),
            old.rows(prior, ref.LEDGER),
            strict=True,
        )
    ):
        assert p["id"] == r["id"] == k["id"] == o["id"]
        terms = [{canonical(v) for v in alt} for alt in k["refs"]]
        labels.append(terms)
        lower, upper = min(map(len, terms)), max(map(len, terms))
        best, count = bound(p["passage"], terms)
        z = r["ceiling"]
        assert (z["low"], z["high"], z["f1"], z["accessible"]) == (
            lower,
            upper,
            best,
            count,
        )
        assert r["parts"] == lower and r["multiple"] == (lower >= 2)
        assert (
            r["conditional"] == o["conditional"]
            and r["single"] == o["scores"]["pooled"]["clean"]["single"]
        )
        for tag in ref.populations(o):
            regions[tag].append(i)
        rows.append(r)
    assert len(rows) == 4634
    for (address, page, _), a in zip(
        pictures.pairs(pages), s.rows(gate, seal.OUT), strict=True
    ):
        assert all(a[k] == v for k, v in address.items())
        i = a["ordinal"]
        predicted = rows[i]["views"][a["mode"]]
        for name in POLS:
            v = predicted["scores"][name]
            if a["error"] and a["error"] != "unsupported" and name == "mode":
                assert predicted["limit"]
                continue
            items = coverage = None
            if a["items"] is not None:
                prefix = a["items"][: a["policy"]["sizes"][name]]
                items = [p["text"] for p in prefix]
                coverage = [
                    "".join(page["passage"][j] for j in x["source"]) for x in prefix
                ]
                assert predicted["mean"] == a["policy"]["mean"]
                assert predicted["truth"][name]["f1"] == a["policy"]["f1"][name]
                assert predicted["truth"][name]["exact"] == math.exp(
                    a["policy"]["log_exact"][name]
                )
            assert assess(items, labels[i]) == (v["f1"], v["exact"])
            assert assess(coverage, labels[i]) == (
                v["projected_f1"],
                v["projected_exact"],
            )
            assert (items is None) == v["error"] and (items == []) == v["refused"]
            metrics["scores"] += 1
    maxdiff = 0.0
    assert set(regions) == set(run["reports"])
    for tag, data in run["reports"].items():
        rs = [rows[i] for i in regions[tag]]
        n = len(rs)
        assert n == data["n"] and len({r["group"] for r in rs}) == data["clusters"]
        for view, summary in data["scores"].items():
            for name, v in summary.items():
                vals = [r["views"][view]["scores"][name] for r in rs]
                for col in (
                    "f1",
                    "projected_f1",
                    "exact",
                    "refused",
                    "emitted",
                    "error",
                ):
                    avg = math.fsum(x[col] for x in vals) / (
                        n if col.endswith("f1") else 1
                    )
                    maxdiff = max(maxdiff, equal(avg, v[col]))
                    metrics["aggregates"] += 1
        if data["comparisons"]:
            mix = [
                (name, col) for name in data["comparisons"] for col in ("exact", "f1")
            ]

            def point(x, mode, score):
                if mode in ("conditional", "single"):
                    return x[mode][score]
                if mode in POLS:
                    return x["views"]["clean"]["scores"][mode][score]
                return x["views"][mode]["scores"]["parts"][score]

            scores = np.asarray(
                [
                    [
                        float(point(x, "parts", c))
                        - float(point(x, name.split("-", 1)[1], c))
                        for name, c in mix
                    ]
                    for x in rs
                ]
            )
            maxdiff = max(
                maxdiff,
                intervals(
                    data["comparisons"],
                    [x["group"] for x in rs],
                    scores,
                    mix,
                    np.random.default_rng(30270112),
                ),
            )
            metrics["intervals"] += len(mix)
    assert run["decision"]["qualified"] == all(run["decision"]["checks"].values())
    s.finish(
        "check",
        t,
        b,
        verified=True,
        result=pin,
        counts=dict(metrics),
        largest_difference=maxdiff,
        decision=run["decision"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
