"""Grade only the released physical answers, with document-cluster intervals.

No text, answers, article-specific fields, or individual votes leave the
private directory. The original admission decision remains unchanged.
"""

from __future__ import annotations
from collections import defaultdict
from itertools import combinations
from time import perf_counter
import sys
import numpy as np

from research import audit_stream_votes as audit
from research.emit_stream_inline import cpu, receipt
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

run = audit.run
ARMS = run.ARMS
CONTRASTS = list(combinations(ARMS, 2))
RESULT = run.data.PUBLIC / "result.json"
DETAIL = run.data.HERE / "grades.jsonl.gz"
HERE = "research/grade_stream_votes.py"
SEED = 834821
REPS = 10000


def marks(predicted, sites):
    start, end = predicted["left"], predicted["right"]
    assert sites and 0 <= start < end and end - start <= 96
    exact = any(start == a and end == b for a, b, _ in sites)
    left = any(start == a for a, _, _ in sites)
    right = any(end == b for _, b, _ in sites)
    included = any(start <= a and end >= b for a, b, _ in sites)
    overlaps = []
    for a, b, _ in sites:
        intersection = max(min(b, end) - max(a, start), 0)
        overlaps.append(intersection / (end - start + b - a - intersection))
    shown = any(k == predicted["picture"] for _, _, k in sites)
    assert not exact or shown
    return dict(
        exact=exact,
        pixel=shown,
        left=left,
        right=right,
        both_missing=not (left or right),
        excess=included and not exact,
        excess_both=included and not (left or right),
        iou=max(overlaps),
        length=end - start,
    )


def observations(rows, labels, strict):
    assert len(labels) * 2 == len(rows)
    for r, u, v in zip(labels, rows[::2], rows[1::2], strict=True):
        assert (u["view"], v["view"]) == ("intact", "erased")
        assert (r["section"], r["index"]) == (u["section"], u["index"]) == (v["section"], v["index"])
        item = dict(r)
        if r["section"] == "baidu":
            item["strict"] = strict[r["index"]]
        for k, w in [("same", u), ("erased", v)]:
            item[k] = {
                a: marks(x, r["sites"]) | dict(address=[x["left"], x["right"]], ink=x["picture"])
                for a, x in w["arms"].items()
            }
        yield item


def resample(values, groups, reps=REPS):
    """Weights per item are equal. Resample groups, preserving unequal group sizes."""
    entries = np.asarray(values, dtype=np.float64)
    if entries.ndim != 2 or not len(entries) or len(groups) != len(entries):
        raise ValueError("Nonempty grouped table required")
    lookup = {}
    ids = np.array([lookup.setdefault(g, len(lookup)) for g in groups])
    n = len(lookup)
    grouped = np.zeros((n, 1 + entries.shape[1]), dtype=np.float64)
    np.add.at(grouped, ids, np.column_stack((np.ones(len(entries)), entries)))
    result = np.empty((reps, entries.shape[1]))
    gen = np.random.Generator(np.random.PCG64(SEED))
    for a in range(0, reps, 128):
        m = min(reps - a, 128)
        draws = gen.integers(n, size=(m, n))
        counts = np.bincount((draws + n * np.arange(m)[:, None]).ravel(), minlength=n * m).reshape(m, n)
        raw = counts @ grouped
        result[a : a + m] = raw[:, 1:] / raw[:, :1]
    return entries.mean(axis=0), np.quantile(result, [0.025, 0.975], axis=0).T


def statistics(groups, measures, reps):
    labels = list(measures)
    data = np.asarray(list(measures.values()), float).T
    center, bounds = resample(data, groups, reps)
    return {
        k: dict(mean=float(p), ci=limits.tolist())
        for k, p, limits in zip(labels, center, bounds, strict=True)
    }


def summaries(rows, reps=REPS):
    if not rows:
        return dict(n=0, documents=0)
    groups = [r["doc"] for r in rows]
    arms = {}
    columns = {}
    for body in ["same", "erased"]:
        for k in ARMS:
            x = [r[body][k] for r in rows]
            y = [int(m["exact"]) for m in x]
            name = k if body == "same" else k + "-erased"
            v = {
                field: sum(int(m[field]) for m in x)
                for field in ["exact", "pixel", "excess", "excess_both", "both_missing", "left", "right"]
            }
            v.update(
                mean_iou=float(np.mean([m["iou"] for m in x])),
                mean_length=float(np.mean([m["length"] for m in x])),
            )
            arms[name] = v
            columns[name] = np.array(y)
    comparisons = {}
    for a, b in [*CONTRASTS, *((k, k + "-erased") for k in ARMS)]:
        name = a + " minus " + b
        diff = columns[a] - columns[b]
        columns[name] = diff
        other = b.split("-")[0]
        kind = "erased" if b.endswith("-erased") else "same"
        pairs = [(r["same"][a], r[kind][other]) for r in rows]
        comparisons[name] = dict(
            gains=int((diff > 0).sum()),
            losses=int((diff < 0).sum()),
            same_ink=sum(u["ink"] == v["ink"] for u, v in pairs),
            same_position=sum(u["address"] == v["address"] for u, v in pairs),
        )
    return dict(
        n=len(rows),
        documents=len(set(groups)),
        counts=arms,
        contrasts=comparisons,
        intervals=statistics(groups, columns, reps),
    )


def parallel(english, chinese, reps=REPS):
    z = {t["identity"]: t for t in chinese}
    assert len(z) == len(chinese) and len(english) == len({t["identity"] for t in english})
    pairs = [(t, z[t["identity"]]) for t in english if t["identity"] in z]
    assert all(x["paragraph"] == y["paragraph"] and x["doc"] == y["doc"] for x, y in pairs)
    groups = [x["doc"] for x, _ in pairs]
    counts = {}
    columns = {}
    for arm in ARMS:
        for mode in ("same", "erased"):
            a, b = np.array([(x[mode][arm]["exact"], y[mode][arm]["exact"]) for x, y in pairs], int).T
            k = arm + ("-erased" if mode == "erased" else "")
            columns[k] = a * b
            columns[k + " en_only"] = a * (1 - b)
            columns[k + " zh_only"] = b * (1 - a)
            counts[k] = dict(
                en=int(a.sum()),
                zh=int(b.sum()),
                both=int((a * b).sum()),
                en_only=int((a > b).sum()),
                zh_only=int((b > a).sum()),
                neither=int(((a + b) == 0).sum()),
            )
    for k, later in CONTRASTS:
        columns[k + " minus " + later] = columns[k] - columns[later]
    return dict(
        n=len(groups),
        articles=len(set(groups)),
        paragraphs=len({tuple(r["paragraph"]) for r, _ in pairs}),
        counts=counts,
        intervals=statistics(groups, columns, reps),
    )


def separated(a, b):
    return a["q"] != b["q"] and all(t <= i or j <= s for s, t, _ in a["sites"] for i, j, _ in b["sites"])


def switches(rows, reps=REPS):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r["paragraph"])].append(r)
    pairs = []
    for group in by.values():
        for a, b in combinations(group, 2):
            assert a["p"] == b["p"]
            if separated(a, b):
                pairs.append((a, b))
                break
    groups = [x["doc"] for x, _ in pairs]
    if not groups:
        return dict(pairs=0)
    columns = {}
    counts = {}
    for arm in ARMS:
        for mode in ("same", "erased"):
            k = arm + ("-erased" if mode == "erased" else "")
            values = [(a[mode][arm], b[mode][arm]) for a, b in pairs]
            both = [a["exact"] and b["exact"] for a, b in values]
            equal = [a["address"] == b["address"] for a, b in values]
            assert not any(i and j for i, j in zip(both, equal, strict=True))
            counts[k] = dict(
                both=sum(both),
                same_address=sum(equal),
                same_ink=sum(a["ink"] == b["ink"] for a, b in values),
            )
            columns[k] = np.array(both, int)
            columns[k + " repeated"] = np.array(equal, int)
    for k, later in CONTRASTS:
        columns[k + " minus " + later] = columns[k] - columns[later]
    return dict(
        pairs=len(groups),
        articles=len(set(groups)),
        counts=counts,
        intervals=statistics(groups, columns, reps),
    )


def assess(grades, reps=REPS):
    du = [x for x in grades if x["section"] == "baidu"]
    assert du[0]["index"] == 0
    eng = [x for x in grades if x["section"] == "en"]
    zh = [x for x in grades if x["section"] == "zh"]
    extra = [x for x in grades if x["section"] == "extra"]
    groups = dict(
        document=du[:1],
        all_paragraphs=du,
        clean=[x for x in du if x["strict"]],
        flagged=[x for x in du if not x["strict"]],
        xquad_en=eng,
        xquad_zh=zh,
        mlqa_en=[x for x in extra if x["language"] == "en"],
        mlqa_zh=[x for x in extra if x["language"] == "zh"],
    )
    assert (len(du), len(eng), len(zh), len(extra)) == (1369, 850, 1180, 903)
    assert len(groups["clean"]) == 290 and {len(groups["mlqa_en"]), len(groups["mlqa_zh"])} == {374, 529}
    panels = {name: summaries(items, reps) for name, items in groups.items()}

    def lower(section, contrast):
        return panels[section]["intervals"]["vote minus " + contrast]["ci"][0]

    checks = {"clean vs " + k: lower("clean", k) > 0 for k in ("teach", "together")}
    checks.update(
        {panel + " retention": lower(panel, "together") > -0.03 for panel in ("mlqa_en", "mlqa_zh")}
    )
    checks.update(
        {panel + " erased": lower(panel, "vote-erased") > 0 for panel in ("clean", "mlqa_en", "mlqa_zh")}
    )
    outcome = dict(
        required_documents=200,
        actual_documents=1,
        qualifies=False,
        paragraph_diagnostics=checks,
        all_diagnostics=all(checks.values()),
        primary="single empty document container",
    )
    return dict(
        views=panels,
        parallel=parallel(eng, zh, reps),
        switches={"en": switches(eng, reps), "zh": switches(zh, reps)},
        outcome=outcome,
    )


def main(freeze, verification):
    cg = cpu()
    start = perf_counter()
    if not verification or sha(audit.REPORT) != verification or RESULT.exists() or DETAIL.exists():
        raise ValueError("Require external verification before scoring")
    check = read(audit.REPORT)
    assert check["freeze"] == freeze and check["screen"] == sha(audit.EXPOSURE)
    assert all(sha(k) == v for k, v in check["code"].items())
    record, rows = run.recorded(freeze)
    h = record["bindings"]
    status = audit.first.released(h["checks"], run.SOURCE, h["archive"])
    labels = list(load_rows(audit.REFS, check["private"]))
    grades = list(observations(rows, labels, status["strict"]))
    doc = assess(grades)
    assert doc["parallel"]["n"] == 850
    assert doc["views"]["mlqa_zh"]["n"] == 529
    details = save_rows(DETAIL, grades)
    code = {k: sha(k) for k in [HERE, audit.HERE, "research/stream_exam_kit.py"]}
    write(
        RESULT,
        dict(
            freeze=freeze,
            verification=verification,
            code=code,
            private=details,
            seed=SEED,
            reps=REPS,
            draws_without_eligible_documents=0,
            cost=receipt(cg, start),
            **doc,
        ),
    )
    print(sha(RESULT), doc["outcome"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
