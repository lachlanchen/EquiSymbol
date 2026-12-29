"""A separate count directly from the original frozen field decisions."""

from collections import defaultdict
from functools import lru_cache
from time import perf_counter
import gzip
import json
import sys
import numpy as np
from equisymbol.form_ink import TYPE
from research.glyph_law.inputs import bounds
from research.emit_stream_inline import receipt
from research.question_change import paths as check
from . import course as c, data as d, emit, restore, train

ARMS = ("marginal", "right", "empty", "single", "key")
BASE = ("marginal", "right", "empty", "single")
METRICS = ("hit", "iou", "coverage", "center")


def overlap(placed, ref):
    if placed is None:
        return dict(hit=0, iou=0.0, center=0, coverage=0.0)
    x, y, w, h = placed
    a, b, r, s = ref
    width = max(0, min(r, w) - max(x, a))
    height = max(0, min(s, h) - max(y, b))
    area = (r - a) * (s - b)
    cut = width * height
    union = area + (w - x) * (h - y) - cut
    assert area > 0 and union >= area and 0 <= cut <= area
    return dict(
        hit=int(cut * 2 >= union),
        iou=cut / union,
        coverage=cut / area,
        center=int(x <= (a + r) / 2 < w and y <= (b + s) / 2 < h),
    )


def compare(src, gold, pred):
    assert src["id"] == gold["id"] == pred["id"] and src["source"] == pred["source"]
    rows = pred["replies"]
    labels = gold["references"]
    n = len(labels)
    assert n == len(src["queries"]) and len(rows) == 2 * n + 1
    candidates = pred["proposals"]

    def pos(idx):
        return None if idx is None else candidates[idx]

    valid = [r for r in candidates if r[0] < r[2] and r[1] < r[3]]
    for j, (query, t) in enumerate(zip(src["queries"], labels, strict=True)):
        key = t["label"]
        end = t["box"]
        kh = int(any(overlap(r, key)["hit"] for r in valid))
        vh = int(any(overlap(r, end)["hit"] for r in valid))
        for k, face in enumerate(TYPE):
            answer = rows[n * k + j]
            donor = query["partner_" + face]
            assert answer["request"] == query["pictures"][face]
            assert answer["position"] == pos(answer["address"])
            addresses = [
                answer["address"],
                answer["right"],
                rows[-1]["address"],
                answer["single"],
            ]
            decisions = {
                name: overlap(pos(idx), end)
                for name, idx in zip(BASE, addresses, strict=True)
            }
            decisions["key"] = overlap(pos(answer["key"]), key)
            exchange = (
                donor is not None and overlap(labels[donor]["box"], end)["iou"] < 0.1
            )
            if exchange:
                r = rows[n * k + donor]
                assert r["request"] != answer["request"]
                decisions["exchange"] = overlap(pos(r["address"]), end)
            yield dict(
                id=src["id"],
                field=j,
                language=src["lang"],
                face=face,
                grades=decisions,
                key_available=kh,
                answer_available=vh,
                both_available=kh * vh,
                novel=not t["seen"],
                complex=not t["right"],
                different=gold["different"],
                exchange=exchange,
            )


def checked_value(stage, measure, numeric, bootstrap):
    np.testing.assert_allclose(stage["scores"][measure], numeric, atol=1e-12, rtol=0)
    if bootstrap is not None:
        bounds = np.quantile(bootstrap, [0.025, 0.975], method="linear")
        np.testing.assert_allclose(
            stage["intervals"][measure], bounds, rtol=0, atol=1e-12
        )
        return float(np.max(np.abs(np.asarray(stage["intervals"][measure]) - bounds)))
    return 0.0


def entry(row, names):
    binary = {a: row["grades"][a]["hit"] for a in names}
    z = {a + "_" + m: row["grades"][a][m] for a in names for m in METRICS}
    for a in ("key_available", "answer_available", "both_available"):
        z[a] = row[a]
    for a in names:
        if a not in ("marginal", "key"):
            z["over_" + a] = binary["marginal"] - binary[a]
    z["quoted"] = int(binary["marginal"] and z["marginal_coverage"] >= 0.95)
    return z


@lru_cache(maxsize=96)
def samples(ordinal, n):
    return np.random.default_rng(617332 + ordinal).integers(n, size=(10_000, n))


def verify_group(source, report, exchange):
    names = ARMS + (("exchange",) if exchange else ())
    pooled = []
    quoted = {}
    intervals = 0
    maximum = 0
    for i, lang in enumerate(d.ALL):
        rows = [
            row
            for row in source
            if row["language"] == lang and (not exchange or row["exchange"])
        ]
        receipt = report["languages"][lang]
        if not rows:
            assert receipt is None
            continue
        per_page = defaultdict(list)
        for r in rows:
            v = entry(r, names)
            per_page[r["id"]].append(list(v.values()))
        n = len(per_page)
        assert receipt["queries"] == len(rows) and receipt["pages"] == n
        assert receipt["raw"] == {
            a: sum(row["grades"][a]["hit"] for row in rows) for a in names
        }
        values = np.array([np.mean(rows, axis=0) for rows in per_page.values()])
        means = {}
        draws = {}
        for j, k in enumerate(v):
            means[k] = float(values[:, j].mean())
            if k in ("marginal_hit", "quoted") or k.startswith("over_"):
                draws[k] = values[samples(i, n), j].mean(axis=1)
            if k != "quoted":
                maximum = max(
                    maximum, checked_value(receipt, k, means[k], draws.get(k))
                )
        quoted[lang] = dict(
            requests=len(rows),
            overlap=receipt["raw"]["marginal"],
            quoted=sum(entry(r, names)["quoted"] for r in rows),
            page_mean=means["quoted"],
        )
        intervals += len(draws) - 1
        if lang in d.LANGUAGES:
            pooled.append((means, draws))
    metrics = None
    if len(pooled) == 7:
        target = report["equal"]
        for k in means:
            sample = (
                np.stack([x[1][k] for x in pooled]).mean(axis=0) if k in draws else None
            )
            avg = np.mean([x[0][k] for x in pooled])
            if k == "quoted":
                metrics = dict(
                    average=float(avg),
                    interval=np.percentile(sample, [2.5, 97.5]).tolist(),
                )
            else:
                maximum = max(maximum, checked_value(target, k, avg, sample))
                intervals += int(sample is not None)
    else:
        assert report["equal"] is None
    return dict(maximum=maximum, intervals=intervals, languages=quoted, seven=metrics)


def confirm(rows, result):
    valid = []
    summary = {}
    one = []
    checked = 0
    drift = 0
    for f in TYPE:
        data = [r for r in rows if r["face"] == f]
        report = result["prints"][f]
        tests = []
        for group in ("all", "novel", "complex", "different"):
            subset = [r for r in data if group == "all" or r[group]]
            table = report["groups"][group]
            for swap, label in enumerate(("full", "exchanges")):
                view = table[label]
                stats = verify_group(subset, view, swap)
                checked += stats["intervals"]
                drift = max(drift, stats["maximum"])
                entry = view["equal"]
                if group != "different":
                    goal = "over_exchange" if swap else "over_right"
                    tests.append(entry is not None and entry["intervals"][goal][0] > 0)
                if group == "all" and not swap:
                    summary[f] = stats
                    tests.extend(
                        (
                            entry["scores"]["marginal_hit"] >= 0.5,
                            entry["intervals"]["over_empty"][0] > 0,
                            min(
                                view["languages"][k]["scores"]["marginal_hit"]
                                for k in d.LANGUAGES
                            )
                            >= 0.35,
                        )
                    )
                    one.append(entry["intervals"]["over_single"][0] > 0)
        assert (
            len(tests) == 9
            and all(tests) == report["passes"]
            and one[-1] == report["over_single"]
        )
        valid.append(all(tests))
    assert all(valid) == result["useful"] and all(one) == result["aggregation"]
    return dict(
        quoted=summary,
        intervals=checked,
        max_interval_error=drift,
        useful=all(valid),
        aggregation=all(one),
        observations=len(rows),
    )


def main(pin):
    t = perf_counter()
    root = bounds(8, False)
    check.check(d.HERE / "application.md", restore.APP)
    spec = check.read(train.log("result"), pin)
    freeze, sources = emit.authentic(spec["freeze"])
    locations = d.open_rows(c.MATERIAL, d.LABELS)
    records = train.DIR / "grades.jsonl.gz"
    check.check(records, spec["grades"])
    actual = []
    with gzip.open(emit.LOG, "rt") as stream:
        for a, b, cost in zip(sources, locations, stream, strict=True):
            actual.extend(compare(a, b, json.loads(cost)))
    with gzip.open(records, "rt") as grades:
        assert all(
            x == json.loads(line) for x, line in zip(actual, grades, strict=True)
        )
    assert len(actual) == 9520 and len(actual) + 400 == freeze["invocations"]
    result = confirm(actual, spec)
    check.save(
        train.log("recount"),
        dict(
            result=pin,
            producer=d.sha(__file__),
            application=restore.APP,
            **result,
            cost=receipt(root, t),
        ),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
