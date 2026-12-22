"""Independent pixel geometry, grading, photograph resampling and CPU clocks."""

from __future__ import annotations
from collections import Counter
from math import fsum
import sys

import numpy as np
from research.bilingual_evidence import recount as old, study as est, metrics
from . import emit, score, timing, study as s
from .study import c


def ceiling(boxes, truth):
    # The two shape areas must be within a factor of two. The intersection of
    # their x and y projections gives an independent upper bound on overlap.
    poly = list(map(int, truth))
    a, b = poly[::2], poly[1::2]
    size2 = old.area(old.hull(list(zip(a, b, strict=True))))
    left, t, r, v = boxes.astype(np.int64).T
    scale = (r - left) * (v - t)
    u = (scale <= size2) & (scale * 4 >= size2)
    dx = np.maximum(0, np.minimum(r, max(a)) - np.maximum(left, min(a)))
    dy = np.maximum(0, np.minimum(v, max(b)) - np.maximum(t, min(b)))
    mask = u & (4 * dx * dy >= size2) & (2 * dx * dy >= scale)
    edge = False
    for xy in np.unique(boxes[mask], axis=0):
        rect = tuple(map(int, xy))
        value, _ = old.physical(poly, rect)
        if value * 2 == 1:
            if metrics.overlap(rect, poly)[0] >= 0.5:
                return True, True
            edge = True
        elif value * 2 > 1:
            return True, True
    return False, edge


def checks(group, table, seed):
    proof = old.effects(group, table, "surface", seed)
    assert sum(r["available"] for r in group) == table["proposals"]
    assert (
        sum(r["available"] and r["grade"]["combined_top"]["strict"] for r in group)
        == table["proposals_with_spelling"]
    )
    for k in emit.BASE:
        top = k + "_top"
        same = k + "_same"
        slots = {}
        for r in group:
            m, p, v = [r["arms"][name] for name in (k, top, same)]
            a, x, y = [x["box"] for x in (m, p, v)]
            if x == y:
                tag = "same" if a == x else "beyond_peak"
            elif a == y:
                tag = "identical_only"
            elif a == x:
                tag = "restored_peak"
            else:
                tag = "beyond_both"
            good = r["grade"]["combined"]["strict"]
            now = r["grade"][k]["hit"]
            before = r["grade"][top]["hit"]
            slots.setdefault(tag, Counter()).update(
                n=1,
                gains=int(now and not before),
                losses=int(before and not now),
                wrong_spelling_gains=int(not good and now and not before),
                wrong_spelling_losses=int(not good and before and not now),
                wrong_spelling_hits=int(not good and now),
            )
        assert {k: dict(v) for k, v in slots.items()} == table["transitions"][k]
    for k in emit.FIELDS:
        qc = table["posterior"][k]
        items = [r["supports"][k] for r in group]
        assert qc["tied_actions"] == sum(m["ties"] > 1 for m in items)
        assert qc["zero_mass_winner"] == sum(not m["winner_weight"] for m in items)
        symbols = {
            "peak_probability": "peak_weight",
            "peak_support": "peak",
            "winner_support": "winner",
        }
        if k in emit.BASE:
            symbols["identical_support"] = "literal"
        for tag, address in symbols.items():
            avg = fsum(z[address] / z["total"] for z in items) / len(items)
            assert abs(qc["mean_" + tag] - avg) < 1e-12
        assert (
            abs(qc["mean_winner_support"] - qc["mean_peak_support"] - qc["mean_regret"])
            < 1e-12
        )
    return proof


def timing_check(ref, batch):
    panel = list(c.consume(s.W / "timing.jsonl.gz", ref["observed"]))
    assert len(panel) == 64 and ref["rounds"] == 5
    selected = set()
    for lang in ("en", "zh"):
        pics = {}
        for r in batch:
            if r["language"] == lang:
                pics.setdefault(r["rgb"], r["ordinal"])
        selected.update(list(pics.values())[:32])
    assert sorted(selected) == [row["ordinal"] for row in panel]
    for row in panel:
        base = batch[row["ordinal"]]
        assert all(row[k] == base[k] for k in ("rgb", "language", "sites"))
        n = base["sites"]
        assert (
            row["fast"] == base["arms"]["question"]["tests"]
            and row["full"] == n * (n - 1) // 2
        )
    for tag, seed in timing.SEEDS.items():
        subset = ref["subsets"][tag]
        timings = [row for row in panel if tag == "all" or row["language"] == tag]
        clocks = np.array([row["ns"] for row in timings])
        assert subset["cases"] == len(timings)
        adj = {}
        mean = (clocks[:, :, 0] - clocks[:, :, 1]).sum(axis=1) / 5
        for r, delta in zip(timings, mean, strict=True):
            adj.setdefault(r["rgb"], []).append(delta)
        values = np.array([[sum(x), len(x)] for x in adj.values()])
        sample = np.random.default_rng(seed).integers(len(adj), size=(10000, len(adj)))
        y, n = values[sample].sum(axis=1).T
        limits = np.quantile(y / n, [0.025, 0.975])
        np.testing.assert_allclose(
            limits, [subset["low"], subset["high"]], atol=1e-4, rtol=0
        )
        assert abs(float(mean.mean()) - subset["mean_saving_ns"]) < 1e-4
        d, f = np.median(clocks.sum(axis=0), axis=0)
        assert (d, f, d / f) == (
            subset["full_median_ns"],
            subset["fast_median_ns"],
            subset["ratio"],
        )
        assert subset["tests"] == {
            k: sum(r[k] for r in timings) for k in ("full", "fast")
        }
    assert ref["recommend_search"] == (ref["subsets"]["all"]["low"] > 0)


def main(pin):
    t = s.begin("recount")
    metrics.converter()  # Register the same verified local wheel as the reference scorer.
    doc, b = s.read("result", pin)
    rows, truth, probes, dense, h, params, times = score.open_all(
        doc["seal"], *doc["predecessors"], doc["timing"]
    )
    assert params == doc["parameters"] and h.items() <= b.items()
    ledger = list(c.consume(s.W / score.GRADES, doc["grades"]))
    counts = Counter()
    for report, row, probe, item, boxes in zip(
        ledger, rows, probes, truth, score.polygons(rows, dense), strict=True
    ):
        assert {
            k: v
            for k, v in report.items()
            if k not in ("grade", "available", "supports")
        } == row
        assert probe["supports"] == report["supports"]
        old.original(item, row, report, counts)
        official, exact = ceiling(boxes, item["evidence"])
        assert official == report["available"]
        counts.update(official=int(official), rational=int(exact))
    assert (
        counts["entries"] == est.N * len(emit.ARMS)
        and counts["geometry_drift"] < 1e-10
        and counts["text_drift"] < 1e-13
    )
    tables = doc["tables"]
    verified = {
        k: checks(
            [r for r in ledger if k == "all" or r["language"] == k], tables[k], seed
        )
        for k, seed in timing.SEEDS.items()
    }
    timing_check(times, rows)
    assert doc["recommend_search"] == times["recommend_search"]
    for k, columns in (("question", ("hit",)), ("combined", ("hit", "clc"))):
        scores = [
            tables[lang]["contrasts"][k + "/" + k + "_" + kind][m]["low"]
            for m in columns
            for lang in ("zh", "en")
            for kind in ("top", "same", "foreign")
        ]
        assert (min(scores) > 0) == doc["gates"][k]
    s.publish(
        "recount",
        t,
        b | s.bind(s.R / "recount.py", est.R / "recount.py"),
        result=pin,
        counts=dict(counts),
        verified=True,
        checks=verified,
        gates=doc["gates"],
        recommend_search=doc["recommend_search"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
