"""Outcomes on all annotated polygons after the four joint releases."""

from __future__ import annotations

import sys
from zipfile import ZipFile
import numpy as np
from shapely.geometry import Polygon
from research.bilingual_evidence import (
    access,
    frame,
    metrics,
    statistics as stats,
    study as est,
    result as prior,
)
from research.conditional_ink import study as learned
from research.fallible_writing import study as alternate
from . import emit, seal, study as s, timing
from .study import c

GRADES = "scored.jsonl.gz"
PAIRS = tuple((k, k + suffix) for k in emit.BASE for suffix in ("_top", "_same")) + (
    ("question", "question_foreign"),
    ("combined", "combined_foreign"),
)
PAIRS += tuple((k + "_same", k + "_top") for k in emit.BASE)


def open_all(pin, first, second, third, clock):
    meta, h, rows, probes = seal.close(pin)
    more = s.bind(
        s.R / "score.py",
        *(est.R / x for x in ("metrics.py", "statistics.py", "result.py")),
    )
    times, checked = s.read("timing", clock)
    assert times["release"] == pin and times["zero_mismatches"]
    h |= checked | more
    for pos, (study, external) in enumerate(
        ((est, first), (learned, second), (alternate, third))
    ):
        check, a = study.read("recount", external)
        record, b = study.read("result", check["result"])
        if pos < 2:
            assert (record["fixed"], record["field"]) == (meta["fixed"], meta["field"])
        else:
            assert record["seal"] == meta["prior"] and record["predecessors"] == [
                first,
                second,
            ]
        h |= a | b
    predecessors, truth, series, dense, extra = access.pin(
        meta["fixed"], meta["field"], True
    )
    for r, p in zip(rows, predecessors, strict=True):
        assert (r["ordinal"], r["rgb"], r["language"], r["donor"]) == (
            p["ordinal"],
            p["rgb"],
            p["language"],
            p["donor"],
        )
        for name in emit.BASE:
            a, b = r["arms"][name + "_top"], p["arms"][name]
            assert a["box"] == b["box"] and a["glyph"] == b["glyph"]
            if name != "question":
                assert all(a[k] == v for k, v in b.items())
    return (
        rows,
        truth,
        probes,
        dense,
        h | extra,
        access.sizes(series, dense, True),
        times,
    )


def polygons(rows, dense):
    for batch, path in frame.groups(emit.observed.PATH, rows, dense, pixels=True):
        with ZipFile(path) as z:
            for item in batch:
                i = item["ordinal"]
                assert item["arrays"] == rows[i]["arrays"]
                arr = emit.observed.arrays(z, i, item["arrays"])
                yield arr["boxes"]


def available(boxes, evidence):
    # Projection can only increase the area of intersection. Hull area dominates
    # each member. Neither inequality assumes an axis-aligned annotation.
    q = np.array(list(map(int, evidence)), dtype=np.int64).reshape(4, 2)
    left, t = q.min(0)
    r, b = q.max(0)
    target = Polygon(q).convex_hull.area
    x, y, u, v = np.asarray(boxes, dtype=np.int64).T
    dx = np.minimum(u, r) - np.maximum(x, left)
    dy = np.minimum(v, b) - np.maximum(y, t)
    possible = (
        (dx > 0) & (dy > 0) & (2 * dx * dy >= np.maximum((u - x) * (v - y), target))
    )
    seen = set()
    for row in boxes[possible]:
        key = tuple(map(int, row))
        if key in seen:
            continue
        seen.add(key)
        if metrics.overlap(key, evidence)[0] >= 0.5:
            return True
    return False


def transitions(data, k):
    top, same = k + "_top", k + "_same"
    slots = {}
    for r in data:
        a, b, crop = [r["arms"][name]["box"] for name in (k, top, same)]
        flag = (
            "same"
            if a == b == crop
            else "identical_only"
            if a == crop
            else "restored_peak"
            if a == b
            else "beyond_both"
            if b != crop
            else "beyond_peak"
        )
        # Independent question has no transcription. Stratify by what the
        # unchanged full system wrote to allow a common failure comparison.
        good = r["grade"]["combined_top"]["strict"]
        shift = int(r["grade"][k]["hit"]) - int(r["grade"][top]["hit"])
        e = slots.setdefault(
            flag,
            dict(
                n=0,
                gains=0,
                losses=0,
                wrong_spelling_gains=0,
                wrong_spelling_losses=0,
                wrong_spelling_hits=0,
            ),
        )
        e["n"] += 1
        e["gains"] += int(shift > 0)
        e["losses"] += int(shift < 0)
        if not good:
            e["wrong_spelling_gains"] += int(shift > 0)
            e["wrong_spelling_losses"] += int(shift < 0)
            e["wrong_spelling_hits"] += int(r["grade"][k]["hit"])
    return slots


def posterior(rows, k):
    mass = [r["supports"][k] for r in rows]
    saved = [(x["winner"] - x["peak"]) / x["total"] for x in mass]
    assert min(saved) >= 0
    summary = dict(
        tied_actions=sum(x["ties"] > 1 for x in mass),
        zero_mass_winner=sum(x["winner_weight"] == 0 for x in mass),
        mean_peak_probability=float(
            np.mean([x["peak_weight"] / x["total"] for x in mass])
        ),
        mean_peak_support=float(np.mean([x["peak"] / x["total"] for x in mass])),
        mean_winner_support=float(np.mean([x["winner"] / x["total"] for x in mass])),
        mean_regret=float(np.mean(saved)),
        max_regret=max(saved),
    )
    if k in emit.BASE:
        assert all(x["literal"] <= x["winner"] for x in mass)
        summary["mean_identical_support"] = float(
            np.mean([x["literal"] / x["total"] for x in mass])
        )
    return summary


def describe(rows, seed):
    return dict(
        n=len(rows),
        photos=len({r["rgb"] for r in rows}),
        seed=seed,
        draws=10000,
        proposals=sum(r["available"] for r in rows),
        proposals_with_spelling=sum(
            r["available"] and r["grade"]["combined"]["strict"] for r in rows
        ),
        transitions={k: transitions(rows, k) for k in emit.BASE},
        posterior={k: posterior(rows, k) for k in emit.FIELDS},
        totals=stats.summaries(rows, emit.ARMS),
        contrasts=stats.contrasts(rows, PAIRS, seed),
    )


def gates(tables):
    def passes(k, metrics):
        return all(
            tables[lang]["contrasts"][k + "/" + k + suffix][m]["low"] > 0
            for suffix in ("_top", "_same", "_foreign")
            for lang in ("en", "zh")
            for m in metrics
        )

    return dict(
        question=passes("question", ("hit",)),
        combined=passes("combined", ("hit", "clc")),
    )


def main(pin, first, second, third, clock):
    start = s.begin("result")
    rows, truth, probes, dense, h, params, times = open_all(
        pin, first, second, third, clock
    )
    for r, y, p, boxes in zip(rows, truth, probes, polygons(rows, dense), strict=True):
        r["grade"] = metrics.grade(r, y)
        r["available"] = available(boxes, y["evidence"])
        r["supports"] = p["supports"]
        if not r["available"]:
            assert not any(g["hit"] for g in r["grade"].values())
    tables = {}
    for k, seed in timing.SEEDS.items():
        keep = [r for r in rows if k == "all" or r["language"] == k]
        tables[k] = describe(keep, seed)
        print(k, len(keep), tables[k]["proposals"], flush=True)
    official = metrics.evaluate(truth, rows, emit.ARMS, where=s.W)
    error = prior.validate(official, tables["all"])
    ledger = c.rows(s.W / GRADES, rows)
    s.publish(
        "result",
        start,
        h,
        seal=pin,
        predecessors=[first, second, third],
        timing=clock,
        official=official,
        maximum=error,
        grades=ledger,
        parameters=params,
        tables=tables,
        gates=gates(tables),
        recommend_search=times["recommend_search"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
