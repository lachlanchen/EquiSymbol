"""Physical credit and the cost of making a false return."""

from __future__ import annotations
from collections import Counter
import sys
import numpy as np
from research.bilingual_evidence import (
    access,
    frame,
    statistics as stats,
    metrics,
    study as est,
)
from research.surface_decision import (
    study as previous,
    seal as decision,
    score as ledger,
)
from . import emit, seal, fit, study as s
from .study import c

SEED = {"all": 1200468, "en": 1200469, "zh": 1200470}
GRADES = s.W / "grades.jsonl.gz"
METRICS = ("forced", "optional", "error")
CONTROLS = ("peak", "overlap", "exchanged")
TRAINED = ("normalised", "binary")
NAMES = (*emit.ARMS, "decline", "always", "large")


def open_all(pin, compared):
    meta, h, rows = seal.close(pin)
    assets, b = fit.fitted(meta["fit"])
    check, guard = previous.read("recount", compared)
    summary, more = previous.read("result", check["result"])
    assert check["verified"] and summary["seal"] == meta["previous"]
    preview, w, _, _ = decision.close(meta["previous"])
    cases, truth, series, dense, refs = access.pin(
        preview["fixed"], preview["field"], True
    )
    measured = c.consume(previous.W / ledger.GRADES, summary["grades"])
    aux = []
    for r, case, item in zip(rows, cases, measured, strict=True):
        frame.aligned(r, item)
        assert (r["ordinal"], r["language"], r["rgb"], r["donor"]) == (
            case["ordinal"],
            case["language"],
            case["rgb"],
            case["donor"],
        )
        assert r["arrays"] == item["arrays"]
        aux.append(
            dict(
                available=item["available"],
                reference=case["arms"]["original_combined"],
                overlap=item["grade"]["question"]["hit"],
                peak=item["grade"]["question_top"]["hit"],
            )
        )
    count = access.sizes(series, dense, True)
    count["new"] = assets["combined"]
    count["ratio"] = count["writer"] / count["new"]
    add = s.bind(
        s.R / "score.py",
        "research/surface_decision/score.py",
        est.R / "access.py",
        est.R / "metrics.py",
        est.R / "statistics.py",
    )
    pack = h | b | guard | more | w | refs | add
    assert all(d.items() <= pack.items() for d in (h, b, guard, more, w, refs, add))
    return rows, truth, aux, count, pack


def evaluate(row, item, extra):
    seen = {}

    def hit(rect):
        key = tuple(rect)
        if key not in seen:
            seen[key] = metrics.overlap(key, item["evidence"])[0] >= 0.5
        return seen[key]

    grade = {}
    for name, a in row["arms"].items():
        correct = hit(a["box"])
        offered = a["offer"]
        p = a["forecast"]
        if name != "exchanged" and not extra["available"]:
            assert not correct
        if name in ("peak", "overlap"):
            assert correct == extra[name]
        grade[name] = dict(
            forced=int(correct),
            optional=(2 * int(correct) - 1) * int(offered),
            error=(p - int(correct)) ** 2,
        )
    grade["large"] = dict(forced=int(hit(extra["reference"]["box"])))
    grade["always"] = dict(optional=2 * grade["reference"]["forced"] - 1)
    grade["decline"] = dict(optional=0)
    return grade


def confusion(group, k):
    counts = Counter()
    for r in group:
        correct = r["grade"][k]["forced"]
        returned = r["arms"][k]["offer"]
        counts.update(
            hits=correct,
            offered=int(returned),
            correct=int(returned and correct),
            false=int(returned and not correct),
            foregone=int(not returned and correct),
            avoided=int(not returned and not correct),
            no_candidate=int(not r["available"]),
            bad_offer_no_candidate=int(not r["available"] and returned),
        )
    values = [r["grade"][k]["error"] for r in group]
    return dict(
        **counts,
        mse=float(np.mean(values)),
        precision=counts["correct"] / counts["offered"] if counts["offered"] else None,
        coverage=counts["offered"] / len(group),
        net=counts["correct"] - counts["false"],
    )


def describe(rows, seed):
    def vector(k, m):
        return np.asarray([r["grade"][k][m] for r in rows], dtype=np.float64)

    keys = [(k, v) for k in NAMES[1:] for v in METRICS if v in rows[0]["grade"][k]]
    assert emit.ARMS[0] == "reference"
    photos = [r["rgb"] for r in rows]
    raw = np.column_stack([vector("reference", v) - vector(k, v) for k, v in keys])
    lo, hi = stats.rolled(raw, photos, seed)
    comparisons = {}
    for j, (k, v) in enumerate(keys):
        d = raw[:, j]
        comparisons.setdefault(k, {})[v] = dict(
            delta=float(d.mean()),
            low=float(lo[j]),
            high=float(hi[j]),
            plus=int((d > 0).sum()),
            minus=int((d < 0).sum()),
            equal=int((d == 0).sum()),
            positive=float(d[d > 0].sum()),
            negative=float(d[d < 0].sum()),
        )
    return dict(
        n=len(rows),
        photographs=len(set(photos)),
        seed=seed,
        draws=10000,
        available=sum(r["available"] for r in rows),
        larger_correct=int(vector("large", "forced").sum()),
        comparisons=comparisons,
        arms={k: confusion(rows, k) for k in emit.ARMS},
    )


def gates(groups, params):
    def yes(metric, names, bar=0):
        return all(
            groups[k]["comparisons"][x][metric]["low"] > bar
            for k in ("en", "zh")
            for x in names
        )

    return dict(
        forced=yes("forced", CONTROLS),
        optional=yes("optional", (*CONTROLS, "always", "decline")),
        forced_loss=yes("forced", TRAINED),
        optional_loss=yes("optional", TRAINED),
        compact=params["ratio"] >= 100 and yes("forced", ("large",), -0.03),
    )


def main(pin, compared):
    t = s.begin("result")
    rows, truth, aux, params, h = open_all(pin, compared)
    for r, item, extra in zip(rows, truth, aux, strict=True):
        r["grade"] = evaluate(r, item, extra)
        r["available"] = extra["available"]
    groups = {}
    for k, seed in SEED.items():
        selected = [r for r in rows if k == "all" or r["language"] == k]
        groups[k] = describe(selected, seed)
        print(k, len(selected), groups[k]["arms"]["reference"], flush=True)
    pin_rows = c.rows(GRADES, rows)
    s.publish(
        "result",
        t,
        h,
        seal=pin,
        previous=compared,
        grades=pin_rows,
        parameters=params,
        tables=groups,
        gates=gates(groups, params),
        error_sign="positive means higher squared error",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
