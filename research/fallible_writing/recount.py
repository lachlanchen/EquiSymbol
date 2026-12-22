"""A second geometric construction, edit calculation and paired resampling."""

from collections import Counter
import sys
from research.bilingual_evidence import recount as old, study as est, access
from . import score, decision, study as s
from .study import c


def check(data, table, seed):
    contrasts = old.effects(data, table, "fallible", seed)
    initial = [x["grade"]["combined"] for x in data]
    assert sum(not y["strict"] for y in initial) == table["original_misses"]
    assert sum(x["coverage"] for x in data) == table["legal"]
    transitions = Counter()
    for row, start in zip(data, initial, strict=True):
        key = "correct" if start["strict"] else "wrong"
        landing = row["grade"]["return"]["hit"]
        tag = "tie" if landing == start["hit"] else "gain" if landing else "loss"
        transitions[key + "_" + tag] += 1
    assert dict(transitions) == table["transitions"]
    for k, details in table["actions"].items():
        reviews = Counter()
        for row, first in zip(data, initial, strict=True):
            val = row["grade"][k]
            out = row["arms"][k]
            prev = row["arms"]["combined"]
            reviews.update(
                actions=int(out["revision"]),
                crop_changed=int(prev["glyph"] != out["glyph"]),
                text_changed=int(prev["text"] != out["text"]),
                original_wrong_placed=int(not first["strict"] and val["hit"]),
                gained_spelling=int(val["strict"] and not first["strict"]),
                lost_spelling=int(not val["strict"] and first["strict"]),
            )
        assert set(reviews) == set(details) and dict(reviews) == details
    return contrasts


def main(pin):
    t = s.begin("recount")
    doc, b = s.read("result", pin)
    score.metrics.converter()
    rows, truth, h, _, params, times = score.open_all(doc["seal"], *doc["predecessors"])
    assert (
        params == doc["parameters"]
        and times == doc["timing"]
        and h.items() <= b.items()
    )
    grades = list(c.consume(s.W / score.GRADES, doc["grades"]))
    n = Counter()
    for item, row, label in zip(grades, rows, truth, strict=True):
        assert {k: v for k, v in item.items() if k != "grade"} == row
        old.original(label, row, item, n)
    assert n["entries"] == est.N * len(decision.ARMS)
    assert n["text_drift"] < 1e-13 and n["geometry_drift"] < 1e-10
    checks = {}
    for i, key in enumerate(access.LANGUAGES):
        records = [r for r in grades if key == "all" or r["language"] == key]
        checks[key] = check(records, doc["tables"][key], score.SEED + i)

    def lower(a, k):
        return min(doc["tables"][j]["contrasts"][a][k]["low"] for j in ("en", "zh"))

    win = dict(
        visual=lower("return/combined", "hit") > 0
        and lower("return/combined", "joint") > -0.01,
        adaptive=lower("return/constant", "hit") > 0,
        revision=min(lower("compose/combined", k) for k in ("strict", "joint")) > 0,
    )
    assert win == doc["gates"]
    s.publish(
        "recount",
        t,
        b | s.bind(s.R / "recount.py", est.R / "recount.py"),
        result=pin,
        checks=checks,
        counts=dict(n),
        gates=win,
        verified=True,
        exact_thresholds=not (n["lc_rounded_down"] or n["iou_rounded_down"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
