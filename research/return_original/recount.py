"""Reconstruct both grades and resamples after authenticating the full physical return."""

from collections import Counter
from statistics import median
import sys
from research.bilingual_evidence import metrics, recount as census, study as est
from . import score, study as s
from .study import c


def check_clock(log, measurement):
    assert measurement["shared_ns"] == sum(row["shared_ns"] for row in log)
    checks = Counter()
    for k in score.ARM:
        report = measurement["second"][k]
        chosen = [r["arms"][k] for r in log]
        visits = [r for r in chosen if r["rechecked"]]
        assert report["active"] == sum(
            r["sites"] for r in log if r["arms"][k]["rechecked"]
        )
        assert report["eligible"] == sum(r["sites"] for r in log)
        assert report["nonempty"] == len(visits)
        tested = [r["arms"][k] for r in log if r["check"] and k != "initial"]
        assert len(tested) == (0 if k == "initial" else 32)
        for data, rec in (
            (chosen, report),
            (tested, report["shortcut"]),
            ([a["dense"] for a in tested], report["exhaustive"]),
        ):
            assert rec["n"] == len(data)
            assert rec["visited"] == sum(len(r["values"]) for r in data)
            assert rec["padded"] == sum(
                32 * ((len(r["values"]) + 31) // 32) for r in data
            )
            elapsed = sorted(r["ns"] for r in data)
            assert rec["ns"] == sum(elapsed)
            if data:
                assert rec["median_ns"] == median(elapsed)
            checks["records"] += len(data)
    return checks


def decisions(tables):
    positive = {}
    for _, name in score.PAIRS:
        test = "original/" + name
        positive[name] = (
            min(tables[k]["contrasts"][test]["joint"]["low"] for k in ("zh", "en")) > 0
        )
    all_ = tables["all"]["totals"]
    credit = all_["initial"]["mean"]["clc"] <= all_["original"]["mean"]["clc"]
    return dict(
        combined_not_lower=credit,
        both_languages=positive,
        learned=positive["frozen"],
        resolution=positive["reduced"],
        recommend=positive["exchanged"] and positive["initial"] and credit,
    )


def main(pin):
    t = s.begin("recount")
    metrics.converter()
    doc, b = s.read("result", pin)
    data, truth, log, old, more, size, writer, dense = score.open_all(
        doc["seal"], doc["previous"]
    )
    assert more.items() <= b.items() and size == doc["parameters"]
    assert doc["field"] == old["field"]
    record = c.consume(score.FILE, doc["grades"])
    totals = Counter({"text_drift": 0.0, "geometry_drift": 0.0})
    actual = []
    for row, gt, pred in zip(record, truth, data, strict=True):
        assert row.keys() == pred.keys() | {"grade"} and all(
            row[k] == v for k, v in pred.items()
        )
        assert set(row["grade"]) == set(score.ARM)
        census.original(gt, pred, row, totals)
        actual.append(row)
    assert (
        totals["entries"] == 4525 * 5
        and totals["text_drift"] < 1.0e-12
        and totals["geometry_drift"] < 1.0e-11
    )
    assert not totals["lc_rounded_down"] and not totals["iou_rounded_down"]
    checks = {}
    for tag, seed in score.SEEDS.items():
        rows = [r for r in actual if tag == "all" or r["language"] == tag]
        block = doc["tables"][tag]
        assert set(block["contrasts"]) == {"/".join(pair) for pair in score.PAIRS}
        checks[tag] = census.effects(rows, block, None, seed)
    assert doc["gates"] == decisions(doc["tables"])
    costs = doc["measured"]
    assert (
        costs["original_field_s"] == dense["timing"]
        and costs["original_writer_s"] == writer["timing"]
    )
    clock = check_clock(log, costs)
    s.publish(
        "recount",
        t,
        b | s.bind(est.R / "recount.py", s.R / "recount.py"),
        result=pin,
        checks=checks,
        grades=totals,
        gates=doc["gates"],
        clock=clock,
        verified=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
