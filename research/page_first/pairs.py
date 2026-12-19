"""Recount the fixed reader comparison and show what changes on the second question.

Use the two independent records for each article. Only their grades and the
sequences of measured sites are needed. No new inference, answer decoding,
case selection, or changes to the deployment decision.
"""

from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


HERE = Path("evidence/stream-v1/page-first")
DATA = Path(".local/stream-v1/page-first/fresh-scores.gz")
OUT = HERE / "pairs.json"
ARMS = ("joint", "page", "predict")
VIEWS = ("sans", "serif")
LIMITS = {"exact": -0.03, "spelling": -0.03, "exact:pair": -0.05}
MAIN = ("en-reddit", "zh-writing")


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def extract(one):
    values = {}
    for name in ("bound", *ARMS):
        for view in VIEWS:
            for suffix in ("", "-erased"):
                key = name + "-" + view + suffix
                pair = one["scores"][key]
                assert [row["slot"] for row in pair] == [0, 1]
                for row in pair:
                    assert row["both_criteria"] == (row["exact"] and row["spelling"])
                for field in ("exact", "spelling", "both_criteria"):
                    a, b = [int(row[field]) for row in pair]
                    values[key + ":" + field] = (a + b) * 0.5
                    values[key + ":" + field + ":pair"] = a * b
    for a in ARMS:
        for v in VIEWS:
            arm = a + "-" + v
            for field in LIMITS:
                for b in ("bound", "page", "joint"):
                    if a != b:
                        values[f"vs-{b}-{arm}:{field}"] = (
                            values[arm + ":" + field] - values[b + "-" + v + ":" + field]
                        )
                values[f"sensitivity-{arm}:{field}"] = (
                    values[arm + ":" + field] - values[arm + "-erased:" + field]
                )
    return values


def transitions(rows, name, v, baseline):
    matrix = np.zeros((3, 3), dtype=np.int32)
    kept = 0
    same = 0
    repeated = 0
    failed = 0
    cellwins = celllosses = 0
    for row in rows:
        original = row["scores"][baseline + "-" + v]
        new = row["scores"][name + "-" + v]
        erased = row["scores"][name + "-" + v + "-erased"]
        old_n = sum(int(r["exact"]) for r in original)
        new_n = sum(int(r["exact"]) for r in new)
        matrix[old_n, new_n] += 1
        kept += int(all(r["both_criteria"] for r in new))
        if all(not r["failed"] and r["sites"] for r in new):
            repeated += int(new[0]["sites"] == new[1]["sites"])
        for before, after, control in zip(original, new, erased, strict=True):
            cellwins += int(after["exact"] and not before["exact"])
            celllosses += int(before["exact"] and not after["exact"])
            failed += int(bool(after["failed"]))
            same += int(
                bool(after["sites"])
                and not (after["failed"] or control["failed"])
                and after["sites"] == control["sites"]
            )
    assert int(matrix.sum()) == len(rows)
    switches = int(matrix[:2, 2].sum())
    lost = int(matrix[2, :2].sum())
    assert int(matrix.sum(0)[2] - matrix.sum(1)[2]) == switches - lost
    assert int((matrix.sum(0) - matrix.sum(1)) @ [0, 1, 2]) == cellwins - celllosses
    return dict(
        baseline=baseline,
        count=len(rows),
        before_by_after=matrix.tolist(),
        gains_pair=switches,
        losses_pair=lost,
        gains=cellwins,
        losses=celllosses,
        two_locations_and_spellings=kept,
        repeated_nonempty_sites=repeated,
        same_nonempty_sites_after_erasure=same,
        failed=failed,
    )


def checked(rates, names, observed, replicates):
    assert len(names) == len(observed)
    ci = np.percentile(replicates, [2.5, 97.5], axis=0)
    target = np.array([[rates[key]["value"], *rates[key]["interval"]] for key in names])
    delta = np.max(np.abs(target - np.column_stack((observed, ci.T))))
    assert delta < 1e-12, float(delta)
    return float(delta)


def audit(rows, report, decision):
    rng = np.random.Generator(np.random.PCG64(617602))
    values, draws = [], []
    counts, drift = 0, 0.0
    assert report["stats"]["repeats"] == 10_000
    for ix, key in enumerate(("en-reddit", "en-wiki", "zh-writing", "de-writing")):
        table = report["stats"]["collections"][key]
        data = [extract(row) for row in rows if row["key"] == key]
        assert table["draw_order"] == ix and table["n"] == len(data) and table["seed"] == 617602
        names = tuple(data[0])
        y = np.array([list(rec.values()) for rec in data], dtype=float)
        # Index the original paired rows directly. Keep this small even on the largest group.
        boot = np.empty((10_000, len(names)))
        for lo in range(0, len(boot), 125):
            ii = rng.integers(len(y), size=(125, len(y)))
            boot[lo : lo + 125] = y[ii].mean(axis=1)
        drift = max(drift, checked(table["rates"], names, y.mean(axis=0), boot))
        counts += len(names)
        if key in MAIN:
            assert len(y) == 128
            values.append(y.mean(axis=0))
            draws.append(boot)
    rates = report["stats"]["macro"]["bilingual"]
    drift = max(drift, checked(rates, names, np.mean(values, 0), np.mean(draws, 0)))
    counts += len(names)
    predict = all(rates[f"vs-page-predict-{v}:exact:pair"]["interval"][0] > 0 for v in VIEWS)
    assert predict == decision["prediction_supported"]
    retained = {}
    for a in ARMS:
        ok = True
        for v in VIEWS:
            item = decision["readers"][a]["tests"][v]
            diff = f"vs-bound-{a}-{v}:"
            good = all(rates[diff + k]["interval"][0] >= f for k, f in LIMITS.items())
            ok_view = good and rates[f"sensitivity-{a}-{v}:exact"]["interval"][0] > 0
            ok_view &= all(
                report["stats"]["collections"][k]["rates"][diff + "spelling"]["value"] >= -0.03
                for k in MAIN
            )
            ok_view &= item["parameters"] <= 19_000_000
            assert ok_view == item["passed"]
            ok &= ok_view
        retained[a] = ok
        assert ok == decision["readers"][a]["retained"]
    preferred = (
        "predict"
        if retained["predict"] and (predict or not retained["page"])
        else "page"
        if retained["page"]
        else None
    )
    assert preferred == decision["eligible_for_replay"]
    return counts, drift, preferred


def main(pin):
    from research.glyph_law.inputs import bounds, receipt

    root = bounds(4, False)
    start = perf_counter()
    if not __debug__ or OUT.exists() or not pin or pin != sha(HERE / "decision.json"):
        raise ValueError("Require the signed decision and a new receipt")
    decision = json.loads((HERE / "decision.json").read_bytes())
    for key in ("release", "fresh"):
        assert sha(HERE / (key + ".json")) == decision[key]
    report = json.loads((HERE / "fresh.json").read_bytes())
    assert sha(DATA) == report["ledger"]
    with gzip.open(DATA) as records:
        rows = [json.loads(r) for r in records]
    assert len(rows) == len({row["id"] for row in rows}) == report["articles"] == 357
    counts, drift, chosen = audit(rows, report, decision)
    central = [r for r in rows if r["key"] in MAIN]
    assert len(central) == 256
    tables = {
        v: {
            a: {b: transitions(central, a, v, b) for b in ("bound", "page", "joint") if b != a}
            for a in ARMS
        }
        for v in VIEWS
    }
    cost = receipt(root, start)
    assert cost["seconds"] < 900 and not cost["swap_bytes"]
    info = dict(
        decision=pin,
        ledger=report["ledger"],
        implementation=sha(__file__),
        estimates_and_intervals=counts,
        largest_absolute_error=drift,
        original_choice=chosen,
        axes=["count before, from zero to two", "count after, from zero to two"],
        tables=tables,
        cost=cost,
    )
    with OUT.open("x") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        print(file=f)
    print("verified", counts, drift, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
