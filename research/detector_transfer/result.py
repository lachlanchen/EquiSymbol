"""Both detector regimes and their crossed readers. Repeated validation and test."""

from collections import Counter
import sys
import numpy as np
from research.amount_reader import grade as base, amounts
from . import seal, study as s
from .study import c, old

LEDGER = s.W / "scores.jsonl.gz"
METHODS = (*s.PUBLIC_KEYS, *base.METHODS)
COMPARISONS = [("outside", k) for k in METHODS if k != "outside"] + [
    ("new_assign", "inside"),
    ("new_pen", "inside"),
]


def proposals(raw, labels, scores):
    pens = [base.m.decode(v) for v in raw["paths"]]
    tot = Counter()
    for expected, proposed, now in zip(
        labels["values"], raw["fields"], scores["fields"], strict=True
    ):
        if expected["status"] != "present":
            continue
        allowed = [labels["candidates"][i]["box"] for i in expected["ids"]]
        matches = [
            i
            for i, box in enumerate(raw["boxes"])
            if any(b and base.iou(box, b) >= 0.5 for b in allowed)
        ]
        assert bool(matches) == now["available"]
        ok = any(pens[i] == expected["target"] for i in matches)
        assert not now["grounded"] or ok
        tot["recoverable"] += int(ok)
        tot["recoverable_misses"] += int(ok and not now["exact"])
        tot["well_placed_punctuation"] += int(
            now["location"] and now["digits"] and not now["exact"]
        )
        tot["declined_with_location"] += int(bool(matches) and proposed["site"] == 0)
    return dict(tot)


def prior_rows():
    grade, _ = old.linked("grade", s.GRADE)
    old_check, _ = old.linked("recount", s.RECOUNT)
    assert old_check["verified"] and old_check["grade"] == s.GRADE
    return list(c.consume(old.W / "grades.jsonl.gz", grade["ledger"])), grade


def join(items, historical):
    samples = iter(zip(items, historical, strict=True))
    ledger = []
    for split in old.FOLDS:
        for i, ann in enumerate(old.annotations(split)):
            data, past = next(samples)
            assert (
                data["rgb"] == past["rgb"] and data["split"] == past["split"] == split
            )
            assert i == data["index"] == past["ordinal"]
            lab = amounts.label(ann)
            assert [q["status"] for q in lab["values"]] == past["statuses"]
            arms = past["arms"].copy()
            for name in s.PUBLIC_KEYS:
                raw = data["arms"][name]
                score = base.scores(lab, "independent", raw)
                extra = proposals(raw, lab, score)
                arms[name] = score | dict(proposals=extra)
            ledger.append(past | dict(arms=arms))
    assert next(samples, None) is None and len(ledger) == 200
    return ledger


def budget(rows):
    names = list(dict.fromkeys(v["rgb"] for v in rows))
    n = len(names)
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    choices = rng.integers(0, n, (base.N, n))
    totals = np.zeros((base.N, n), dtype=np.int64)
    np.add.at(totals, (np.arange(base.N)[:, None], choices), 1)
    return totals[:, [names.index(row["rgb"]) for row in rows]], n


def footprint(rows, key, values, present):
    if key not in s.PUBLIC_KEYS:
        return base.summary(rows, key, values, present)
    sub = [dict(arms={"independent": q["arms"][key]}) for q in rows]
    info = base.summary(sub, "independent", values, present)
    proposal = Counter()
    for q in rows:
        proposal.update(q["arms"][key]["proposals"])
    return info | dict(proposals=dict(proposal))


def summary(rows, originals):
    samples, n = budget(rows)
    present = np.array(
        [[item != "absent" for item in row["statuses"]] for row in rows], dtype=np.int64
    )
    results = {k: base.tabulate(rows, k) for k in METHODS}
    stats = {k: footprint(rows, k, values, present) for k, values in results.items()}
    for name, v in originals["methods"].items():
        assert stats[name] == v
    contrasted = {}
    for first, other in COMPARISONS:
        a, b = results[first], results[other]
        printed = other not in base.emit.METHODS["general"]
        vs = base.contrast(a, b, present, samples, printed)
        vs["resident_ratio"] = base.interval(b["remaining"], a["remaining"], samples)
        contrasted[first + "_vs_" + other] = vs
    return dict(
        examples=len(rows),
        distinct=n,
        fields=int(present.size),
        printed=int(present.sum()),
        status_counts=dict(Counter(k for r in rows for k in r["statuses"])),
        roles=base.D,
        stats=stats,
        comparisons=contrasted,
    )


def criterion(report):
    def lo(other, score):
        return min(
            group["comparisons"]["outside_vs_" + other][score]["lo"]
            for group in report.values()
        )

    transfer = lo("inside", "grounded") > 0
    gs = base.emit.METHODS["general"]
    tests = dict(
        independent=lo("independent", "exact") > -0.02,
        both_general=all(lo(m, "exact") > 0 for m in gs),
        printed=all(lo(m, "present_exact") > -0.02 for m in (*gs, "independent")),
    )
    valid = all(tests.values())
    speed = {
        k: all(lo(m, k) > 100 for m in gs) for k in ("time_ratio", "resident_ratio")
    }
    return dict(
        transfer=transfer,
        criteria=tests,
        eligible=valid,
        speed_lower_above_100=speed,
        hundredfold={k: valid and v for k, v in speed.items()},
    )


def main(pin):
    t = s.begin("result")
    b, _, items = seal.opened(pin)
    b.update(s.bind(s.R / "result.py", old.R / "grade.py"))
    historical, past = prior_rows()
    ledger = join(items, historical)
    splits = {
        fold: summary([r for r in ledger if r["split"] == fold], past["splits"][fold])
        for fold in old.FOLDS
    }
    decision = criterion(splits)
    h = c.rows(LEDGER, ledger)
    s.publish(
        "result",
        t,
        b,
        seal=pin,
        ledger=h,
        splits=splits,
        decision=decision,
        seed=s.SEED,
        draws=base.N,
    )
    print(decision, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
