"""Independent integer overlap, field, bootstrap and decision replay."""

from collections import Counter
from itertools import groupby
import sys
import numpy as np
from research.amount_reader import recount as raw
from . import study as s, seal
from .study import c, old


def check_locations(doc, ref, row):
    labels = []
    for path in doc["paths"]:
        assert all(0 <= j <= 14 for j in path)
        labels.append("".join(" 0123456789.,+-"[j] for j, _ in groupby(path) if j))
    selected = []
    extra = Counter()
    for k, (field, (status, value, allowed)) in enumerate(
        zip(doc["fields"], ref, strict=True)
    ):
        index = field["site"]
        assert index == doc["scores"][k].index(max(doc["scores"][k]))
        if index:
            assert field["value"] == (labels[index - 1] or None)
            selected.append(index)
        if status != "present":
            continue
        choices = {
            i + 1: v
            for i, (v, box) in enumerate(zip(labels, doc["boxes"], strict=True))
            if any(raw.covers(box, other) for other in allowed)
        }
        recover = value in choices.values()
        extra["recoverable"] += int(recover)
        extra["recoverable_misses"] += int(recover and field["value"] != value)
        extra["declined_with_location"] += int(bool(choices) and not index)

        def equality(v):
            return v.replace(",", "").replace(".", "")

        extra["well_placed_punctuation"] += int(
            index in choices
            and raw.visible(choices[index])
            and choices[index] != value
            and equality(choices[index]) == equality(value)
        )
    assert extra == row["proposals"]
    assert len(selected) == row["chosen"] and len(set(selected)) == row["unique_sites"]
    assert (
        row["reuse"]
        == row["unrestricted_reuse"]
        == (len(set(selected)) < len(selected))
    )


def examine(rows, summary):
    images = [r["rgb"] for r in rows]
    unique = sorted(set(images), key=images.index)
    ix = [unique.index(k) for k in images]
    n = len(unique)
    den = [sum(k != "absent" for k in row["statuses"]) for row in rows]
    assert n == summary["distinct"] and sum(den) == summary["printed"]
    assert len(rows) == summary["examples"] and 5 * len(rows) == summary["fields"]
    assert (
        Counter(k for row in rows for k in row["statuses"]) == summary["status_counts"]
    )
    rng = np.random.default_rng(1200438)
    samples = rng.integers(n, size=(10000, n))

    def total(x):
        return np.bincount(ix, weights=x)[samples].sum(1)

    def values(a):
        return [r["arms"][a] for r in rows]

    def col(a, k):
        rows = values(a)
        if k == "all_five":
            return np.array([[int(r[k])] for r in rows])
        return np.array([[int(z[k]) for z in r["fields"]] for r in rows])

    names = set(summary["stats"])
    for name, item in summary["stats"].items():
        v = values(name)
        for k, by in item["per_role"].items():
            assert col(name, k).sum(0).tolist() == by and sum(by) == item[k]
        assert int(col(name, "all_five").sum()) == item["all_five"]
        if name in s.PUBLIC_KEYS:
            assert sum((Counter(z["proposals"]) for z in v), Counter()) == Counter(
                item["proposals"]
            )
        for k in ("chosen", "unique_sites", "reuse", "unrestricted_reuse"):
            if k in item:
                assert sum(row[k] for row in v) == item[k]
        for timing, key in (
            ("wall", "seconds"),
            ("decode", "decode_s"),
            ("remaining", None),
        ):
            sec = [r[key] if key else r["seconds"] - r["decode_s"] for r in v]
            assert abs(sum(sec) - item["seconds"][timing]["total"]) < 1e-9
    pairs = {("outside", k) for k in names - {"outside"}} | {
        (k, "inside") for k in ("new_pen", "new_assign")
    }
    assert {a + "_vs_" + b for a, b in pairs} == set(summary["comparisons"])
    checks = 0
    drift = 0.0
    for a, b in pairs:
        for k, entry in summary["comparisons"][a + "_vs_" + b].items():
            if k in ("time_ratio", "resident_ratio"):

                def elapsed(v):
                    return [
                        item["seconds"]
                        - (item["decode_s"] if k == "resident_ratio" else 0)
                        for item in values(v)
                    ]

                x, y = elapsed(b), elapsed(a)
            else:
                gap = col(a, k) - col(b, k)
                x = gap.sum(1)
                if k == "all_five":
                    y = [1] * len(rows)
                else:
                    y = [5] * len(rows) if k in ("exact", "digits") else den
                    assert sum(y) == entry["n"]
                    assert entry["gains"] == int((gap == 1).sum())
                    assert entry["losses"] == int((gap == -1).sum())
            xx, yy = total(x), total(y)
            valid = yy > 0
            assert valid.sum() == entry["samples"]
            actual = [
                sum(x) / sum(y),
                *np.percentile(xx[valid] / yy[valid], [2.5, 97.5]),
            ]
            drift = max(
                drift,
                float(
                    np.max(
                        np.abs(
                            np.subtract(
                                actual, [entry[i] for i in ("value", "lo", "hi")]
                            )
                        )
                    )
                ),
            )
            assert drift < 1e-10
            checks += 1
    return dict(
        rows=len(rows),
        images=n,
        fields=5 * len(rows) * len(names),
        intervals=checks,
        max_drift=drift,
    )


def decide(groups):
    limits = [r["comparisons"] for r in groups.values()]
    teach = all(z["outside_vs_inside"]["grounded"]["lo"] > 0 for z in limits)

    def strict(scope, metric, cutoff):
        return all(
            z["outside_vs_" + m][metric]["lo"] > cutoff for z in limits for m in scope
        )

    names = ["form", "questions"]
    checks = {
        "independent": strict(["independent"], "exact", -0.02),
        "both_general": strict(names, "exact", 0.0),
        "printed": strict(["independent", *names], "present_exact", -0.02),
    }
    hundred = {k: strict(names, k, 100.0) for k in ("time_ratio", "resident_ratio")}
    return {
        "transfer": teach,
        "eligible": all(checks.values()),
        "criteria": checks,
        "speed_lower_above_100": hundred,
        "hundredfold": {k: v and all(checks.values()) for k, v in hundred.items()},
    }


def main(pin):
    t = s.begin("recount")
    x, b = s.read("result", pin)
    assert x["seed"] == 1200438 and x["draws"] == 10000
    h, _, records = seal.opened(x["seal"])
    assert h.items() <= b.items()
    old_result, _ = old.linked("grade", s.GRADE)
    _, old_arms, _ = raw.seal.closed(old_result["closure"])
    large = iter(old_arms["general"])
    small = iter(old_arms["small"])
    new = iter(records)
    saved = c.consume(s.W / "scores.jsonl.gz", x["ledger"])
    b.update(s.bind(old.R / "recount.py", s.R / "recount.py"))
    checks = {}
    for split in old.FOLDS:
        rows = []
        for ordinal, ann in enumerate(old.annotations(split)):
            doc, previous, baseline, item = (
                next(new),
                next(small),
                next(large),
                next(saved),
            )
            for k in ("rgb", "split"):
                assert doc[k] == previous[k] == baseline[k] == item[k]
            assert doc["split"] == split and item["ordinal"] == ordinal
            gold = raw.truth(ann)
            assert [x[0] for x in gold] == item["statuses"]
            literal = [v for status, v, _ in gold if status == "present"]
            assert item["duplicate"] == (len(literal) > len(set(literal)))
            trials = doc["arms"] | previous["arms"] | baseline["arms"]
            assert (
                set(trials) == set(item["arms"]) == set(x["splits"][split]["stats"])
                and len(trials) == 9
            )
            for name, answer in trials.items():
                z = item["arms"][name]
                assert all(z[k] == answer[k] for k in ("seconds", "decode_s"))
                raw.verify(
                    gold, raw.issue(name, answer), answer.get("boxes", []), z["fields"]
                )
                assert z["all_five"] == all(f["exact"] for f in z["fields"])
                if name in s.PUBLIC_KEYS:
                    assert answer["boxes"] == previous["arms"]["independent"]["boxes"]
                    check_locations(answer, gold, z)
            rows.append(item)
        assert len(rows) == 100
        checks[split] = examine(rows, x["splits"][split])
    assert all(next(a, None) is None for a in (new, large, small, saved))
    decision = decide(x["splits"])
    assert decision == x["decision"]
    s.publish(
        "recount", t, b, checks=checks, result=pin, decision=decision, verified=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
