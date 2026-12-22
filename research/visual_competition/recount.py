"""Recompute all match tables, source pairs, specifications and intervals."""

from __future__ import annotations
from collections import defaultdict, Counter
import math
import sys
import numpy as np

from . import study as s, result
from .study import c


def overlap(rect, target):
    a, b, e, f = rect
    x, y, z, w = target
    common = max(0, min(e, z) - max(a, x)) * max(0, min(f, w) - max(b, y))
    area = (e - a) * (f - b) + (z - x) * (w - y) - common
    return common / area, 2 * common >= area


def comparisons(doc):
    tested = {
        "optical": "auxiliary edit spelling optical_exchanged map",
        "combined": "log_spelling optical spelling map log_auxiliary direct_spelling",
        "recheck": "combined spelling log_spelling recheck_exchanged map optical log_auxiliary edit",
    }
    wanted = {
        f"{a}/{b}/{v}"
        for a, tests in tested.items()
        for b in tests.split()
        for v in ("hit", "joint")
    }
    wanted |= {"full/early/ms", "grouped/early/ms", "grouped/full/ms"}
    assert set(doc) == wanted
    return sorted(wanted)


def intervals(ids, rows, doc, *, repeats=10000):
    subjects = {}
    for token in ids:
        subjects.setdefault(token, len(subjects))
    n = len(subjects)
    m = np.array([subjects[q] for q in ids])
    order = comparisons(doc)

    def column(key):
        a, b, u = key.split("/")
        if u == "ms":
            return [(r["ns"][a] - r["ns"][b]) / 1.0e6 for r in rows]
        return [int(r["outcomes"][a][u]) - int(r["outcomes"][b][u]) for r in rows]

    x = np.array([column(k) for k in order]).T
    mass = np.bincount(m)
    by = np.array([np.bincount(m, weights=z) for z in x.T]).T
    rng = np.random.default_rng(1200455)
    # Sum directly over the sampled subjects with repeated indices.
    samples = []
    for lo in range(0, repeats, 43):
        index = rng.integers(0, n, (min(repeats - lo, 43), n))
        samples.append(by[index].sum(1) / mass[index].sum(1)[:, None])
    estimates = np.concatenate(samples)
    worst = 0.0
    for i, key in enumerate(order):
        q = doc[key]
        assert q["wins"] == np.count_nonzero(x[:, i] > 0) and q[
            "losses"
        ] == np.count_nonzero(x[:, i] < 0)
        for k, value in (
            ("delta", x[:, i].mean()),
            ("low", np.percentile(estimates[:, i], 2.5)),
            ("high", np.percentile(estimates[:, i], 97.5)),
        ):
            worst = max(worst, abs(float(value) - q[k]))
            assert abs(value - q[k]) < 1e-9
    return worst


def totals(rows, stats):
    check = set(("narrow", "short", "new", "all", "exact", "wrong"))
    assert set(stats) == check
    for key in check:
        keep = [r for r in rows if key == "all" or r[key]]
        rec = stats[key]
        exact = sum(r["exact"] for r in keep)
        assert exact == rec["exact"] and len(keep) == rec["n"]
        assert len({r["image"] for r in keep}) == rec["photos"]
        assert set(rec["arms"]) == set(s.CHOICES)
        for arm, entry in rec["arms"].items():
            y = [r["outcomes"][arm] for r in keep]
            assert entry["hit"] == sum(q["hit"] for q in y)
            assert entry["joint"] == sum(q["joint"] for q in y)
            assert entry["miss_given_exact"] == exact - entry["joint"]
            assert entry["wrong_spelling"] == entry["hit"] - entry["joint"]
            assert math.isclose(
                entry["mean_iou"], np.mean([r["iou"] for r in y]), abs_tol=1e-14
            )


def rectangles(answers, refs, previous, records, rows):
    table = defaultdict(list)
    paired = {}
    for ans, ref, old, record, row in zip(
        answers, refs, previous, records, rows, strict=True
    ):
        assert ans["rgb"] == ref["rgb"] == record["rgb"] == row["image"] == old["image"]
        i = row["ordinal"]
        assert (
            i == ans["ordinal"] == ref["ordinal"] == record["ordinal"] == old["ordinal"]
        )
        assert ans["id"] == ref["id"] == record["id"]
        base = ans["views"]["intact"]["record"]
        exact = (
            base["stop"] in c.STOP and c.normalize(base["text"] or "") == ref["name"]
        )
        assert row["exact"] == exact and row["wrong"] != exact
        assert row["ns"] == record["ns"] and row["queries"] == len(
            record["trials"]["early"]["order"]
        )
        assert all(row[k] == old[k] for k in ("narrow", "new", "short"))
        for key in s.CHOICES:
            box = record["outputs"][str(record["choices"][key])]["box"]
            p, yes = overlap(box, ref["box"])
            assert row["outcomes"][key] == dict(iou=p, hit=yes, joint=yes and exact)
        image = row["image"]
        if image not in paired:
            for j in table[image]:
                if (
                    refs[j]["name"] != ref["name"]
                    and overlap(refs[j]["box"], ref["box"])[0] == 0
                ):
                    paired[image] = (j, i)
                    break
        table[image].append(i)
    pairs = list(paired.values())
    arms = {}
    for k in s.CHOICES:

        def cross(i, j, tag=k):
            item = records[i]
            return overlap(
                item["outputs"][str(item["choices"][tag])]["box"], refs[j]["box"]
            )[1]

        arms[k] = dict(
            hit=sum(
                rows[i]["outcomes"][k]["hit"] and rows[j]["outcomes"][k]["hit"]
                for i, j in pairs
            ),
            joint=sum(
                rows[i]["outcomes"][k]["joint"] and rows[j]["outcomes"][k]["joint"]
                for i, j in pairs
            ),
            exchanged=sum(cross(i, j) and cross(j, i) for i, j in pairs),
        )
    return dict(
        photos=len(pairs),
        arms=arms,
        both_exact=sum(rows[i]["exact"] and rows[j]["exact"] for i, j in pairs),
    )


def costs(data, doc, records):
    for method in records[0]["ns"]:
        x = sorted(r["ns"][method] * 1e-6 for r in records)
        i = 0.95 * (len(x) - 1)
        f = i - int(i)
        p = x[int(i)] * (1 - f) + x[math.ceil(i)] * f
        numbers = dict(
            mean_ms=math.fsum(x) / len(x),
            median_ms=(x[len(x) // 2] + x[(len(x) - 1) // 2]) * 0.5,
            p95_ms=p,
            total_s=math.fsum(x) * 1.0e-3,
        )
        assert all(abs(doc["ns"][method][k] - v) < 1e-9 for k, v in numbers.items())
    u = doc["usage"]
    assert Counter(str(a["cases"]) for a in records) == u["cases"]
    assert Counter(str(a["queries"]) for a in data) == u["early_prefixes"]
    assert u["actual_early"] == sum(
        r["queries"] for a, r in zip(records, data, strict=True) if a["cases"]
    )
    assert u["actual_full"] == 96 * sum(a["cases"] > 0 for a in records)
    assert u["ocr_end"] == sum(x["end"] for a in records for x in a["readings"])
    assert u["proposed"] == len(records) * 96
    assert u["unsupported"] == sum(a["cases"] == 0 for a in records)
    assert u["unsupported_exchanged"] == sum(a["exchanged_cases"] == 0 for a in records)
    assert u["empty"] == sum(a["empty"] for a in records)
    for k in ("full", "early", "grouped"):
        assert u["ties"][k] == sum(not r["trials"][k]["strict"] for r in records)


def gates(records, ci):
    def enough(k, names):
        return (
            min(
                ci[f"{k}/{other}/{u}"]["low"]
                for other in names.split()
                for u in ("hit", "joint")
            )
            > 0
        )

    group = full = True
    for row in records:
        e, g, b = (row["trials"][k] for k in ("early", "grouped", "full"))
        group &= (
            e["index"] == g["index"] and e["scores"] == g["scores"][: len(e["scores"])]
        )
        full &= e["index"] == b["index"]
    return dict(
        optical=enough("optical", "auxiliary edit spelling"),
        recheck=enough("recheck", "combined spelling log_spelling"),
        certified=group,
        exact_batched=full,
        faster=group and full and ci["full/early/ms"]["low"] > 0,
    )


def main(pin):
    t = s.begin("recount")
    doc, b = s.read("result", pin)
    assert doc["seed"] == 1200455 and doc["draws"] == 10000
    extra, data, refs, answers, prior, _ = result.access(doc["seal"])
    assert extra.items() <= b.items()
    ledger = list(c.consume(s.W / s.CREDIT, doc["ledger"]))
    assert [r["ordinal"] for r in ledger] == list(range(1584))
    pairs = rectangles(answers, refs, prior, data, ledger)
    assert pairs == doc["paired"] and pairs["photos"] == 159
    totals(ledger, doc["groups"])
    high = intervals([ref["rgb"] for ref in refs], ledger, doc["contrasts"])
    costs(ledger, doc, data)
    choices = gates(data, doc["contrasts"])
    assert choices == doc["decisions"]
    s.release(
        "recount",
        t,
        b | s.bind(s.R / "recount.py"),
        result=pin,
        verified=True,
        questions=len(data),
        regions=len(s.CHOICES) * len(ledger),
        photos=len({r["image"] for r in ledger}),
        comparisons=len(doc["contrasts"]),
        maximum=high,
        decisions=choices,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
