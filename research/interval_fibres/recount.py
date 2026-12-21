"""Independently recount the two-question endpoint for every arm, including failures."""

from __future__ import annotations
from collections import Counter
import sys
import numpy as np
from research.stream_exam_kit import load_rows
from . import study as s, result as r


def fold(items):
    out = {}
    for arm in r.SYSTEMS:
        for view in r.VIEWS:
            for ending in ("", "-erased"):
                key = arm + "-" + view + ending
                m = items[key]
                assert [z["slot"] for z in m] == [0, 1]
                exact = [bool(z["exact"]) for z in m]
                spelling = [bool(z["spelling"]) for z in m]
                both = [a and b for a, b in zip(exact, spelling, strict=True)]
                assert all(
                    (z["failed"] is None or not (a or b)) and z["both_criteria"] == v
                    for z, a, b, v in zip(m, exact, spelling, both, strict=True)
                )
                for vals, field in [
                    (exact, "exact"),
                    (spelling, "spelling"),
                    (both, "both_criteria"),
                ]:
                    out[key + ":" + field] = (int(vals[0]) + int(vals[1])) * 0.5
                    out[key + ":" + field + "_pair"] = float(vals[0] and vals[1])
                out[key + ":failed"] = sum(bool(z["failed"]) for z in m) / 2
    for view in r.VIEWS:
        k = "qwen-" + view
        a, b = items[k]
        out[k + ":spelling"] = 0.5 * (int(a["exact"]) + int(b["exact"]))
        out[k + ":spelling_pair"] = float(a["exact"] and b["exact"])
    return out


def limit(ledger, data):
    worst = 0
    counted = 0
    for view, pre in ledger.items():
        for k, values in pre.items():
            if ":" in k:
                key, field = k.split(":", 1)
            else:
                key, field = k, None
            left, right = key.split("-", 1)
            if right == "question":
                a = left + "-" + view + ":exact"
                b = left + "-" + view + "-erased:exact"
            else:
                suffix = (
                    ("-" + view + ":" + field)
                    if right != "qwen"
                    else (
                        "-" + view + ":spelling" + ("_pair" if field == "pair" else "")
                    )
                )
                a = left + suffix
                b = right + suffix
            z = data[a] - data[b]
            y = [z[0], *np.quantile(z[1:], [0.025, 0.975])]
            worst = max(worst, max(abs(np.asarray(y) - values)))
            counted += 1
    return counted, worst


def replicate(items, results):
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    n = results["draws"]
    groups = []
    verified = 0
    worst = 0.0
    for k in r.NAMES:
        table = [fold(x["scores"]) for x in items if k == x["key"]]
        z = results["strata"][k]
        m = z["articles"]
        assert len(table) == m and set(z["hits"]) == set(table[0])
        # Recount the binary outcomes in integer units before dividing.
        index = gen.integers(0, m, (n, m))
        matrix = np.array(
            [np.bincount(row, minlength=m) for row in index], dtype=np.float64
        )
        names = list(table[0])
        val = np.asarray([[u[f] * 2 for f in names] for u in table], dtype=np.float64)
        assert (val == np.floor(val)).all()
        joint = np.vstack([val.sum(0), matrix @ val]) / (2 * m)
        estimates = {f: joint[:, i] for i, f in enumerate(names)}
        for name, d in z["hits"].items():
            numerator = sum(row[name] for row in table)
            assert d == (numerator if name.endswith("_pair") else numerator * 2)
        count, mx = limit(z["comparisons"], estimates)
        verified += count
        worst = max(worst, mx)
        if k in r.MAIN:
            groups.append(estimates)
    a, b = groups
    n2, drift = limit(results["primary"], {k: (x + b[k]) / 2 for k, x in a.items()})
    return verified + n2, max(worst, drift)


def transitions(items):
    # Inspect the two directions, at fixed weights and after separate fits.
    out = {}
    for k in r.NAMES:
        per = {}
        for v in r.VIEWS:
            for i, j in (
                ("conserve", "flat"),
                ("conserve", "remove"),
                ("add", "flat"),
                ("conserve", "deep"),
                ("conserve", "bound"),
                ("conserve", "prior"),
            ):
                u = Counter()
                for row in items:
                    if row["key"] != k:
                        continue
                    a = row["scores"][i + "-" + v]
                    b = row["scores"][j + "-" + v]
                    for left, right in zip(a, b, strict=True):
                        u[
                            "both"
                            if left["exact"] and right["exact"]
                            else "gain"
                            if left["exact"]
                            else "loss"
                            if right["exact"]
                            else "neither"
                        ] += 1
                        if left["sites"] != right["sites"]:
                            u["sites_changed"] += 1
                per[v + "-" + i + "-" + j] = dict(u)
        out[k] = per
    return out


def timing(items, times, draws):
    gen = np.random.Generator(np.random.PCG64(s.SEED))
    costs = Counter()
    totals = Counter()
    blocks = 0
    for k in r.MAIN:
        picked = [x for x in items if x["key"] == k][:16]
        assert len(picked) == 16
        ids = gen.integers(16, size=(draws, 16))
        blocks += len(picked)
        for field in times["total"]:
            name, *part = field.split(":")
            key = "physical" if part else "ns"
            clocks = [
                sum(clock[key] for z in row["scores"][name] for clock in z["timing"])
                for row in picked
            ]
            data = np.asarray(clocks, np.int64)
            totals[field] += int(data.sum())
            costs[field] = costs[field] + data[ids].sum(1)
    assert times["per_system"] == 12 * blocks and blocks == times["articles"] == 32
    worst = 0.0
    for k, ns in totals.items():
        worst = max(worst, abs(times["total"][k] - ns * 1.0e-9))
    for view, comp in times["ratio"].items():
        for key, y in comp.items():
            a, b = [x + "-" + view for x in key.split("-vs-")]
            z = costs[b] / costs[a]
            expected = [totals[b] / totals[a], *np.quantile(z, [0.025, 0.975])]
            worst = max(worst, float(max(abs(np.asarray(y) - expected))))
    return worst


def verify_gate(stats, times):
    labels = stats["strata"]
    f = []
    a = []
    m = []
    speed = []
    for view in r.VIEWS:
        z = stats["primary"][view]
        f.append(z["conserve-flat:exact"][1])
        a.extend(
            z["conserve-" + v][1]
            for v in (
                "deep:exact",
                "deep:exact_pair",
                "bound:exact",
                "bound:exact_pair",
                "bound:spelling",
            )
        )
        for k in r.MAIN:
            t = labels[k]["comparisons"][view]
            m.append(t["conserve-deep:exact"][1] + 0.03)
            m.append(t["conserve-question"][1])
            if t["conserve-flat:exact"][0] < 0:
                f.append(-1.0)
        speed.append(times["ratio"][view]["conserve-vs-qwen"][1])
    return dict(
        normalization=min(f) > 0,
        architecture=min(a) > 0,
        retention=min(m) > 0,
        recommend=min(f + a + m) > 0,
        speed=min(speed) > 100,
        hundred=min(f + a + m) > 0 and min(speed) > 100,
    )


def main(pin):
    t = s.start("recount", cpu=True)
    source, b = s.read("result", pin)
    b.update(s.bind(s.R / "recount.py"))
    records = list(load_rows(r.LEDGER, source["ledger"]))
    assert len({x["id"] for x in records}) == len(records) == source["articles"] == 357
    checks, maximum = replicate(records, source["stats"])
    seconds = timing(records, source["times"], source["stats"]["draws"])
    assert seconds < 1.0e-8 and maximum < 1.0e-12
    verdict = verify_gate(source["stats"], source["times"])
    assert verdict == source["decision"]
    s.save(
        "recount",
        t,
        b,
        articles=len(records),
        intervals=checks,
        maximum_error=maximum,
        timing_error=seconds,
        decision=verdict,
        transitions=transitions(records),
        ledger=source["ledger"],
        checked=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
