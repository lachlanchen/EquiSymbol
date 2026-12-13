"""Assess full-order discrimination from the two serialized score streams without model code."""

from __future__ import annotations
import math
import sys
import time
from collections import Counter, defaultdict
import itertools

import numpy as np
from research.stream_choice_cycles import PREP, HOME, PUB, file
from research.stream_choice_roster import HEADER, GOLD
from research.stream_exam_kit import sha, read, write, load_rows
from research.emit_stream_inline import cpu, receipt

BOTH = ("ordinary", "minimind3")


def evaluate(q, variants, gold, expected):
    n = gold["n"]
    assert len(variants) == n and n >= 2
    first = []
    answers = gold["keys"]
    costs = [[] for _ in range(n)]
    words = [[] for _ in range(n)]
    ties = 0
    mass = []
    labels = []
    full = True
    for order, v in enumerate(variants):
        p = next(q)
        assert p["i"] == v["i"] == gold["index"] and p["order"] == v["order"] == order
        assert p["options"] == n and len(v["scores"]) == n and p["content"] == v["content"]
        if p["lost"]:
            full = False
        candidates = list(range(n))
        candidates = candidates[order:] + candidates[:order]
        score = []
        for original, (w, e) in zip(candidates, v["scores"], strict=True):
            assert w >= 0 and e >= 0 and math.isfinite(w + e)
            costs[original].append(w + e)
            words[original].append(w)
            score.append(w + e)
        mass.append(math.fsum(math.exp(-b) for b in score))
        assert mass[-1] <= 1.00001
        pick = score.index(min(score))
        labels.append(pick)
        first.append(candidates[pick])
        ties += score.count(min(score)) > 1
    old = [int(a in answers) for a in first]
    reported = dict(
        original=old[0],
        rotation=old[1],
        original_first=int(not labels[0]),
        rotation_first=int(not labels[1]),
        original_word=first[0],
        rotated_word=first[1],
        both=old[0] * old[1],
        stable=int(len(set(first)) == 1),
        all=int(all(old)),
        order_ties=ties,
    )
    for tag, values in [("joint", costs), ("spelling", words)]:
        c = [math.fsum(v) / n for v in values]
        lowest = min(c)
        choice = c.index(lowest)
        reported[tag] = int(choice in answers)
        reported[tag + "_tie"] = int(c.count(lowest) > 1)
        reported[tag + "_first"] = int(choice == 0)
        if tag == "joint":
            reported["index"] = choice
            reported["margin"] = sorted(c)[1] - lowest
    assert reported == {k: v for k, v in expected.items() if k != "mass"}
    d = abs(math.fsum(mass) / n - expected["mass"])
    assert d < 1e-14
    return full, d


def group_ci(rows, expected):
    # Accumulate signed changes in dictionaries, sampling complete clusters.
    pool = defaultdict(Counter)
    for r in rows:
        a, b = [r["values"][k] for k in BOTH]
        pool[r["group"]].update(
            n=1,
            ordinary=a["joint"] - a["original"],
            minimind3=b["joint"] - b["original"],
            model=a["joint"] - b["joint"],
            single=a["original"] - b["original"],
        )
    keys = sorted(pool)
    assert len(keys) == expected["units"]
    table = np.array([[pool[g][k] for g in keys] for k in ("n", *expected["paired"])], dtype=np.int32)
    rng = np.random.default_rng(523121)
    values = []
    for offset in range(0, 10000, 50):
        sampled = rng.choice(len(keys), size=(50, len(keys)), replace=True)
        den = table[0][sampled].sum(axis=1)
        values.append(np.column_stack([column[sampled].sum(1) / den for column in table[1:]]))
    lo, hi = np.percentile(np.vstack(values), [2.5, 97.5], axis=0)
    for i, (_, out) in enumerate(expected["paired"].items()):
        assert table[i + 1].sum() == out["wins"] - out["losses"] and out["delta"] == (
            out["wins"] - out["losses"]
        ) / len(rows)
        assert np.allclose(out["ci95"], [lo[i], hi[i]], rtol=0, atol=1e-14)
    return len(lo)


def verify(rows, expected):
    assert len(rows) == expected["n"]
    assert abs(expected["mean_chance"] - math.fsum(x["chance"] for x in rows) / len(rows)) < 1e-12
    for arm in BOTH:
        v = [w["values"][arm] for w in rows]
        for key, value in expected["counts"][arm].items():
            if key == "mass":
                check = math.fsum(r["mass"] for r in v) / len(v)
            elif key == "median_mass":
                check = float(np.median([r["mass"] for r in v]))
            elif key == "near":
                check = sum(r["margin"] < 0.001 for r in v)
            else:
                check = sum(r[key] for r in v)
            assert value == check
    return group_ci(rows, expected)


def run(pin):
    t = time.perf_counter()
    machine = cpu()
    outcome = PUB / "result.json"
    out = PUB / "verification.json"
    assert __debug__ and sha(outcome) == pin and not out.exists()
    result = read(outcome)
    assert sha(PUB / "freeze.json") == result["freeze"]
    frozen = read(PUB / "freeze.json")
    assert sha(PREP) == frozen["settings"]["preparation"]
    prep = read(PREP)
    details = iter(load_rows(HOME / "grades.jsonl.gz", result["private"]))
    gold = iter(load_rows(GOLD, read(HEADER)["truth"]))
    intervals = 0
    questions = 0
    mass = 0
    pairs = 0
    orders = 0
    seen = {}
    for category, metrics in result["sets"].items():
        n = metrics["all"]["n"]
        sample = list(itertools.islice(details, n))
        pub = list(itertools.islice(gold, n))
        complete = [True] * n
        for arm in BOTH:
            bill = frozen["arms"][arm]["tasks"][category]
            a = prep["systems"][arm]["data"][category]["requests"]
            ask = iter(load_rows(file(category, arm), a))
            numbers = iter(
                load_rows(HOME / "scores" / (arm + "-" + category + ".jsonl.gz"), bill["file"])
            )
            for i, (row, label) in enumerate(zip(sample, pub, strict=True)):
                assert row["i"] == i == label["index"] and row["group"] == label["group"]
                assert (
                    row["test"] == category == label["collection"]
                    and row["chance"] == len(label["keys"]) / label["n"]
                )
                choices = list(itertools.islice(numbers, label["n"]))
                full, d = evaluate(ask, choices, label, row["values"][arm])
                complete[i] &= full
                orders += len(choices)
                pairs += len(choices) ** 2
                mass = max(mass, d)
            assert next(ask, None) is None and next(numbers, None) is None
        assert complete == [r["full"] for r in sample]
        intervals += verify(sample, metrics["all"]) + verify(
            [r for r in sample if r["full"]], metrics["common"]
        )
        questions += len(sample)
        seen[category] = len(sample)
        print(category, len(sample), round(time.perf_counter() - t, 3), flush=True)
    assert next(details, None) is None and next(gold, None) is None
    for arm in BOTH:
        assert all(
            abs(
                math.fsum(v["all"]["counts"][arm][k] / v["all"]["n"] for v in result["sets"].values())
                / len(seen)
                - value
            )
            < 1e-14
            for k, value in result["macro"][arm].items()
        )
    write(
        out,
        dict(
            result=pin,
            checker=sha(__file__),
            questions=questions,
            sets=seen,
            intervals=intervals,
            variants=orders,
            attempts=pairs,
            max_abs_mass=mass,
            cost=receipt(machine, t),
        ),
    )
    print("verified", sha(out), intervals, orders, pairs)


if __name__ == "__main__":
    run(*sys.argv[1:])
