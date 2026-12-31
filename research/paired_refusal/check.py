"""Recompute the vetoes and both passage-resampled comparisons by frequencies."""

from collections import Counter
import math
import sys
import numpy as np

from research.answer_address import grade as earlier
from . import study as s, project
from .study import orig

TRIALS = 10000


def redo(prev, observation, projection, cuts):
    assert all(
        prev[k] == observation[k] == projection[k]
        for k in ("corpus", "id", "group", "view", "i")
    )
    if prev.get("error"):
        assert (
            projection["error"] == prev["error"]
            and observation["page"]["status"] == "failed"
        )
        return observation["page"]
    before = prev["parts"]["page"]
    after = projection["answer"]
    a = before["gate"]
    x = after["gate"]
    cut = cuts[a["script"]]
    assert cut >= a["cutoff"]
    score = a["evidence"] + math.log(before["best"]["mass"])
    assert score == a["log_odds"]
    for k in before.keys() - {"gate", "response"}:
        assert before[k] == after[k]
    assert dict(a, cutoff=cut, declined=score < cut) == x
    if score >= cut:
        assert after["response"] == before["response"] and after["response"] is not None
        assert after["response"]["output"]["packet"] == observation["page"]["packet"]
        return observation["page"]
    assert after["response"] is None
    positive = observation["positive"]
    correct = int(observation["view"] == "pictured" and not positive)
    return dict(em=correct, f1=float(correct), status="decline")


def recount(rows, table, rng):
    store = {}
    for v in rows:
        store[v["id"], v["view"]] = v
    pairs = []
    by = {}
    for v in rows:
        if v["view"] == "moved":
            continue
        keys = v["group"]
        by.setdefault(keys, []).append(v)
        if v["view"] != "typed":
            moved = store[v["id"], "moved"]
            assert moved["group"] == v["group"] and moved["positive"] == v["positive"]
            pairs.append((v, moved))
    assert table["groups"] == len(by)
    keys = list(by)
    assert table["n"] == sum(len(x) for x in by.values())
    n = len(keys)
    y = []
    for key in keys:
        items = by[key]

        def hit(field):
            return sum(v[field]["em"] for v in items)

        def both(field):
            return int(hit(field) == len(items))

        def delta(field):
            return sum(
                (v[field]["em"] - store[v["id"], "moved"][field]["em"])
                for v in items
                if v["positive"] and pairs
            )

        y.append(
            [len(items), sum(v["positive"] for v in items), 1]
            + [f(k) for k in ("old", "page", "paired") for f in (hit, both, delta)]
        )
    y = np.array(y, dtype="float64")
    samples = [y.sum(0)]
    for j in range(0, TRIALS, 100):
        idx = rng.integers(n, size=(100, n))
        freq = np.bincount(
            (idx + np.arange(100)[:, None] * n).ravel(), minlength=100 * n
        ).reshape(100, n)
        samples.extend(freq @ y)
    v = np.array(samples).T
    diff = []

    def check(a, b):
        values = np.r_[a[0], np.quantile(a[1:], [0.025, 0.975])]
        diff.append(
            float(np.max(abs(values - [b[x] for x in ("delta", "low", "high")])))
        )

    for name, pos in (("old", 3), ("page", 6), ("paired", 9)):
        r = table[name]
        assert v[pos, 0] == r["hits"] and v[pos + 1, 0] == r["all_correct"]
        if pos != 9:
            check(v[9] / v[0] - v[pos] / v[0], r["paired_minus"])
            check(v[10] / n - v[pos + 1] / n, r["paired_minus_both"])
        if pairs:
            check(v[pos + 2] / v[1], r["sensitivity"])
        sets = [([p for pack in by.values() for p in pack], r)]
        if pairs:
            sets.append(([q for _, q in pairs], r["moved"]))
        for items, res in sets:
            assert len(items) == res["n"] and res["actions"] == dict(
                Counter(g[name]["status"] for g in items)
            )
            assert sum(g[name]["em"] for g in items if g["positive"]) == res["positive"]
            assert (
                sum(g[name]["em"] for g in items if not g["positive"])
                == res["negative"]
            )
            assert res["positive"] + res["negative"] == res["hits"]
            assert (
                abs(math.fsum(g[name]["f1"] for g in items) / len(items) - res["f1"])
                < 1e-12
            )
    return diff


def main(pin):
    t, b = s.begin(
        "verification", s.R / "grade.py", s.R / "project.py", s.R / "check.py"
    )
    receipt = s.read("result", pin)
    assert receipt["trials"] == TRIALS and receipt["seed"] == s.SEED
    raw = s.read("projection", receipt["projection"])
    fixed = s.read("fit", raw["fit"])
    old, d = project.archived()
    allrows = []
    for prev, o, projection, v in zip(
        orig.rows(d, "decisions.gz"),
        orig.rows(old, earlier.LEDGER),
        s.rows(raw, "decisions.gz"),
        s.rows(receipt, "outcomes.gz"),
        strict=True,
    ):
        assert dict(o, paired=redo(prev, o, projection, fixed["cuts"])) == v
        allrows.append(v)
    assert len(allrows) == 11310
    rng = np.random.default_rng(s.SEED)
    diff = []
    required = []
    for k in ("drop", "en", "zh", "typed"):
        group = [
            z
            for z in allrows
            if ("typed" if z["view"] == "typed" else z["corpus"]) == k
        ]
        val = receipt["scores"][k]
        diff.extend(recount(group, val, rng))
        n = val["n"]
        x = val["paired"]
        if k == "typed":
            required.append(x["hits"] >= 0.65 * n)
        else:
            required.extend(
                [
                    x["hits"] >= val["old"]["hits"] - 0.03 * n,
                    x["sensitivity"]["low"] > 0,
                ]
            )
            if k != "drop":
                required.extend(
                    [
                        x["negative"] >= n / 4,
                        x["positive"] >= 0.9 * val["page"]["positive"],
                        x["all_correct"] - val["page"]["all_correct"] >= int(k == "en"),
                    ]
                )
    assert max(diff) < 1e-12 and all(required) == receipt["decision"]["optional"]
    s.finish(
        "verification",
        t,
        b,
        verified=True,
        result=pin,
        rows=len(allrows),
        intervals=len(diff),
        drift=max(diff),
        optional=all(required),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
