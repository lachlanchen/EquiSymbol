"""Recompute page ranks, two-path signs and complete answers using local records."""

from collections import Counter
import sys
import unicodedata

import numpy as np

from research.visual_dialogue import common as c
from . import grade, seal, study as s


def expected(current, gold, lib):
    def norm(x):
        if lib == "book":
            return " ".join(unicodedata.normalize("NFKC", x).casefold().split())
        return "".join(x.split())

    value = current["record"]["text"]
    return bool(
        current["record"]["stop"] in c.STOP
        and value
        and norm(value)
        and norm(value) in {norm(x) for x in gold}
    )


def decide(x):
    q = x["dense"]["scores"]
    p = x["packed"]["scores"]
    y = x["certificate"]
    i = int(np.argmax(q))
    da, db = sorted(q, reverse=True)[:2]
    h = p[i]
    rival = max(p[:i] + p[i + 1 :])
    if h <= rival or da <= db:
        return False
    # At the endpoint of the first witness's interval, the second must
    # already dominate. Make both comparisons by exact cross multiplication.
    a = da - db
    c1 = max(0, rival - y["u"])
    return (h - rival) * a > (db - y["v"]) * c1


def main(pin):
    t = s.begin("recount")
    score = s.read("result", pin)
    release = s.read("sealed", score["sealed"])
    record = s.read("write", release["write"])
    bind = score["bindings"] | s.bind(s.path("result"), s.R / "recount.py")
    ranks, packets = seal.replay(record)
    given = grade.prior()
    original = grade.references()
    checks = list(c.consume(grade.GRADE, score["ledger"]))
    assert len(checks) == len(packets) == 640
    report = {}
    tests = {}
    for row in checks:
        key = row["pair"], row["slot"]
        source, answer = packets[key]
        i = source["original"]
        entry, ref = original[i]
        prior = given[i]
        assert entry["id"] == ref["id"] == answer["id"] == prior["id"] == row["id"]
        assert answer["packet"] == row["answer"] and prior["packet"] == row["prior"]
        x = ranks[key]
        k = x["index"]
        lib = row["library"]
        d = {}
        for arm in s.READERS:
            a = np.array(x[arm]["scores"])
            pos = int(1 + (a > a[k]).sum() + (a[:k] == a[k]).sum())
            assert row["rank"][arm]["rank"] == pos
            d[arm] = pos
            d["ties/" + arm] = int((a == max(a)).sum() > 1)
        d["cert"] = int(decide(x))
        assert bool(d["cert"]) == row["certificate"]
        d["same"] = int(
            np.argmax(x["dense"]["scores"]) == np.argmax(x["packed"]["scores"])
        )
        d["written"] = int(expected(answer, ref["answers"], lib))
        d["correct"] = int(expected(prior, ref["answers"], lib))
        d["joint"] = int(d["written"] and d["packed"] == 1)
        for field in ("correct", "written", "joint"):
            assert d[field] == row[field]
        for group in (lib, "pooled"):
            table = report.setdefault(group, {})
            assert key not in table
            table[key] = d
    rng = np.random.Generator(np.random.PCG64(1200783))
    arrays = {k: np.zeros(10000, dtype=np.int64) for k in s.READERS[1:]}
    for lib in (*s.FAMILIES, "pooled"):
        rows = report[lib]
        tab = score["libraries"][lib]
        pairs = sorted({i for i, j in rows})
        assert len(rows) == 2 * len(pairs) == tab["queries"]
        assert tab["certified"] == sum(x["cert"] for x in rows.values())
        assert tab["dense_agree"] == sum(x["same"] for x in rows.values())
        pair_table = {}
        for arm in (*s.READERS, "correct", "joint", "written"):
            v = tab["measures"][arm]
            ranks = [x[arm] for x in rows.values()]
            both = [int(rows[i, 0][arm] == rows[i, 1][arm] == 1) for i in pairs]
            pair_table[arm] = np.array(both)
            assert ranks.count(1) == v["hit"] and sum(both) == v["pairs"]
            if arm in s.READERS:
                assert sum(1 for j in ranks if j <= 5) == v["first5"]
                assert abs(np.mean(1 / np.asarray(ranks)) - v["mrr"]) < 1.0e-12
                assert sum(x["ties/" + arm] for x in rows.values()) == v["ties"]
        tests[lib] = {k: int(v.sum()) for k, v in pair_table.items()}
        if lib != "pooled":
            n = len(pairs)
            draws = rng.integers(0, n, size=n * 10000)
            for other, dst in arrays.items():
                delta = pair_table["packed"] - pair_table[other]
                dst += delta[draws].reshape(-1, n).sum(axis=1)
    for other, arr in arrays.items():
        target = score["paired"]["packed-" + other]
        t0 = tests["pooled"]
        a, b = np.percentile(arr, [2.5, 97.5]) / 320.0
        assert abs(target["lower"] - a) < 1.0e-14 and abs(target["upper"] - b) < 1.0e-14
        assert abs((t0["packed"] - t0[other]) / 320 - target["mean"]) < 1.0e-14
    assert score["retrieval_pass"] == all(
        np.percentile(arr, 2.5) / 320 > (-0.05 if k == "dense" else 0)
        for k, arr in arrays.items()
        if k != "other"
    )
    assert score["joint_pass"] == all(
        tests[k]["correct"] > 0 and 2 * tests[k]["joint"] >= tests[k]["correct"]
        for k in s.FAMILIES
    )
    s.publish(
        "recount",
        t,
        bind,
        result=pin,
        passed=True,
        cases=len(packets),
        pairs=tests,
        paths=len(packets) * len(s.READERS),
        compared_replies=2 * len(packets),
        intervals=len(arrays),
        stops=dict(Counter(r[1]["record"]["stop"] for r in packets.values())),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
