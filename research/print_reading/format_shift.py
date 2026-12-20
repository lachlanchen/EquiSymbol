"""Recount the same two images with and without the requested answer format.

Descriptive follow-up. No model calls, text access, reranking or selection.
"""

from collections import Counter, defaultdict
from pathlib import Path
import sys
import numpy as np

from research.visual_dialogue import common as c


E = c.BASE / "print-reading"
W = c.HOME / "print-reading"
VIEWS = ("photo", "marks", "together", "choice", "typed")
GROUPS = ("en", "zh", "science")
SEED, REPEATS = 1200388, 10000


def count(pairs, method, grade):
    t = Counter()
    for x, y in pairs:
        a, b = (int(z["scores"][method][grade]) for z in (x, y))
        t["plain"] += a
        t["second"] += b
        t["both"] += a * b
        t["only_plain"] += a * (1 - b)
        t["only_second"] += (1 - a) * b
        t["neither"] += (1 - a) * (1 - b)
    t["changes"] = t["only_plain"] + t["only_second"]
    assert t["plain"] + t["second"] == 2 * t["both"] + t["changes"]
    assert t["both"] + t["changes"] + t["neither"] == len(pairs)
    return dict(t)


def changes(pairs, field, ix):
    ok = {
        k: np.array(
            [all(x["scores"][k][field] for x in p) for p in pairs], dtype=np.int8
        )
        for k in VIEWS
    }
    y = ok["choice"] - ok["photo"]
    ci = np.quantile(y[ix].mean(axis=1), [0.025, 0.975])
    return dict(
        n=len(y),
        gains=int(sum(y > 0)),
        losses=int(sum(y < 0)),
        mean=float(y.mean()),
        ci95=ci.tolist(),
    )


def summarize(pairs, main, chosen):
    n = len(pairs)
    draw = np.random.default_rng(SEED).integers(0, n, (REPEATS, n))
    result = {}
    for field in ("hit", "loose"):
        by = {k: count(pairs, k, field) for k in VIEWS}
        match = changes(pairs, field, draw)
        if field == "hit":
            assert {k: v["both"] for k, v in by.items()} == main["joint"]["exact"]
            assert match == main["joint"]["paired"]["choice-photo"]
        for k, p in by.items():
            assert all(
                p[t] == main[t]["metrics"][k][field] for t in ("plain", "second")
            )
        result[field] = dict(scores=by, contrast=match)
    result["by_collection_from_fit"] = chosen
    result["format"] = {}
    for method in VIEWS:
        records = [x["scores"][method] for p in pairs for x in p]
        result["format"][method] = dict(
            strict_only=sum(1 for r in records if r["hit"] and not r["loose"]),
            relaxed_only=sum(1 for r in records if not r["hit"] and r["loose"]),
            refused_or_incomplete=sum(not r["valid"] for r in records),
            preceding_work=sum(bool(r["working"]) for r in records),
        )
    result["choice_uses"] = dict(Counter(x["decision"] for p in pairs for x in p))
    return result


def audit(primary, independent):
    start = c.start()
    scores = c.read(E / "result.json", primary)
    checks = c.read(E / "wording.json", independent)
    assert checks["main"] == primary and scores["freeze"] == checks["freeze"]
    hold = c.read(E / "freeze-held.json", scores["freeze"])
    selection = c.read(E / "decision.json", hold["choices"])
    learn = c.read(E / "fit.json", selection["fit"])
    pool = defaultdict(lambda: defaultdict(dict))
    rows = list(c.consume(W / "outcomes.jsonl.gz", scores["scores"]))
    assert len(rows) == scores["n"] == 3019
    for row in rows:
        g = row["group"]
        if g not in GROUPS:
            continue
        images = pool[g][row["id"]]
        assert (
            row["view"] not in images
            and row["scores"]["choice"] == row["scores"][row["decision"]]
        )
        images[row["view"]] = row
    groups = {}
    for g in GROUPS:
        assert len(pool[g]) == 256
        pairs = []
        for v in pool[g].values():
            assert set(v) == {"plain", "second"}
            pairs.append((v["plain"], v["second"]))
        chosen = max(VIEWS[:3], key=lambda a: learn["counts"][g][a])
        groups[g] = summarize(pairs, scores["primary"][g], chosen)
    totals = {}
    for field in ("hit", "loose"):
        totals[field] = {
            m: sum(s[field]["scores"][m]["both"] for s in groups.values())
            for m in VIEWS
        }
        totals[field]["by_collection_from_fit"] = sum(
            s[field]["scores"][s["by_collection_from_fit"]]["both"]
            for s in groups.values()
        )
    receipt = dict(
        primary=primary,
        check=independent,
        scores=scores["scores"],
        fit=selection["fit"],
        source=c.sha(Path(__file__)),
        seed=SEED,
        repeats=REPEATS,
        groups=groups,
        totals=totals,
        cost=c.cost(start),
    )
    print(c.save(E / "format.json", receipt), totals)


if __name__ == "__main__":
    audit(*sys.argv[1:])
