"""Evaluate the detached-competitor bound on the post-freeze spatial projections."""

from collections import Counter
from zipfile import ZipFile
from statistics import mean
import math
import sys
import numpy as np
from . import study as s, grade as g, emit
from .study import c

KERNEL = "bdde094d33ef53efd45d1f0fbd01a13487198060a3972cb8b0de4abd0a231b7c"
PLAN = "e0d2dc45d6f2b9137ab958a55427a429c261eaff5fa889978e3f8bcd2947004a"
LOG = "separation.jsonl.gz"


def evaluate(scores, direct, valid, order, gold):
    assert len(scores) == len(direct) == len(valid)
    assert valid.any() and np.isfinite(scores).all()
    ids = list(map(int, np.flatnonzero(valid)))
    assert set(order) == set(ids) and len(order) == len(ids) and gold.issubset(ids)
    assert not scores[~direct].any()
    null = {j for j in ids if not direct[j]}
    connected = sorted([j for j in ids if direct[j]], key=lambda i: (-scores[i], i))
    pos = [j for j in connected if scores[j] > 0]
    mid = sorted(null.union(j for j in connected if scores[j] == 0))
    neg = [j for j in connected if scores[j] < 0]
    assert pos + mid + neg == order
    sparse = len(pos) >= 5
    if sparse:
        assert connected[:5] == order[:5]
    peak = max(0.0, float(np.max(scores[valid])))
    one = math.exp(-peak)

    def exp(j):
        return math.exp(float(scores[j]) - peak)

    actual = math.fsum(map(exp, ids))
    corrected = math.fsum([len(null) * one, math.fsum(map(exp, connected))])
    assert actual > 0 and math.isclose(actual, corrected, rel_tol=2.0e-15, abs_tol=0)
    lost = len(null) * one / actual
    mass = math.fsum(map(exp, gold)) / actual if gold else None
    upper = None
    if gold and gold.issubset(null):
        upper = len(gold) / len(null)
        assert mass <= upper + 2.0e-15 and math.isclose(
            lost * upper, mass, abs_tol=2.0e-15
        )
    return dict(
        valid=len(ids),
        connected=len(connected),
        positives=len(pos),
        detached=len(null),
        sparse=sparse,
        difference=abs(actual - corrected) / actual,
        lost=lost,
        detached_first=order[0] in null,
        detached_five=len(set(order[:5]) & null),
        gold=len(gold),
        gold_links=len(gold - null),
        upper=upper,
        mass=mass,
        hit5=bool(set(order[:5]) & gold),
    )


def records(run, result):
    credits = iter(s.rows(result, g.CREDIT))
    with ZipFile(s.file(run, emit.PIXELS)) as z:

        def get(k):
            buf = z.read(k)
            assert c.digest(buf) == k
            return buf

        for case, path, questions, doc in g.corpus(run):
            valid = np.asarray([v["error"] is None for v in doc["regions"]], dtype=bool)
            for i, q in enumerate(questions):
                scored = next(credits)
                assert scored["question"] == q["key"] and scored["id"] == case["id"]
                rec = dict(id=case["id"], key=q["key"])
                cell = doc["requests"][i] if doc["requests"] else None
                if not cell or cell["error"]:
                    yield dict(**rec, status="no_result")
                    continue
                trial = cell["arms"]["link"]
                s0 = np.frombuffer(get(trial["values"]), "<f8")
                mask = np.frombuffer(get(cell["direct"]), "u1")
                assert (mask <= 1).all()
                direct = mask.astype(bool)
                order = [x["location"] for x in trial["order"]]
                row = scored["grades"]["anchor"]
                good = {j for a in row["answers"] for j in a["sites"]}
                item = evaluate(s0, direct, valid, order, good)
                assert item["hit5"] == row["methods"]["link"]["hit5"]
                if not good:
                    status = "no_site"
                elif item["gold_links"]:
                    status = "reachable_by_links"
                else:
                    status = "detached_only"
                yield dict(**rec, status=status, **item)
    assert next(credits, None) is None


def main(pin):
    t, b = s.begin(
        "separation",
        s.R / "separation.py",
        s.R / "grade.py",
        s.R / "emit.py",
        c.check(s.path("check"), pin),
        c.check(s.A / "kernel.json", KERNEL),
        c.check(s.A / "detached.md", PLAN),
        "research/formal/ArticleInteraction.lean",
    )
    check = s.read("check", pin)
    assert check["verified"]
    result = s.read("result", check["result"])
    run = g.checked(result["seal"])
    files = {LOG: c.rows(s.W / LOG, records(run, result))}
    data = list(c.consume(s.W / LOG, files[LOG]))
    assert len(data) == 198
    observed = [d for d in data if d["status"] != "no_result"]
    stats = Counter(d["status"] for d in data)
    assert (
        stats["detached_only"] + stats["reachable_by_links"]
        == result["groups"]["anchor"]["anchored"]
    )

    def avg(data, name):
        return mean(v[name] for v in data) if data else None

    cohorts = {}
    for tag in ("detached_only", "reachable_by_links"):
        selected = [d for d in observed if d["status"] == tag]
        cohorts[tag] = dict(
            n=len(selected),
            hit5=sum(v["hit5"] for v in selected),
            mean_mass=avg(selected, "mass"),
            mean_upper=avg(selected, "upper") if tag == "detached_only" else None,
        )
    total = {
        k: sum(v[k] for v in observed)
        for k in (
            "valid",
            "connected",
            "detached",
            "positives",
            "sparse",
            "detached_first",
            "detached_five",
        )
    }
    s.finish(
        "separation",
        t,
        b,
        questions=len(data),
        responses=len(observed),
        none=sum(v["connected"] == 0 for v in observed),
        totals=total,
        files=files,
        check=pin,
        classes=stats,
        groups=cohorts,
        mean_omitted=avg(observed, "lost"),
        largest_error=max((v["difference"] for v in observed), default=None),
    )


if __name__ == "__main__":
    main(sys.argv[1])
