"""Score the restricted policy at the original operating points."""

from collections import Counter, defaultdict
import sys
import numpy as np
from research.answer_address import grade
from . import study as s, project
from .study import c, orig

OPTIONS = ("old", "page", "paired")
TRIALS = 10000


def compare(pack, d, review):
    changes = Counter()
    for a, z, v in zip(
        s.rows(pack, "decisions.gz"),
        orig.rows(d, "decisions.gz"),
        orig.rows(review, grade.LEDGER),
        strict=True,
    ):
        assert all(a[k] == z[k] == v[k] for k in ("corpus", "id", "i", "view", "group"))
        w = v["page"]
        if "error" in a:
            assert w["status"] == "failed"
            changes["failed"] += 1
            new = w
        else:
            candidate = a["answer"]
            if candidate["response"] is None:
                em = int(not v["positive"] and v["view"] != "moved")
                new = dict(em=em, f1=float(em), status="decline")
                key = (
                    ("right" if w["em"] else "wrong")
                    + "_to_"
                    + ("right" if new["em"] else "wrong")
                )
                changes["held" if w["status"] == "decline" else key] += 1
            else:
                assert candidate["response"] == z["parts"]["page"]["response"]
                expected = candidate["response"]["output"]["packet"]
                assert (
                    w["packet"] == expected
                    and w["status"] == candidate["response"]["operation"]
                )
                new = w
                changes["retained"] += 1
        yield dict(v, paired=new)
    totals.update(changes)


totals = {}


def group(rows, control):
    per = defaultdict(list)
    for a in rows:
        per[a["group"]].append(a)
    data = []
    for key, block in per.items():
        stats = [len(block), sum(a["positive"] for a in block)]
        for k in OPTIONS:
            stats.extend(
                [
                    sum(a[k]["em"] for a in block),
                    int(all(a[k]["em"] == 1 for a in block)),
                    sum(
                        a["positive"] * (a[k]["em"] - control[a["id"]][k]["em"])
                        for a in block
                    )
                    if control
                    else 0,
                ]
            )
        data.append(stats)
    return np.array(data, dtype=np.int64)


def summary(data, k):
    return dict(
        n=len(data),
        positive=sum(z["positive"] * z[k]["em"] for z in data),
        negative=sum((not z["positive"]) * z[k]["em"] for z in data),
        hits=sum(z[k]["em"] for z in data),
        f1=sum(z[k]["f1"] for z in data) / len(data),
        actions=dict(Counter(z[k]["status"] for z in data)),
    )


def measure(rows, moved, rng, draws=TRIALS):
    support = {z["id"]: z for z in moved}
    assert not moved or len(rows) == len(support)
    data = group(rows, support)
    n = len(data)
    sampled = [data.sum(0)[None]]
    for j in range(0, draws, 100):
        choice = rng.integers(n, size=(min(100, draws - j), n))
        sampled.append(data[choice].sum(1))
    x = np.vstack(sampled)
    results = dict(groups=n, n=len(rows), positives=int(x[0, 1]))
    for i, k in enumerate(OPTIONS):
        stats = summary(rows, k)
        stats["all_correct"] = int(x[0, 3 + i * 3])
        if support:
            stats["moved"] = summary(moved, k)
            d = x[:, 4 + i * 3] / x[:, 1]
            stats["sensitivity"] = grade.interval(d[0], d[1:])
        if k != "paired":
            d = (x[:, 8] - x[:, 2 + i * 3]) / x[:, 0]
            z = (x[:, 9] - x[:, 3 + i * 3]) / n
            stats["paired_minus"] = grade.interval(d[0], d[1:])
            stats["paired_minus_both"] = grade.interval(z[0], z[1:])
        results[k] = stats
    return results


def assess(rows, draws=TRIALS):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    batches = defaultdict(list)
    for row in rows:
        batches[row["corpus"], row["view"]].append(row)
    results = {}
    checks = {}
    for name in grade.PANELS:
        r = measure(batches[name, "pictured"], batches[name, "moved"], rng, draws)
        results[name] = r
        checks[name + "_retained"] = (
            100 * (r["paired"]["hits"] - r["old"]["hits"]) >= -3 * r["n"]
        )
        checks[name + "_sensitivity"] = r["paired"]["sensitivity"]["low"] > 0
        if name != "drop":
            assert r["n"] == 2 * r["positives"] == 2 * r["groups"]
            checks[name + "_refusal"] = r["paired"]["negative"] * 2 >= r["positives"]
            checks[name + "_quotes"] = (
                10 * r["paired"]["positive"] >= 9 * r["page"]["positive"]
            )
            checks[name + "_both"] = r["paired"]["all_correct"] >= r["page"][
                "all_correct"
            ] + int(name == "en")
    r = measure(batches["drop", "typed"], [], rng, draws)
    results["typed"] = r
    checks["typed"] = 100 * r["paired"]["hits"] >= 65 * r["n"]
    return results, dict(gates=checks, optional=all(checks.values()))


def main(pin):
    t, b = s.begin("result", s.R / "grade.py", s.R / "project.py", orig.R / "grade.py")
    packet = s.read("projection", pin)
    review, d = project.archived()
    assert packet["previous"] == s.BASE
    rows = list(compare(packet, d, review))
    assert len(rows) == sum(totals.values()) == 11310
    ledger = c.rows(s.W / "outcomes.gz", rows)
    scores, decision = assess(rows)
    for name, r in scores.items():
        print(
            name,
            r["paired"]["hits"],
            r["paired"]["all_correct"],
            r["paired"]["negative"],
            flush=True,
        )
    print(decision, flush=True)
    s.finish(
        "result",
        t,
        b,
        verified=True,
        files={"outcomes.gz": ledger},
        projection=pin,
        fit=packet["fit"],
        scores=scores,
        decision=decision,
        seed=s.SEED,
        trials=TRIALS,
        changes=totals,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
