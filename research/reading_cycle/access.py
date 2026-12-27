"""Check repeated question stems and paired access to evidence from sealed outcomes."""

from collections import Counter
from itertools import chain, product
import sys

import numpy as np
from . import study as a, reserve, grade
from .study import c, w

PLAN = "bf726e868e6d33e81d2105d0f168374188974ceb2e328f863e1d8b1ceeaff286"
HISTORY = "c0888e633abb4daac18448261b705c2abc8d261c964adba851e19f6aa2312589"
ROUTES = ("normal", "no_question", "no_passage")


def classify(d):
    """Rebuild the exact normalized question sets used before scheduling."""
    prior = w.read("roster", HISTORY)
    files = {
        k: c.check(p, d["bindings"][str(p)])
        for k, p in (
            ("dev", c.HOME / "candidate-feedback/dev_zh.txt"),
            ("train", a.W / "train_zh.txt"),
        )
    }
    stems = {
        q
        for _, q in chain(
            reserve.history(files),
            reserve.earlier(files["train"]),
            reserve.prior.training(prior),
        )
    }
    rows = list(c.consume(a.W / "test.gz", d["files"]["test.gz"]))
    by_id = {r["id"]: reserve.seen.normal(r["fields"][1]) for r in rows}
    fresh = {k: v not in stems for k, v in by_id.items()}
    assert len(rows) == len(fresh) == d["testing"] == 1389
    assert d["question_reuse"]["test"] == dict(
        stems=len(set(by_id.values())),
        fresh=sum(fresh.values()),
        earlier_or_opposite=len(rows) - sum(fresh.values()),
    )
    return fresh


def accessor(arm, v):
    return arm if v == "normal" else arm + "_" + v


def replies(rows):
    assert len({r["doc"] for r in rows}) == len(rows)
    reports = {}
    flags = {}
    for arm in a.ARMS:
        seen = Counter()
        exact = Counter()
        dropped = Counter()
        prints = Counter()
        strict = 0
        triple = ["".join(map(str, b)) for b in product(range(2), repeat=3)]
        for r in rows:
            assert len(r["views"]) == 2
            counts = []
            for code in ROUTES:
                k = accessor(arm, code)
                both = [view[k] for view in r["views"]]
                chosen = sum(int(t["exact"]) for t in both)
                assert (chosen == 2) == r["hits"][k]
                counts.append(chosen)
                exact[code] += chosen == 2
                prints[code] += chosen
                dropped[code] += sum(t["stop"] != "complete" for t in both)
                flags.setdefault(k, []).append(int(chosen == 2))
            strict += counts == [2, 0, 0]
            seen["".join(str(int(i == 2)) for i in counts)] += 1
        assert sum(seen.values()) == len(rows) and strict <= seen["100"]
        reports[arm] = dict(
            solved=exact,
            single=prints,
            incomplete=dropped,
            strict=strict,
            patterns={k: seen[k] for k in triple},
        )
    return reports, {k: np.asarray(v, np.int64) for k, v in flags.items()}


def summary(rows):
    reports, flags = replies(rows)
    vectors = {}
    for k in a.ARMS:
        for mode in ROUTES[1:]:
            tag = k + "-" + accessor(k, mode)
            vectors[tag] = flags[k] - flags[accessor(k, mode)]
    for k in a.ARMS[:-1]:
        vectors["cycle-" + k] = flags["cycle"] - flags[k]
        for mode in ROUTES[1:]:
            vectors["cycle-" + k + "-difference-" + mode] = vectors["cycle-" + k] - (
                flags[accessor("cycle", mode)] - flags[accessor(k, mode)]
            )
    n = len(rows)
    rng = np.random.Generator(np.random.PCG64(grade.SEED))
    # Each row is a distinct document. One vector contains every paired contrast.
    matrix = np.stack(list(vectors.values()), axis=1)
    sums = np.empty((grade.N, len(vectors)), np.int64)
    for i in range(0, grade.N, 25):
        ix = rng.integers(n, size=(25, n))
        weights = np.bincount(
            (ix + np.arange(25)[:, None] * n).ravel(), minlength=n * 25
        ).reshape(25, n)
        sums[i : i + 25] = weights @ matrix
    bounds = np.quantile(sums / n, [0.025, 0.975], axis=0)
    contrasts = {}
    for j, (key, v) in enumerate(vectors.items()):
        contrasts[key] = dict(
            estimate=float(v.mean()),
            counts=int(v.sum()),
            limits=bounds[:, j].tolist(),
            frequencies=[int((v == x).sum()) for x in (-2, -1, 0, 1, 2)],
        )
    return dict(n=n, readers=reports, contrasts=contrasts)


def verified(report, section):
    assert report["n"] == section["n"] == section["groups"]
    for arm, row in report["readers"].items():
        for mode in ROUTES:
            spec = section["models"][accessor(arm, mode)]
            assert spec["solved"] == row["solved"][mode]
            assert spec["singles"] == row["single"][mode]
            assert (
                sum(v for k, v in spec["status"].items() if k != "complete")
                == row["incomplete"][mode]
            )
    checked = 0
    for tag, pair in report["contrasts"].items():
        if "-difference-" in tag:
            continue
        s = section["paired"][tag]
        assert (
            pair["estimate"] == s["delta"]
            and pair["counts"] == s["gains"] - s["losses"]
        )
        np.testing.assert_allclose(pair["limits"], s["ci"], rtol=0, atol=1e-13)
        checked += 1
    assert checked == 11
    return checked


def main(pin):
    note = c.check(a.A / "evidence-use.md", PLAN)
    t, bound = a.begin(
        "access",
        note,
        a.R / "access.py",
        a.R / "grade.py",
        a.R / "reserve.py",
        w.path("roster"),
        a.path("recount"),
        a.path("result"),
        a.path("write"),
        a.path("seal"),
        a.path("roster"),
    )
    closure = a.read("recount", pin)
    assert closure["verified"] and closure["matched"] == 78000
    final = a.read("result", closure["result"])
    write = a.read("write", a.read("seal", final["seal"])["write"])
    plan = a.read("roster", write["sources"]["logic"])
    assert (grade.SEED, grade.N) == (final["seed"], final["draws"])
    fresh = classify(plan)
    rows = [
        r
        for r in c.consume(a.W / "outcomes.gz", final["rows"])
        if r["section"] == "test"
    ]
    assert {r["id"] for r in rows} == set(fresh)
    total = summary(rows)
    comparisons = verified(total, final["sections"]["test"])
    split = {
        "fresh": summary([r for r in rows if fresh[r["id"]]]),
        "reused": summary([r for r in rows if not fresh[r["id"]]]),
    }
    for k, v in total["contrasts"].items():
        assert sum(s["contrasts"][k]["counts"] for s in split.values()) == v["counts"]
    for k, v in total["readers"].items():
        assert sum(s["readers"][k]["strict"] for s in split.values()) == v["strict"]
        for group in ("patterns", "solved", "single", "incomplete"):
            for name, val in v[group].items():
                assert sum(s["readers"][k][group][name] for s in split.values()) == val
    print(
        "Questions",
        {k: s["n"] for k, s in split.items()},
        "checks",
        comparisons,
        flush=True,
    )
    a.emit(
        "access",
        t,
        bound,
        recount=pin,
        report=total,
        split=split,
        checks=comparisons,
        seed=grade.SEED,
        draws=grade.N,
        primary=False,
        ordering=ROUTES,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
