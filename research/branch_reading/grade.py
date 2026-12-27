"""Read test indices only after both assignments and all packet checks close."""

import sys
from collections import Counter
import numpy as np

from . import release, study as b
from .study import c

SEED = 20270109
DRAWS = 10000
NAMES = release.ARMS


def closure(seal, timing):
    verified = b.read("seal", seal)
    v = b.read("timing", timing)
    assert v["write"] == verified["write"] and v["matched"] == 3 * 3 * 128
    x = b.read("write", v["write"])
    a, f = release.same(x["shared"], x["full"])
    plan = b.read("roster", x["roster"])
    assert a["course"] == x["course"] and a["course"] == f["course"]
    assert b.read("course", a["course"])["roster"] == x["roster"]
    assert v["roster"] == plan["clock"]
    assert x["views"] == verified["views"] == plan["requests"] * 2
    assert x["replies"] == sum(verified["checked"].values()) == x["views"] * len(NAMES)
    for name, pin in x["files"].items():
        c.check(b.W / name, pin)
    c.check(b.W / "visual.gz", verified["visual"])
    c.check(b.W / "times.gz", v["times"])
    return x, verified, plan, v


def evidence(x, verified, plan):
    rows = release.questions(x["roster"])
    draws = c.consume(b.W / "predictions.gz", x["files"]["predictions.gz"])
    proof = c.consume(b.W / "visual.gz", verified["visual"])
    # No gold file needed to collect the optical evidence.
    keys = c.consume(b.W / "private.gz", plan["files"]["private.gz"])
    for r, g in zip(rows, keys, strict=True):
        assert all(r[k] == g[k] for k in ("id", "doc"))
        target = g["index"]
        width = len(r["fields"]) - 2
        answer = r["fields"][2 + target]
        present = "".join(answer.split()) in "".join(r["fields"][0].split())
        views = []
        for face in (0, 1):
            y, p = next(draws), next(proof)
            assert y["id"] == r["id"] == p["id"] and y["face"] == p["face"] == face
            results = {}
            for k, z in y["arms"].items():
                sel = z["choice"]
                if sel is not None and k == "reverse":
                    sel = width - 1 - sel
                hits = sel == target
                ink = p["ink"][k]
                complete = z["stop"] == "complete"
                assert complete == (sel is not None) and (complete or not ink)
                results[k] = dict(
                    choice=sel,
                    correct=hits,
                    ink=ink,
                    exact=hits and ink,
                    stop=z["stop"],
                    tie=z["tie"],
                    cost=z["work"],
                    same=z["answer"] == y["arms"]["shared"]["answer"],
                )
            cross = {}
            ref = y["arms"]["shared"]
            for k in ("repeat", "reverse"):
                other = y["arms"][k]
                comparable = ref["choice"] is not None and other["choice"] is not None
                agree = (
                    comparable and results["shared"]["choice"] == results[k]["choice"]
                )
                tie = ref["tie"] or other["tie"]
                a = ref["scores"]
                d = other["scores"][::-1] if k == "reverse" else other["scores"]
                delta = (
                    max(abs(i - j) for i, j in zip(a, d, strict=True))
                    if comparable
                    else None
                )
                ordered = sorted(a, reverse=True)
                safe = comparable and ordered[0] - ordered[1] > 2 * delta
                assert not safe or agree
                cross[k] = dict(
                    equal=agree, comparable=comparable, tie=tie, safe=safe, error=delta
                )
            views.append(dict(arms=results, cross=cross))
        yield dict(
            id=r["id"],
            doc=r["doc"],
            genre=r["genre"],
            absent=not present,
            first=target == 0,
            choices=width,
            views=views,
            solved={k: all(v["arms"][k]["exact"] for v in views) for k in NAMES},
            selected={k: all(v["arms"][k]["correct"] for v in views) for k in NAMES},
        )
    assert next(draws, None) is next(proof, None) is None


def compare(rows):
    """Percentage intervals use a paired draw of entire article blocks."""
    groups = dict.fromkeys(r["doc"] for r in rows)
    lookup = {g: i for i, g in enumerate(groups)}
    counts = np.zeros((len(groups), 1 + len(NAMES)), dtype=np.int64)
    corr = np.asarray([[int(r["solved"][a]) for a in NAMES] for r in rows])
    np.add.at(
        counts,
        np.array([lookup[r["doc"]] for r in rows]),
        np.column_stack((np.ones(len(rows), dtype=np.int64), corr)),
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    batches = []
    for i in range(0, DRAWS, 100):
        samples = rng.integers(0, len(groups), size=(min(100, DRAWS - i), len(groups)))
        batch = counts[samples].sum(axis=1)
        batches.append((batch[:, 1:2] - batch[:, 2:]) / batch[:, :1])
    limits = np.quantile(np.concatenate(batches), [0.025, 0.975], axis=0)
    return {
        k: dict(
            delta=float((corr[:, 0] - corr[:, j]).mean()),
            gains=int(np.sum(corr[:, 0] > corr[:, j])),
            losses=int(np.sum(corr[:, 0] < corr[:, j])),
            ci=limits[:, j - 1].tolist(),
        )
        for j, k in enumerate(NAMES)
        if j
    }


def summary(rows):
    n = len(rows)
    if not n:
        return {"n": 0}
    v = [t for r in rows for t in r["views"]]
    checks = {}
    for k in ("repeat", "reverse"):
        pairs = [t["cross"][k] for t in v]
        ties = sum(z["tie"] for z in pairs)
        checks[k] = dict(
            views=2 * n,
            compared=sum(z["comparable"] for z in pairs),
            matches=sum(z["equal"] for z in pairs),
            ties=ties,
            clear=len(v) - ties,
            clear_matches=sum(z["equal"] and not z["tie"] for z in pairs),
            clear_mismatches=sum(not z["equal"] and not z["tie"] for z in pairs),
            tie_mismatches=sum(not z["equal"] and z["tie"] for z in pairs),
            proven=sum(z["safe"] for z in pairs),
            largest=max((z["error"] for z in pairs if z["comparable"]), default=None),
        )
    arms = {}
    for k in NAMES:
        a = [t["arms"][k] for t in v]
        arms[k] = dict(
            solved=sum(r["solved"][k] for r in rows),
            index_both=sum(r["selected"][k] for r in rows),
            each=[sum(r["views"][j]["arms"][k]["exact"] for r in rows) for j in (0, 1)],
            both_prints_agree=sum(
                r["views"][0]["arms"][k]["choice"] == r["views"][1]["arms"][k]["choice"]
                and r["views"][0]["arms"][k]["choice"] is not None
                for r in rows
            ),
            stops=dict(Counter(t["stop"] for t in a)),
            ties=sum(t["tie"] for t in a),
            ink_failures=sum(t["stop"] == "complete" and not t["ink"] for t in a),
            same_ink=sum(t["stop"] == "complete" and t["same"] for t in a),
            work=sum(t["cost"] for t in a),
        )
    return dict(
        n=n,
        articles=len({r["doc"] for r in rows}),
        arms=arms,
        checks=checks,
        shared_minus=compare(rows),
        first=sum(r["first"] for r in rows),
        expected_uniform_same=sum(1 / r["choices"] for r in rows),
        expected_uniform_fresh=sum(1 / r["choices"] ** 2 for r in rows),
        sizes=dict(Counter(str(r["choices"]) for r in rows)),
    )


def main(seal, timing):
    t, bindings = b.begin(
        "result",
        b.path("seal"),
        b.path("timing"),
        b.path("write"),
        b.path("roster"),
        b.R / "grade.py",
        b.R / "seal.py",
        b.R / "timing.py",
        b.R / "release.py",
    )
    x, verified, plan, v = closure(seal, timing)
    rows = list(evidence(x, verified, plan))
    assert len(rows) == plan["requests"]
    summaries = {
        "all": summary(rows),
        "absent": summary([z for z in rows if z["absent"]]),
        "present": summary([z for z in rows if not z["absent"]]),
    }
    for genre in ("d", "m"):
        summaries[genre] = summary([z for z in rows if z["genre"] == genre])
    a = summaries["all"]
    j = summaries["absent"]
    checks = a["checks"]
    comp = a["shared_minus"]
    limits = dict(
        size=all(summaries[k]["n"] >= 256 for k in ("d", "m")),
        accuracy=a["arms"]["shared"]["solved"] * 2 >= a["n"],
        unrestricted=comp["full"]["ci"][0] > -0.05,
        question=comp["no_question"]["ci"][0] > 0,
        reading=comp["both"]["ci"][0] > 0,
        inference=j["n"] > 0 and j["shared_minus"]["no_passage"]["ci"][0] > 0,
        repeated=checks["repeat"]["matches"] * 1000 >= 999 * 2 * a["n"],
        reversed=checks["reverse"]["clear"] > 0
        and checks["reverse"]["clear_matches"] * 1000
        >= 999 * checks["reverse"]["clear"],
    )
    faster = v["stats"]["intervals"]["repeat"]["ci"][0] > 1
    b.emit(
        "result",
        t,
        bindings,
        seal=seal,
        timing=timing,
        sections=summaries,
        tests=limits,
        passed=all(limits.values()),
        faster=faster,
        seed=SEED,
        draws=DRAWS,
        rows=c.rows(b.W / "grades.gz", rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
