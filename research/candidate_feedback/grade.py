"""Commit answers, controls, timing and all pixel checks before using the key."""

from collections import Counter
from fractions import Fraction
import sys
import numpy as np

from . import release, study as b
from .study import c

SEED = b.SEED
DRAWS = 10000
NAMES = b.ARMS
CONTRASTS = (
    *(("predict", k) for k in (*NAMES, "first") if k != "predict"),
    ("relay", "open"),
    ("open", "shared"),
    ("open", "full"),
    ("relay", "shared"),
    ("relay", "full"),
)


def certificate(teacher, pupil):
    """Use the exact binary values represented by the recorded scores."""
    if not teacher or not pupil:
        return dict(comparable=False, equal=False, tie=False, certified=False)
    n = len(teacher)
    assert len(pupil) == n and n >= 2
    t = list(map(Fraction, teacher))
    s = list(map(Fraction, pupil))
    d = [x - y for x, y in zip(s, t, strict=True)]
    mean = sum(d) / n
    energy = sum((w - mean) ** 2 for w in d)
    a, h = sorted(t, reverse=True)[:2]
    gap = a - h
    ok = gap**2 > 2 * energy
    tie = not gap or s.count(max(s)) > 1
    equal = t.index(a) == s.index(max(s))
    assert not ok or (equal and not tie)
    return dict(comparable=True, equal=equal, tie=tie, certified=ok)


def closure(seal, timing):
    verified = b.read("seal", seal)
    v = b.read("timing", timing)
    assert v["write"] == verified["write"] and v["matched"] == 3 * 5 * 128
    x = b.read("write", v["write"])
    release.same(x["roster"], x["fits"])
    assert x["course"] == b.COURSE and x["full"] == b.FULL and x["shared"] == b.SHARED
    plan = b.read("roster", x["roster"])
    assert v["roster"] == plan["clock"]
    assert x["views"] == verified["views"] == plan["questions"] * 2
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
                    same=z["answer"] == y["arms"]["predict"]["answer"],
                )

            cross = {}
            y["arms"]["predict"]
            for method, base in (("reverse", "predict"), ("predict", "full")):
                control = y["arms"][base]["scores"]
                other = y["arms"][method]["scores"]
                cross[method] = certificate(
                    control, other[::-1] if method == "reverse" else other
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
    """Use question-weighted estimates and resample whole documents."""
    lookup = {k: i for i, k in enumerate(dict.fromkeys(r["doc"] for r in rows))}
    grouped = np.zeros((len(lookup), 1 + len(CONTRASTS)), dtype=np.int64)

    def solved(r, k):
        return int(r["first"] if k == "first" else r["solved"][k])

    delta = np.array(
        [[solved(r, a) - solved(r, h) for a, h in CONTRASTS] for r in rows]
    )
    np.add.at(
        grouped,
        np.array([lookup[r["doc"]] for r in rows]),
        np.column_stack((np.ones(len(rows), dtype=np.int64), delta)),
    )
    rng = np.random.Generator(np.random.PCG64(SEED))
    batches = []
    for i in range(0, DRAWS, 100):
        ids = rng.integers(len(grouped), size=(min(100, DRAWS - i), len(grouped)))
        counts = grouped[ids].sum(axis=1)
        batches.append(counts[:, 1:] / counts[:, :1])
    limits = np.quantile(np.concatenate(batches), [0.025, 0.975], axis=0)
    return {
        a + "-" + h: dict(
            delta=float(delta[:, j].mean()),
            gains=int(sum(delta[:, j] > 0)),
            losses=int(sum(delta[:, j] < 0)),
            ci=limits[:, j].tolist(),
        )
        for j, (a, h) in enumerate(CONTRASTS)
    }


def summary(rows):
    n = len(rows)
    if not n:
        return dict(n=0)
    v = [f for r in rows for f in r["views"]]
    checks = {}
    for k in ("predict", "reverse"):
        pairs = [t["cross"][k] for t in v]
        clear = [z for z in pairs if z["comparable"] and not z["tie"]]
        checks[k] = dict(
            views=2 * n,
            compared=sum(z["comparable"] for z in pairs),
            matches=sum(z["equal"] for z in pairs),
            ties=sum(z["tie"] for z in pairs),
            clear=len(clear),
            clear_matches=sum(z["equal"] for z in clear),
            certified=sum(z["certified"] for z in pairs),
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
            same_predict_ink=sum(t["stop"] == "complete" and t["same"] for t in a),
            work=sum(t["cost"] for t in a),
        )
    return dict(
        n=n,
        articles=len({r["doc"] for r in rows}),
        arms=arms,
        checks=checks,
        contrasts=compare(rows),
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

    assert len(rows) == plan["questions"]
    summaries = {
        k: summary([r for r in rows if r["genre"] == k]) for k in ("d", "m", "logic")
    }
    dialogue = [r for r in rows if r["genre"] in ("d", "m")]
    summaries["c3"] = summary(dialogue)
    assert len(dialogue) + summaries["logic"]["n"] == len(rows)

    def criteria(k):
        j = summaries[k]
        compare = j["contrasts"]

        def limit(alt):
            return compare["predict-" + alt]["ci"][0]

        forward = j["checks"]["reverse"]
        counts = (
            dict(
                size=min(summaries[g]["n"] for g in ("d", "m")) >= 256,
                accuracy=2 * j["arms"]["predict"]["solved"] > j["n"],
            )
            if k == "c3"
            else dict(size=j["n"] >= 100, first=limit("first") > 0)
        )
        primary = dict(**counts, shared=limit("shared") > 0, full=limit("full") > -0.03)
        evidence = dict(
            question=limit("no_question") > 0,
            passage=limit("no_passage") > 0,
            reverse=forward["clear"] > 0
            and forward["clear_matches"] * 1000 > forward["clear"] * 999,
        )
        return dict(
            primary=primary,
            controls=evidence,
            passed=all(primary.values()),
            usable=all(primary.values()) and all(evidence.values()),
            predictive_gain=limit("relay") > 0,
        )

    tests = {k: criteria(k) for k in ("c3", "logic")}
    faster = {k: v["stats"]["intervals"][k]["ci"][0] > 1 for k in b.READERS[1:]}
    b.emit(
        "result",
        t,
        bindings,
        seal=seal,
        timing=timing,
        sections=summaries,
        tests=tests,
        passed=all(j["usable"] for j in tests.values()),
        faster=faster,
        seed=SEED,
        draws=DRAWS,
        rows=c.rows(b.W / "grades.gz", rows),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
