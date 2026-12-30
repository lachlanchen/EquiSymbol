"""Score sealed turn predictions in published story order. No parameters change here."""

from collections import Counter
import runpy
import sys
from statistics import fmean

import numpy as np
from . import study as s, seal, emit as e, census as d
from .study import c

TABLE = "scores.jsonl.gz"
SCORES = ("f1", "em", "official_f1", "official_em")
GROUPS = d.d.DOMAINS
METRICS = ("f1", "em")
BOTH = ("words", "motion")
REP = 10000


def ready(pin):
    signed = s.read("seal", pin)
    assert signed["verified"]
    runs = seal.open_runs(signed["runs"])
    course, parents, weights = seal.model_inputs(runs)
    assert (course, parents, weights) == (
        signed["course"],
        signed["parents"],
        signed["weights"],
    )
    # Check every stream of every comparator before reading the first label.
    for a, doc in runs.items():
        for k in doc["files"]:
            s.file(doc, k)
        assert set(signed["audit"][a]) == set(e.methods(a))
    return runs


def references(runs):
    assert set(runs) == set(e.POLICIES)
    book = s.read("census", e.course.LOCK)
    source = list(s.rows(book, d.SOURCE))
    targets = c.check(d.DEV, d.d.DEV)
    scorer = runpy.run_path(str(c.check(d.SCORER, d.PIN)))["CoQAEvaluator"](
        str(targets)
    )
    keys = {(r["id"], q["turn"]) for r in source for q in r["questions"]}
    assert set(scorer.gold_data) == keys and len(keys) == 7983 and len(source) == 500
    for k, (r, v) in enumerate(zip(source, d.dev(), strict=True)):
        assert r["index"] == k and r["id"] == v["id"] and r["domain"] == v["source"]
        assert r["story"] == v["story"] and r["questions"] == v["questions"]
    return source, scorer


def title(arm, mode):
    return arm if mode == "clean" else arm + "_" + mode


def metrics(a, valid):
    return {k: float(a[k]) for k in METRICS} if valid else dict(em=0.0, f1=0.0)


def entry(k, view, t, r, score):
    valid = r["failure"] is None and bool((r.get("text") or "").strip())
    return dict(
        index=t["index"],
        domain=t["domain"],
        prior=t["prior"],
        turn=r["turn"],
        arm=k,
        mode=view,
        original=r.get("original"),
        display=r.get("display"),
        valid=valid,
        failure=r["failure"],
        kind=r.get("kind", "missing"),
        start=r.get("start"),
        stop=r.get("stop"),
        history=r.get("history", False),
        n=r["n"],
        unreadable=bool(r.get("unreadable")),
        changed_image=r.get("display") != r.get("original"),
        marks=r.get("length", 0),
        estimate=r.get("probability"),
        word_mass=r.get("bank_mass"),
        **metrics(score, valid),
        official_f1=score["f1"],
        official_em=score["em"],
    )


def make(k, view, runs, source, scorer):
    records = list(seal.rows(runs[k], view))
    pred = {}
    items = []
    for r in records:
        t = source[r["index"]]
        assert (r["domain"], r["prior"], r["mode"]) == (t["domain"], t["prior"], view)
        key = (t["id"], 1 + r["turn"])
        assert key in scorer.gold_data and key not in pred
        pred[key] = r.get("text") or ""
    if view == "archive":
        assert len(pred) == 400
        raw = {key: scorer.compute_turn_score(*key, z) for key, z in pred.items()}
        official = None
    else:
        assert set(pred) == set(scorer.gold_data)
        em, f1 = scorer.get_raw_scores(pred)
        raw = {key: dict(em=em[key], f1=f1[key]) for key in pred}
        official = scorer.get_domain_scores(em, f1)
        assert official["overall"]["turns"] == 7983
    for r, key in zip(records, pred, strict=True):
        items.append(entry(k, view, source[r["index"]], r, raw[key]))
    return sorted(items, key=lambda r: (r["index"], r["turn"])), official


def summarize(rows):
    if not rows:
        return dict(n=0)
    n = len(rows)
    read = [r for r in rows if r["valid"]]
    return dict(
        n=n,
        stories=len({r["index"] for r in rows}),
        usable=len(read),
        returned=sum(r["failure"] is None for r in rows),
        holes=sum(r["unreadable"] for r in rows),
        changed=sum(r["changed_image"] for r in rows),
        context=sum(r["history"] for r in rows),
        marks=sum(r["marks"] for r in rows),
        routes=Counter(r["kind"] for r in rows),
        positive=sum(r["f1"] > 0 for r in rows),
        full=sum(r["em"] == 1 for r in rows),
        **{k: fmean(r[k] for r in rows) for k in SCORES},
    )


def summary(rows):
    return dict(
        all=summarize(rows),
        later=summarize([x for x in rows if x["turn"]]),
        first=summarize([x for x in rows if not x["turn"]]),
    )


def breakouts(rows):
    return dict(
        **summary(rows),
        domain={d: summary([r for r in rows if r["domain"] == d]) for d in GROUPS},
        prior=summary([r for r in rows if r["prior"]]),
        other=summary([r for r in rows if not r["prior"]]),
        routes={
            k: summary([r for r in rows if r["kind"] == k]) for k in ("quote", "bank")
        },
        position={
            str(k): summary(
                [
                    r
                    for r in rows
                    if r["kind"] == "quote"
                    and min(int(4 * r["start"] / r["n"]), 3) == k
                ]
            )
            for k in range(4)
        },
    )


def contrasts():
    yield "words", "current"
    for x in ("words", "current", "motion_neutral", "motion_reverse", "motion_cleared"):
        yield "motion", x
    for a in s.ARMS:
        for x in ("joint", a + "_substitute", a + "_typed"):
            yield a, x


def resample(source):
    """Weights of complete stories. Resampling never crosses a domain."""
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    weights = np.zeros((REP, len(source)), np.float64)
    for d0 in GROUPS:
        group = np.array([r["index"] for r in source if r["domain"] == d0], int)
        assert len(group) == 100
        pick = rng.integers(100, size=(REP, 100))
        freq = np.bincount(
            (pick + 100 * np.arange(REP)[:, None]).ravel(), minlength=REP * 100
        ).reshape(REP, -1)
        weights[:, group] = freq
    assert (weights.sum(1) == len(source)).all()
    return weights


def paired(a, b, weights):
    assert len(a) == len(b)
    i = np.array([r["index"] for r in a])
    t = np.array([r["turn"] for r in a])
    assert np.array_equal(i, [r["index"] for r in b]) and np.array_equal(
        t, [r["turn"] for r in b]
    )
    difference = np.array(
        [[x[k] - y[k] for k in METRICS] for x, y in zip(a, b, strict=True)]
    )
    moved = np.array([x["display"] != y["display"] for x, y in zip(a, b, strict=True)])
    results = {}
    for name, keep in (("first", t == 0), ("later", t > 0), ("all", t >= 0)):
        h = difference[keep]
        out = dict(n=len(h), different=int(moved[keep].sum()))
        m = np.stack(
            [
                np.bincount(i[keep], weights=z, minlength=weights.shape[1])
                for z in (*h.T, np.ones(len(h)))
            ],
            axis=1,
        )
        draws = weights @ m
        band = np.percentile(draws[:, :2] / draws[:, 2:], [2.5, 97.5], axis=0)
        for j, k in enumerate(METRICS):
            out[k] = dict(
                mean=float(h[:, j].mean()),
                ci=band[:, j].tolist(),
                better=int((h[:, j] > 1e-12).sum()),
                worse=int((h[:, j] < -1e-12).sum()),
            )
        results[name] = out
    return results


def advantage(name, pairs):
    return pairs[name]["later"]["f1"]["ci"][0] > 0


def application(key, reports, pairs):
    overall = reports[key]["all"]
    checks = dict(
        returns=20 * overall["usable"] >= 19 * overall["n"],
        quality=overall["f1"] > 0.4,
        improves=advantage(key + "-joint", pairs),
        depends_on_page=advantage(key + "-" + key + "_substitute", pairs),
    )
    return dict(checks=checks, qualified=all(checks.values()))


def decision(reports, pairs):
    memory = advantage("motion-words", pairs) and advantage(
        "motion-motion_neutral", pairs
    )
    earlier = advantage("words-current", pairs)
    calls = {name: application(name, reports, pairs) for name in BOTH}
    choice = None
    if memory and calls["motion"]["qualified"]:
        choice = "motion"
    elif not memory and earlier and calls["words"]["qualified"]:
        choice = "words"
    return dict(memory=memory, words=earlier, application=calls, choice=choice)


def main(pin):
    t, b = s.begin(
        "result",
        s.path("seal"),
        s.R / "seal.py",
        s.R / "grade.py",
        s.R / "census.py",
        c.check(d.DEV, d.d.DEV),
        c.check(d.SCORER, d.PIN),
    )
    assert __debug__
    runs = ready(pin)
    source, scorer = references(runs)
    records = {}
    performance = {}
    reports = {}
    for k in e.POLICIES:
        for raw in e.methods(k):
            z = title(k, raw)
            records[z], score = make(k, raw, runs, source, scorer)
            reports[z] = breakouts(records[z])
            if score is not None:
                performance[z] = score
            summary = reports[z]["all"]
            print(z, summary["usable"], round(summary["f1"], 5), flush=True)
    counts = sum(len(arr) for arr in records.values())
    assert counts == 13 * 7983 + 4 * 400
    files = {TABLE: c.rows(s.W / TABLE, (r for g in records.values() for r in g))}
    weights = resample(source)
    pairs = {
        a + "-" + b: paired(records[a], records[b], weights) for a, b in contrasts()
    }
    result = decision(reports, pairs)
    print(result, flush=True)
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        seed=s.SEED,
        draws=REP,
        records=counts,
        files=files,
        reports=reports,
        official=performance,
        pairs=pairs,
        decision=result,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
