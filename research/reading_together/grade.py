"""Evaluate new models and previously released comparators on the same pages."""

from collections import defaultdict
import sys
import numpy as np

from research.shared_turns import grade as g
from research.shared_turns.grade import (
    src as src,
    tm as tm,
    REPS,
    PANELS,
    TABLE,
    contrast,
    describe,
    resample,
    row,
    booklet,
    exchange_scores,
    admitted,
)
from . import study as s, seal, emit as e
from .study import c


def fresh(runs, sources):
    qas = list(booklet(sources))
    for k, d in runs.items():
        for mode in e.modes(k):
            if mode in e.EXTRA:
                continue
            label = k if mode == "clean" else k + "_" + mode
            for r in seal.rows(d, mode):
                i, j = r["i"], r["turn"]
                z = sources[i]
                donor = z["donor"] if mode == "substitute" else i
                assert r["source"] == donor and r["query"] == c.digest(
                    z["questions"][j]
                )
                assert r["media"] == sources[donor]["images"].get(
                    "jpeg" if mode == "jpeg" else "clean"
                )
                assert z["lang"] == r["scope"]
                yield row(
                    r["scope"],
                    label,
                    z["group"],
                    i,
                    j,
                    **exchange_scores(qas[i][j], r["scope"], r),
                )


def grades(release, history):
    assert release["verified"] and all(
        set(release["audit"][x]) == set(e.modes(x)) for x in s.ARMS
    )
    runs = seal.runs(release["runs"])
    assert all(r["roster"] == s.CENSUS for r in runs.values())
    _, sources, _, _, _, loc, images, answers, scorer = g.authenticate(
        history["seal"], history["native"], history["companion"]
    )
    assert len(loc) == 100
    saved = list(s.previous.rows(history, TABLE))
    assert len(saved) == history["n"]
    yield from saved
    index = {(x["panel"], x["label"], x["i"], x["turn"]): x for x in saved}
    assert len(index) == len(saved)
    yield from fresh(runs, sources)
    for mode in e.EXTRA:
        streams = {k: seal.rows(d, mode) for k, d in runs.items()}
        for replies in zip(*streams.values(), strict=True):
            r = replies[0]
            i, j = r["i"], r["turn"]
            if mode == "archive":
                assert images[loc[i], j] == (r["media"], r["query"])
            a = answers[i]
            assert index[mode, "words", i, j]["domain"] == a["domain"]
            for k, v in zip(streams, replies, strict=True):
                assert (v["i"], v["turn"], v["scope"], v["source"]) == (
                    i,
                    j,
                    a["domain"],
                    i,
                )
                assert (v["media"], v["query"]) == (r["media"], r["query"])
                use = admitted(v)
                metrics = tm.metrics(
                    scorer.compute_turn_score(a["id"], j + 1, v.get("text") or ""), use
                )
                yield row(mode, k, i, i, j, domain=a["domain"], usable=use, **metrics)


def plan(panel):
    for k in s.ARMS:
        yield k, "shared"
        if panel in e.EXTRA:
            yield k, "words"
        else:
            yield k, "joint"
            yield k, k + "_substitute"
            yield k, k + "_jpeg"
            if panel == "en":
                yield k, k + "_alone"
    yield "full", "branches"
    yield "full", "warm"
    yield "branches", "warm"


def expected(panel):
    yield from g.expected(panel)
    for k in s.ARMS:
        yield k
        if panel not in e.EXTRA:
            yield k + "_jpeg"
            yield k + "_substitute"
            if panel == "en":
                yield k + "_alone"


def summarize(records):
    metrics = {}
    paired = {}
    for tag in PANELS:
        arms = defaultdict(list)
        for r in records:
            if r["panel"] == tag:
                arms[r["label"]].append(r)
        assert set(arms) == set(expected(tag))
        for data in arms.values():
            data.sort(key=lambda r: (r["i"], r["turn"]))
            assert len(data) == len({(r["i"], r["turn"]) for r in data})
        weights = resample(arms["shared"])
        metrics[tag] = {k: describe(data) for k, data in arms.items()}
        paired[tag] = {
            x + "-" + y: {
                kind: contrast(arms[x], arms[y], weights, kind == "later")
                for kind in ("all", "later")
            }
            for x, y in plan(tag)
        }
    return metrics, paired


def macro(records):
    generator = np.random.Generator(np.random.PCG64(s.SEED))
    arms = ("branches", "warm")
    means = {k: [] for k in arms}
    points = {k: [] for k in arms}
    for lang in ("en", "zh", "coqa"):

        def take(k):
            return sorted(
                (r for r in records if r["panel"] == lang and r["label"] == k),
                key=lambda z: (z["i"], z["turn"]),
            )

        base = take("full")
        by_group = {}
        index = []
        for r in base:
            index.append(by_group.setdefault(r["group"], len(by_group)))
        n = len(by_group)
        counts = np.bincount(index)
        if lang == "coqa":
            field = {by_group[r["group"]]: r["domain"] for r in base}
            sets = [
                np.asarray([i for i in range(n) if field[i] == name])
                for name in tm.GROUPS
            ]
        else:
            sets = [np.arange(n)]
        assert sum(map(len, sets)) == n
        w = np.zeros((REPS, n))
        for subset in sets:
            draw = generator.choice(subset, (REPS, len(subset)))
            for j in range(REPS):
                w[j] += np.bincount(draw[j], minlength=n)
        for k in arms:
            alternative = take(k)
            diff = []
            for u, v in zip(base, alternative, strict=True):
                assert (u["i"], u["turn"], u["group"]) == (
                    v["i"],
                    v["turn"],
                    v["group"],
                )
                diff.append(u["f1"] - v["f1"])
            means[k].append((w @ np.bincount(index, weights=diff)) / (w @ counts))
            points[k].append(np.mean(diff))
    return {
        k: dict(
            delta=float(np.mean(points[k])),
            interval=np.percentile(np.mean(means[k], axis=0), [2.5, 97.5]).tolist(),
        )
        for k in arms
    }


def decision(scores, paired, joint):
    def lower(a, key, kind="all"):
        panel = paired[a][key][kind]
        return panel["interval"][0] if panel else -1.0

    labels = PANELS[:2]

    def clean(k, arm):
        return scores[k][arm]["all"]

    number = {k: clean(k, "shared") for k in labels}
    coverage = {
        k: d["groups"] >= 32 and min(d["answers"], d["negatives"]) >= 24
        for k, d in number.items()
    }

    def checks(a):
        out = dict(coverage=all(coverage.values()))
        for k in (*labels, "coqa"):
            marks = clean(k, a)
            out[k + "_usable"] = marks["usable"] >= 0.95 * marks["n"]
            out[k + "_score"] = marks["f1"] > (0.55 if k == "zh" else 0.40)
            if k in labels:
                out[k + "_sensitive"] = lower(k, a + "-" + a + "_substitute") > 0
                out[k + "_refusal"] = (marks["recall"] or 0) >= 0.4
            out[k + "_retain"] = (
                lower(k, a + ("-words" if k == "coqa" else "-joint")) > -0.03
            )
        return out

    conditions = {a: checks(a) for a in s.ARMS}
    choice = next(
        (a for a in ("full", "branches", "warm") if all(conditions[a].values())), None
    )
    return dict(
        coverage=coverage,
        eligible=conditions,
        application=choice,
        advantage=all(coverage.values())
        and all(joint[k]["interval"][0] > 0 for k in ("warm", "branches")),
        history={
            a: coverage["en"] and lower("en", a + "-" + a + "_alone", "later") > 0
            for a in s.ARMS
        },
    )


def main(pin):
    t, b = s.begin(
        "result",
        s.path("seal"),
        s.R / "grade.py",
        s.R / "seal.py",
        s.previous.R / "grade.py",
        s.previous.R / "roster.py",
        c.check(s.previous.path("result"), s.HISTORY),
    )
    release = s.read("seal", pin)
    history = s.previous.read("result", s.HISTORY)
    c.verify(src.q.SRCS)
    b.update(src.q.SRCS)
    records = list(grades(release, history))
    assert len(records) == release["requests"] + history["n"]
    metrics, pairs = summarize(records)
    means = macro(records)
    selected = decision(metrics, pairs, means)
    for panel, arms in history["scores"].items():
        for k, summary in arms.items():
            assert metrics[panel][k] == summary
    files = {TABLE: c.rows(s.W / TABLE, records)}
    s.finish(
        "result",
        t,
        b,
        seal=pin,
        old=s.HISTORY,
        decision=selected,
        scores=metrics,
        pairs=pairs,
        overall=means,
        files=files,
        seed=30270103,
        combined_seed=s.SEED,
        draws=REPS,
        n=len(records),
        predictions=release["requests"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
