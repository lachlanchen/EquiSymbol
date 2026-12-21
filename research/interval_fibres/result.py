"""Score paired readings only after authentication of the complete frozen ledger."""

from __future__ import annotations
from contextlib import ExitStack
import sys
import numpy as np

from research.stream_exam_kit import load_rows, save_rows
from research.evidence_geometry import grade, selection, analysis
from research.reading_confirmation import questions as judge
from research.context_words import reserve as earlier
from research.visual_reading import replay
from . import study as s, seal
from .study import c
from .seal import e

LEDGER = s.W / "judgments.jsonl.gz"
R = e.q.r
SYSTEMS = (*s.ARMS, "bound")
DRAWS = 10000
OUTCOMES = ("exact", "spelling", "both_criteria")
PAIRS = (
    ("conserve", "flat"),
    ("conserve", "remove"),
    ("add", "flat"),
    ("conserve", "add"),
    ("remove", "flat"),
    *((a, b) for a in ("conserve", "flat") for b in ("prior", "deep", "bound")),
)
NAMES = R.NAMES
MAIN = R.BILINGUAL
VIEWS = R.VIEWS


def confirm(pin):
    sealinfo, b = s.read("seal", pin)
    assert sealinfo["checked"]
    observed, auth, docs, photos, calls, media = seal.validate(b[str(s.path("emit"))])
    assert auth.items() <= b.items() and all(
        len(v) == sealinfo["parts"][k]["entries"] for k, v in media.items()
    )
    # Only after this point can either the old grades or answer labels be opened.
    report = c.read(e.RESULT, s.PINS[str(e.RESULT)])
    _, _, d, p, answers, _ = grade.validate(
        "fresh", report["native"], report["generator"]
    )
    assert d == docs and p == photos
    history = list(load_rows(selection.ledger("fresh"), report["ledger"]))
    selection_pin = c.read(e.q.OUT, e.release.PLAN)["bindings"]["selection"]
    census = c.read(R.OUT, selection_pin)
    # The original reservation covers 448 articles. Only the 357 accepted
    # before printing have photographs and a previous answer ledger.
    bank = c.read(R.Y, census["targets"])
    labels = {r["id"]: r for r in bank}
    assert len(labels) == len(bank) == census["passages"] == 448
    assert len(history) == len(docs) == len({d["id"] for d in docs}) == 357
    assert [d["id"] for d in docs] == [r["id"] for r in history]
    assert all(d["id"] in labels for d in docs)
    fonts = {
        (k, v): earlier.printer("en" if k == "de" else k, v)
        for k in ("en", "zh", "de")
        for v in VIEWS
    }
    b.update(
        s.bind(
            s.R / "result.py",
            "research/evidence_geometry/selection.py",
            "research/evidence_geometry/grade.py",
            "research/stream_exam_kit.py",
            R.OUT,
        )
    )
    b.update(grade.code())
    results = []
    with ExitStack() as stack:
        archives = seal.archives(stack)
        seen = {k: set() for k in archives}

        def get(k, key):
            data = replay.verify.verified_bytes(archives[k], key)
            seen[k].add(key)
            return data

        for i, (doc, photo, old) in enumerate(
            zip(docs, photos, history, strict=True), 1
        ):
            k = doc["id"]
            assert k == old["id"] and doc["key"] == old["key"]
            row = judge.score_article(
                doc, labels[k], photo, answers[k], calls[k], fonts, get
            )
            for name, ss in old["scores"].items():
                if name.startswith("qwen-"):
                    assert ss == row["scores"][name]
                if name.startswith("bound-"):
                    assert name not in row["scores"]
                    row["scores"][name] = ss
            for v in VIEWS:
                row["scans"]["bound-" + v] = old["scans"]["bound-" + v]
                co = row["scans"]["conserve-" + v]
                assert all(row["scans"][a + "-" + v] == co for a in SYSTEMS)
            results.append(row)
            if i % 32 == 0:
                print("originals", i, flush=True)
        assert seen == media
    return results, b, observed, report


def fields(row):
    data = {}
    for view in VIEWS:
        for name in SYSTEMS:
            for condition in ("aligned", "erased"):
                key = replay.native(name, view, condition)
                pair = row["scores"][key]
                assert len(pair) == 2
                for field in OUTCOMES:
                    hits = sum(int(z[field]) for z in pair)
                    data[key + ":" + field] = hits / 2
                    data[key + ":" + field + "_pair"] = int(hits == 2)
                data[key + ":failed"] = sum(z["failed"] is not None for z in pair) / 2
        qu = row["scores"]["qwen-" + view]
        x = sum(int(z["exact"]) for z in qu)
        data["qwen-" + view + ":spelling"] = x / 2
        data["qwen-" + view + ":spelling_pair"] = int(x == 2)
    return data


def draws(n, g, count):
    sample = g.integers(n, size=(count, n))
    weights = np.zeros((count, n))
    np.add.at(weights, (np.arange(count)[:, None], sample), 1)
    return weights


def lower(a):
    lo, hi = np.percentile(a[1:], [2.5, 97.5])
    return [float(a[0]), float(lo), float(hi)]


def comparisons(points):
    out = {}
    for view in VIEWS:
        d = {}
        for a, b in PAIRS:
            for field in OUTCOMES:
                for suffix in ("", "_pair"):
                    name = ":" + field + suffix
                    d[a + "-" + b + name] = lower(
                        points[a + "-" + view + name] - points[b + "-" + view + name]
                    )
        for a in SYSTEMS:
            k = a + "-" + view
            d[a + "-question"] = lower(
                points[k + ":exact"] - points[k + "-erased:exact"]
            )
            d[a + "-qwen"] = lower(
                points[k + ":spelling"] - points["qwen-" + view + ":spelling"]
            )
            d[a + "-qwen:pair"] = lower(
                points[k + ":spelling_pair"] - points["qwen-" + view + ":spelling_pair"]
            )
        out[view] = d
    return out


def evaluate(rows, n=DRAWS):
    g = np.random.Generator(np.random.PCG64(s.SEED))
    values = {}
    results = {}
    for key in NAMES:
        samples = [fields(row) for row in rows if row["key"] == key]
        size = len(samples)
        assert size > 0
        names = list(samples[0])
        assert all(list(row) == names for row in samples)
        z = np.array([list(row.values()) for row in samples], np.float64)
        r = np.vstack([z.sum(axis=0), draws(size, g, n) @ z]) / size
        points = {name: r[:, j] for j, name in enumerate(names)}
        count = {
            k: int(round(points[k][0] * (size if k.endswith("_pair") else size * 2)))
            for k in names
        }
        values[key] = points
        results[key] = dict(articles=size, hits=count, comparisons=comparisons(points))
    assert sum(x["articles"] for x in results.values()) == len(rows)
    averages = {k: sum(values[lang][k] for lang in MAIN) / len(MAIN) for k in names}
    comparison = comparisons(averages)
    return dict(
        seed=s.SEED, draws=n, order=NAMES, strata=results, pool=MAIN, primary=comparison
    )


def seconds(row):
    d = {}
    for view in VIEWS:
        for name in (*SYSTEMS, "qwen"):
            k = name + "-" + view
            pair = row["scores"][k]
            assert len(pair) == 2
            ts = [z for x in pair for z in x["timing"]]
            assert len(ts) == 6
            d[k] = sum(t["ns"] for t in ts) / 1.0e9
            if name != "qwen":
                d[k + ":image"] = sum(t["physical"] for t in ts) / 1.0e9
    return d


def speed(rows, n=DRAWS):
    # The same articles are resampled in the two printings. An article
    # carries its pair of questions and all three clocks as one observation.
    g = np.random.Generator(np.random.PCG64(s.SEED))
    z = 0
    kept = []
    for k in MAIN:
        subjects = [r for r in rows if r["key"] == k][: e.q.TAKE]
        assert len(subjects) == e.q.TAKE
        kept.extend(subjects)
        samples = [seconds(r) for r in subjects]
        names = list(samples[0])
        values = np.array([list(v.values()) for v in samples], np.float64)
        z = z + np.vstack([values.sum(0), draws(len(samples), g, n) @ values])
    assert np.isfinite(z).all() and z.min() > 0
    v = {name: z[:, i] for i, name in enumerate(names)}
    timing = {
        view: {
            law + "-vs-" + other: lower(v[other + "-" + view] / v[law + "-" + view])
            for law in ("conserve", "flat")
            for other in ("deep", "bound", "qwen")
        }
        for view in VIEWS
    }
    return dict(
        total={k: x[0] for k, x in v.items()},
        ratio=timing,
        measurements=analysis.measure(kept, SYSTEMS),
        articles=len(kept),
        per_system=len(kept) * 12,
    )


def decision(report, clock):
    a = report["primary"]
    strata = report["strata"]

    def every(f):
        return all(f(v) for v in VIEWS)

    conserve = every(
        lambda v: a[v]["conserve-flat:exact"][1] > 0
        and all(
            strata[k]["comparisons"][v]["conserve-flat:exact"][0] >= 0 for k in MAIN
        )
    )
    over = every(
        lambda v: all(
            a[v]["conserve-" + name + ":" + task][1] > 0
            for name in ("bound", "deep")
            for task in ("exact", "exact_pair")
        )
        and a[v]["conserve-bound:spelling"][1] > 0
    )
    retained = every(
        lambda v: all(
            strata[k]["comparisons"][v]["conserve-deep:exact"][1] > -0.03
            and strata[k]["comparisons"][v]["conserve-question"][1] > 0
            for k in MAIN
        )
    )
    fast = every(lambda v: clock["ratio"][v]["conserve-vs-qwen"][1] > 100)
    return dict(
        normalization=conserve,
        architecture=over,
        retention=retained,
        recommend=conserve and over and retained,
        speed=fast,
        hundred=fast and conserve and over and retained,
    )


def main(pin):
    t = s.start("result", cpu=True)
    if LEDGER.exists():
        raise FileExistsError(LEDGER)
    rows, b, meta, old = confirm(pin)
    stats = evaluate(rows)
    times = speed(rows)
    result = decision(stats, times)
    digest = save_rows(LEDGER, rows)
    assert list(load_rows(LEDGER, digest)) == rows
    counts = {k: meta["arms"][k]["inventory"]["total"] for k in s.ARMS}
    s.save(
        "result",
        t,
        b,
        stats=stats,
        times=times,
        decision=result,
        articles=len(rows),
        native=counts,
        ledger=digest,
        earlier=old["ledger"],
    )
    print(result, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
