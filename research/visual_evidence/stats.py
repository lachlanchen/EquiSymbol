"""Paired family resampling and document-level discrimination."""

from collections import defaultdict, Counter
import numpy as np

ARMS = (
    "original/all",
    "original/cut",
    "positive/all",
    "positive/cut",
    "evidence/all",
    "evidence/cut",
    "evidence/zero",
)
POLICIES = {"unconditional": "all", "calibrated": "cut", "theoretical": "zero"}
PRIMARY = "evidence/cut"
CONTROL = ("original/all", "original/cut", "positive/cut")
CONDITIONS = ("clean", "jpeg")
SEEDS = {"en": 20261224, "zh": 20261225}
DRAWS = 10000


def pairings(records):
    """Retain publisher order within each label and never reuse a request."""
    pages = defaultdict(lambda: ([], []))
    for row in records:
        pages[row["passage"]][int(row["absent"])].append(row)
    for yes, no in pages.values():
        for first, second in zip(yes, no):
            assert first["group"] == second["group"] and first["id"] != second["id"]
            yield first, second


def indicators(a):
    """A technical error is neither a decision to quote nor a decision to decline."""
    failed = a["failure"] is not None
    assert not failed or not (a["accepted"] or a["exact"] or a["spelled"])
    accept = bool(a["accepted"])
    region = accept and a["exact"]
    spelling = accept and a["spelled"]
    return dict(
        failed=failed,
        issued=accept,
        declined=not accept and not failed,
        exact=region,
        spelled=spelling,
        both=region and spelling,
        location_only=region and not spelling,
        spelling_only=spelling and not region,
    )


def ratio(a, n):
    return a / n if n else None


def totals(records, v, arm):
    pos = Counter()
    neg = Counter()
    for r in records:
        negative = r["absent"]
        z = neg if negative else pos
        z.update(indicators(r["answers"][v][arm]))
        z["rows"] += 1
    yes, no = pos["rows"], neg["rows"]
    n = yes + no
    issued = pos["issued"] + neg["issued"]
    success = pos["exact"] + neg["declined"]

    def balanced(k):
        return 0.5 * (pos[k] / yes + neg["declined"] / no) if yes and no else None

    return dict(
        positive=dict(pos),
        negative=dict(neg),
        coverage=ratio(issued, n),
        correct_given_issued=ratio(pos["exact"], issued),
        overall=ratio(success, n),
        positive_choice=ratio(pos["issued"], yes),
        negative_choice=ratio(neg["declined"], no),
        answerability=ratio(pos["issued"] + neg["declined"], n),
        positive_sites=ratio(pos["exact"], yes),
        positive_spelled=ratio(pos["spelled"], yes),
        balanced_site=balanced("exact"),
        balanced_spelled=balanced("spelled"),
    )


def interval(series):
    missing = np.isnan(series[1:])
    values = series[1:][~missing]
    band = np.quantile(values, [0.025, 0.975]).tolist() if values.size else None
    return dict(
        value=float(series[0]) if np.isfinite(series[0]) else None, ci=band, dropped=int(missing.sum())
    )


def fraction(a, n):
    return np.divide(a, n, out=np.full_like(a, np.nan, dtype="f8"), where=n > 0)


def weights(n, seed, reps):
    rng = np.random.Generator(np.random.PCG64(seed))
    w = np.ones((reps + 1, n), dtype="f8")
    for k in range(1, len(w), 256):
        size = min(256, len(w) - k)
        indexes = rng.integers(0, n, (size, n)) + np.arange(size)[:, None] * n
        w[k : k + size] = np.bincount(indexes.ravel(), minlength=size * n).reshape(size, n)
    assert np.all(w.sum(1) == n)
    return w


def paired(records, w, lookup, v, pairs):
    n = len(lookup)
    counts = np.zeros((n, 3 + 4 * len(ARMS)), "f8")
    for r in records:
        group = counts[lookup[r["group"]]]
        group[int(r["absent"])] += 1
        for i, a in enumerate(ARMS):
            point = indicators(r["answers"][v][a])
            j = 3 + 4 * i
            if r["absent"]:
                group[j + 2] += int(point["declined"])
            else:
                group[j] += int(point["exact"])
                group[j + 1] += int(point["spelled"])
    for r, s in pairs:
        group = counts[lookup[r["group"]]]
        group[2] += 1
        for i, a in enumerate(ARMS):
            pos = indicators(r["answers"][v][a])
            neg = indicators(s["answers"][v][a])
            group[6 + 4 * i] += int(pos["exact"] and neg["declined"])
    totals = w @ counts
    pos, neg, duo = totals[:, :3].T
    values = {}
    for i, a in enumerate(ARMS):
        j = 3 + 4 * i
        exact, spell, no, dual = totals[:, j : j + 4].T
        decline = fraction(no, neg)
        location = fraction(exact, pos)
        spelling = fraction(spell, pos)
        values[a] = dict(
            balanced_site=(location + decline) / 2,
            balanced_spelled=(spelling + decline) / 2,
            positive_sites=location,
            positive_spelled=spelling,
            negative_choice=decline,
            both=fraction(dual, duo),
        )
    compare = {
        a: {k: interval(values[PRIMARY][k] - values[a][k]) for k in values[a]}
        for a in ARMS
        if a != PRIMARY
    }
    return dict(
        estimates={a: {k: interval(x) for k, x in f.items()} for a, f in values.items()},
        pair_successes={a: int(counts[:, 6 + 4 * i].sum()) for i, a in enumerate(ARMS)},
        gains=compare,
    )


def scores(rows):
    return {v: {a: totals(rows, v, a) for a in ARMS} for v in CONDITIONS}


def compare(records, lang, draws=DRAWS):
    assert records and all(r["language"] == lang for r in records)
    full = scores(records)
    groups = sorted(set(r["group"] for r in records))
    lookup = {k: i for i, k in enumerate(groups)}
    w = weights(len(groups), SEEDS[lang], draws)
    pairs = list(pairings(records))
    details = {v: paired(records, w, lookup, v, pairs) for v in CONDITIONS}
    for v in CONDITIONS:
        for a in ARMS:
            t = full[v][a]
            for k in (
                "balanced_site",
                "balanced_spelled",
                "positive_sites",
                "positive_spelled",
                "negative_choice",
            ):
                assert t[k] == details[v]["estimates"][a][k]["value"]
            assert details[v]["pair_successes"][a] == sum(
                indicators(y["answers"][v][a])["exact"] and indicators(z["answers"][v][a])["declined"]
                for y, z in pairs
            )

    def prior(r):
        return any(b for k, b in r["overlap"].items() if k.startswith("earlier_train"))

    clean = [r for r in records if not prior(r)]
    fresh = [r for r in clean if not any(r["overlap"].values())]
    return dict(
        rows=len(records),
        families=len(groups),
        pairs=len(pairs),
        mixed=len(set(r["passage"] for r, s in pairs)),
        overall=full,
        paired=details,
        seed=SEEDS[lang],
        no_measured_training=dict(count=len(clean), scores=scores(clean)),
        no_measured_overlap=dict(count=len(fresh), scores=scores(fresh) if fresh else None),
    )


def passes(block):
    qualified = {}
    for lang in SEEDS:
        current = block[lang]
        for v in CONDITIONS:
            diff = current["paired"][v]["gains"]
            main = current["overall"][v][PRIMARY]
            qualified[lang + "/" + v] = dict(
                positive_lower={
                    control: diff[control]["balanced_site"]["ci"][0] > 0 for control in CONTROL
                },
                negatives=main["negative_choice"] >= 0.50,
                positive_sites=diff["original/all"]["positive_sites"]["value"] >= -0.02 - 1e-12,
                paired=diff["positive/cut"]["both"]["ci"][0] > 0 if lang == "en" else None,
            )
    held = {
        v: {
            k: block["retention"][v][PRIMARY][k] - block["retention"][v]["original/all"][k]
            for k in ("positive_sites", "positive_spelled")
        }
        for v in CONDITIONS
    }
    retention = all(x >= -0.02 - 1e-12 for m in held.values() for x in m.values())
    acceptable = all(
        all(g["positive_lower"].values())
        and g["negatives"]
        and g["positive_sites"]
        and g["paired"] is not False
        for g in qualified.values()
    )
    return dict(
        development=qualified,
        answerable_deltas=held,
        retention=retention,
        confirm=acceptable and retention,
    )


def review(records, reps=DRAWS):
    split = {k: [r for r in records if r["kind"] == "dev" and r["language"] == k] for k in SEEDS}
    held = [r for r in records if r["kind"] == "retention"]
    assert sum(map(len, split.values())) + len(held) == len(records)
    report = {k: compare(rows, k, reps) for k, rows in split.items()}
    report["retention"] = scores(held)
    report["retention_by_language"] = {k: scores([r for r in held if r["language"] == k]) for k in SEEDS}
    return dict(draws=reps, summary=report, decision=passes(report))
