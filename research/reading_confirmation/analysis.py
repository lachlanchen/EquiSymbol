"""Score both questions as one article and keep deployment costs on the original clock."""

from itertools import product

import numpy as np
from research.visual_reading.grade import devices
from . import reserve as r

REPEATS = 10000
SEED = 603100
CANDIDATE = "reader"
BASELINE = "installed"


def observations(row, names):
    scores = row["scores"]
    shared = {}

    def report(key, column, variable):
        a, b = scores[key]
        assert a["slot"] == 0 and b["slot"] == 1
        n = int(a[column]) + int(b[column])
        shared[variable] = n / 2
        shared[variable + ":pair"] = int(n == 2)

    for model in names:
        for view in r.VIEWS:
            for end in ("", "-erased"):
                k = model + "-" + view + end
                for item in ("exact", "spelling", "both_criteria", "strict", "reachable"):
                    report(k, item, k + ":" + item)
    for view in (*r.VIEWS, "question"):
        k = "qwen-" + view
        report(k, "exact", k + ":exact")
    for model in names + ("qwen",):
        for measure in ("exact",) if model == "qwen" else ("exact", "spelling", "both_criteria"):
            for pair in ("", ":pair"):
                stem = ":" + measure + pair
                for v in r.VIEWS:
                    entry = model + "-" + v
                    y = shared[entry + stem]
                    control = entry + "-erased" if model != "qwen" else "qwen-question"
                    shared["sensitivity-" + entry + stem] = y - shared[control + stem]
                    if model != "qwen":
                        shared["vs-qwen-" + entry + stem] = y - shared["qwen-" + v + ":exact" + pair]
                        if model == CANDIDATE:
                            old = BASELINE if BASELINE in names else CANDIDATE
                            shared["vs-installed-" + entry + stem] = y - shared[old + "-" + v + stem]
                shared["reflow-" + model + stem] = (
                    shared[model + "-serif" + stem] - shared[model + "-sans" + stem]
                )
    return shared


def rate(keys, mean, replicas):
    intervals = np.quantile(replicas, [0.025, 0.975], axis=0)
    return {k: dict(value=float(mean[i]), interval=intervals[:, i].tolist()) for i, k in enumerate(keys)}


def summarize(rows, names, repeats=REPEATS):
    """The same nonparametric resample supplies every statistic of each collection."""
    scores = {}
    centers = []
    simulations = []
    keys = None
    for index, kind in enumerate(r.NAMES):
        items = [observations(row, names) for row in rows if row["key"] == kind]
        if keys is None:
            keys = list(items[0])
        assert all(list(item) == keys for item in items)
        n = len(items)
        values = np.array([list(x.values()) for x in items], dtype=np.float64)
        rng = np.random.Generator(np.random.PCG64(SEED + index))
        draws = rng.integers(n, size=(repeats, n))
        histogram = np.zeros((repeats, n), np.float64)
        np.add.at(histogram, (np.arange(repeats)[:, None], draws), 1)
        assert np.all(histogram.sum(1) == n)
        sample = histogram @ values / n
        avg = values.mean(0)
        centers.append(avg)
        simulations.append(sample)
        scores[kind] = dict(n=n, rates=rate(keys, avg, sample))
    assert sum(x["n"] for x in scores.values()) == len(rows)
    return dict(
        collections=scores,
        macro=rate(keys, np.mean(centers, axis=0), np.mean(simulations, axis=0)),
        repeats=repeats,
        first_seed=SEED,
    )


def cost_per_hit(records, names):
    result = timing(records, names)
    for k, t in result.items():
        count = t.get("spelling", t["exact"])
        joint = t.get("both_criteria", t["exact"])
        total = sum(t["full"]["seconds"])
        t.update(
            seconds_per_spelling=total / count if count else None,
            seconds_per_both=total / joint if joint else None,
            seconds_per_exact=total / t["exact"] if t["exact"] else None,
        )
    return result


def decision(names, stats, native, generator, meter):
    machine = devices(native, generator)
    macro = stats["macro"]
    collections = stats["collections"]
    params = generator["parameters"]["learned"]
    assert params == 2127532032
    ours = native["models"][CANDIDATE]["inventory"]["total"]
    report = {}
    for v in r.VIEWS:
        k = CANDIDATE + "-" + v
        ref = "qwen-" + v
        prompt = macro["sensitivity-" + k + ":exact"]["interval"][0] > 0
        compares = macro["sensitivity-" + ref + ":exact"]["interval"][0] > 0
        both = macro["vs-installed-" + k + ":exact:pair"]["interval"][0] > 0

        def low(label, end=0):
            return min(cell["rates"][label]["interval"][end] for cell in collections.values())

        individual = min(
            cell["rates"]["vs-installed-" + k + ":exact"]["value"] for cell in collections.values()
        )
        spelling = low("vs-qwen-" + k + ":spelling")
        joint = low("vs-qwen-" + k + ":both_criteria")
        a, b = meter[k], meter[ref]
        report[v] = dict(
            sensitive=prompt,
            generator=compares,
            both_positive=both,
            minimum_gain=individual,
            spelling_floor=spelling,
            joint_floor=joint,
            ratio=b["full"]["median_seconds"] / a["full"]["median_seconds"],
            individual_ratio=b["full"]["median_ms"] / a["full"]["median_ms"],
            repeatable=all(x["unchanged"] == x["calls"] for x in [a, b]),
        )
    sensitive = all(x["sensitive"] for x in report.values())
    improvement = (
        BASELINE in names
        and sensitive
        and all(x["both_positive"] and x["minimum_gain"] >= -0.03 for x in report.values())
    )
    quality = all(x["generator"] and x["spelling_floor"] >= -0.03 for x in report.values())
    fast = bool(machine) and all(x["repeatable"] and x["ratio"] >= 100 for x in report.values())
    return dict(
        views=report,
        same_installed=BASELINE not in names,
        device=machine,
        model_size=ours,
        comparison_size=params,
        weight_ratio=params / ours,
        sensitive=sensitive,
        improves=improvement,
        quality=quality,
        speed=fast,
        matched_100x=fast and quality and sensitive,
        matched_100x_size=quality and sensitive and params >= 100 * ours,
    )


def timing(records, names):
    result = {}
    systems = ("qwen", *names)
    for k, view in product(systems, r.VIEWS):
        name = k + "-" + view
        selected = [s for d in records for s in d["scores"][name] if s["timing"]]
        assert len(selected) == 128
        assert all([t["sweep"] for t in row["timing"]] == [0, 1, 2] for row in selected)
        calls = [t for s in selected for t in s["timing"]]

        def measures(field):
            duration = np.array([x[field] for x in calls], np.float64).reshape(-1, 3)
            by_pass = duration.sum(0) / 1e9
            assert (duration > 0).all()
            return dict(
                seconds=by_pass.tolist(),
                median_seconds=float(np.median(by_pass)),
                median_ms=float(np.median(duration) / 1e6),
                p95_ms=float(np.percentile(duration, 95) / 1e6),
                p99_ms=float(np.percentile(duration, 99) / 1e6),
            )

        cost = dict(
            calls=len(calls),
            questions=len(selected),
            original=sum(int(x["exact"]) for x in selected),
            exact=sum(int(x["exact"]) for x in calls),
            unchanged=sum(int(x["identical"]) for x in calls),
            full=measures("ns"),
        )
        if k != "qwen":
            cost.update(
                physical=measures("physical"),
                spelling=sum(int(x["spelling"]) for x in calls),
                both_criteria=sum(int(x["both_criteria"]) for x in calls),
            )
        result[name] = cost
    return result
