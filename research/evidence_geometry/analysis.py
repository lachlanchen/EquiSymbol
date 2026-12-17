"""Keep both questions, physical marks, timings and faces together within a page."""

from __future__ import annotations

from itertools import product

import numpy as np

from research.context_words import reserve as earlier
from research.reading_confirmation.analysis import observations, rate
from research.visual_reading.grade import devices

from . import reserve as r

REPEATS = 10000
SIZES = ("exact", "spelling", "both_criteria")
THRESHOLDS = {"exact": -0.03, "spelling": -0.03, "exact:pair": -0.05}


def entry(row, names):
    """A contrast on two-question success cannot be inferred from the two marginals."""
    x = observations(row, names)
    for v in r.VIEWS:
        for a in names:
            for b in names:
                if a == b or not (b == "bound" or a == "forecast" and b in ("posterior", "shifted")):
                    continue
                for metric, suffix in product(SIZES, ("", ":pair")):
                    k = "-" + v + ":" + metric + suffix
                    x["vs-" + b + "-" + a + k] = x[a + k] - x[b + k]
    return x


def estimate(records, names, *, fresh, repeats=REPEATS):
    seed = 617240 if fresh else 617232
    keys = r.NAMES if fresh else earlier.NAMES
    groups = {}
    collect = {}
    for index, k in enumerate(keys):
        items = [entry(x, names) for x in records if x["key"] == k]
        n = len(items)
        if not n:
            raise ValueError("Missing collection")
        if index == 0:
            fields = list(items[0])
        assert all(list(x) == fields for x in items)
        mat = np.array([list(x.values()) for x in items], dtype=np.float64)
        choices = np.random.Generator(np.random.PCG64(seed + index)).integers(n, size=(repeats, n))
        counts = np.zeros((repeats, n))
        np.add.at(counts, (np.arange(repeats)[:, None], choices), 1)
        assert np.all(counts.sum(1) == n)
        mu, draws = mat.mean(0), counts @ mat / n
        groups[k] = (mu, draws)
        collect[k] = dict(n=n, seed=seed + index, rates=rate(fields, mu, draws))

    assert sum(x["n"] for x in collect.values()) == len(records)

    def macro(order):
        return rate(fields, *(np.mean([groups[k][i] for k in order], axis=0) for i in (0, 1)))

    pools = {"core": macro(r.CORE), "bilingual": macro(r.BILINGUAL)} if fresh else {"dev": macro(keys)}
    return dict(collections=collect, macro=pools, repeats=repeats)


def retained(y, arm, view):
    performance = {k: y[f"vs-bound-{arm}-{view}:" + k]["interval"][0] for k in THRESHOLDS}
    response = y[f"sensitivity-{arm}-{view}:exact"]["interval"][0]
    return dict(
        floors=performance,
        response=response,
        passed=all(performance[k] >= limit for k, limit in THRESHOLDS.items()) and response > 0,
    )


def nominate(stats):
    x = stats["macro"]["dev"]
    tests = {
        f"{v}-{b}": x[f"vs-{b}-forecast-{v}:exact:pair"]["interval"][0]
        for v, b in product(r.VIEWS, ("posterior", "shifted"))
    }
    credit = all(t > 0 for t in tests.values())
    short = "forecast" if credit else "posterior"
    floors = {v: retained(x, short, v) for v in r.VIEWS}
    eligible = all(check["passed"] for check in floors.values())
    return dict(
        geometry_floors=tests,
        geometry_advantage=credit,
        short=short,
        retention=floors,
        meets_development=eligible,
        for_cost=short if eligible else "bound",
    )


def measure(records, names):
    # Count each physical call once. Endpoint and spelling use nested clocks.
    result = {}
    for arm, v in product(("qwen", *names), r.VIEWS):
        name = arm + "-" + v
        selected = [s for doc in records for s in doc["scores"][name] if s["timing"]]
        assert len(selected) > 0 and all(
            [t["sweep"] for t in x["timing"]] == [0, 1, 2] for x in selected
        )
        calls = [t for x in selected for t in x["timing"]]

        def time(field):
            ns = np.array([t[field] for t in calls], np.float64).reshape(-1, 3)
            assert np.isfinite(ns).all() and (ns > 0).all()
            total = ns.sum(0) / 1e9
            return dict(
                seconds=total.tolist(),
                median_seconds=float(np.median(total)),
                median_ms=float(np.median(ns) / 1e6),
                p95_ms=float(np.percentile(ns, 95) / 1e6),
                p99_ms=float(np.percentile(ns, 99) / 1e6),
            )

        y = dict(
            calls=len(calls),
            questions=len(selected),
            original=sum(int(x["exact"]) for x in selected),
            exact=sum(int(t["exact"]) for t in calls),
            unchanged=sum(int(t["identical"]) for t in calls),
            full=time("ns"),
        )
        if arm != "qwen":
            y.update(
                physical=time("physical"),
                spelling=sum(int(t["spelling"]) for t in calls),
                both_criteria=sum(int(t["both_criteria"]) for t in calls),
            )
        seconds = sum(y["full"]["seconds"])
        for dest, key in (("spelling", "spelling"), ("both", "both_criteria"), ("exact", "exact")):
            n = y.get(key, y["exact"])
            y["seconds_per_" + dest] = seconds / n if n else None
        result[name] = y
    assert len({x["questions"] for x in result.values()}) == 1
    return result


def decision(stats, clock, cost, short, systems, reference, *, allow):
    device = devices(systems, reference)
    nref = reference["parameters"]["learned"]
    models = systems["models"]
    n = models[cost]["inventory"]["total"]
    smaller = models[short]["inventory"]["total"] < models["bound"]["inventory"]["total"]
    assert cost in ("bound", short) and nref == 2127532032

    def evaluate(pool, keys):
        macros = stats["macro"][pool]
        groups = stats["collections"]
        coverage = all(groups[k]["n"] >= r.MIN[k] for k in keys)
        doc = {}
        for v in r.VIEWS:

            def minimum(k, lower=False):
                return min(
                    groups[group]["rates"][k]["interval"][0]
                    if lower
                    else groups[group]["rates"][k]["value"]
                    for group in keys
                )

            margin = min(minimum(f"vs-bound-{short}-{v}:" + m) for m in ("exact", "spelling"))
            gate = retained(macros, short, v)
            ref = clock[pool]["qwen-" + v]
            ours = clock[pool][cost + "-" + v]
            assert ref["questions"] == ours["questions"] == 32 * len(keys)
            doc[v] = dict(
                floor=gate,
                worst_collection=margin,
                sensitive=macros[f"sensitivity-{cost}-{v}:exact"]["interval"][0],
                sees_image=macros[f"sensitivity-qwen-{v}:exact"]["interval"][0],
                spelling=minimum(f"vs-qwen-{cost}-{v}:spelling", True),
                repeatable=all(p["unchanged"] == p["calls"] for p in (ref, ours)),
                pass_ratio=ref["full"]["median_seconds"] / ours["full"]["median_seconds"],
                median_ratio=ref["full"]["median_ms"] / ours["full"]["median_ms"],
                p95_ratio=ref["full"]["p95_ms"] / ours["full"]["p95_ms"],
            )
        quality = coverage and all(
            v["sensitive"] > 0 and v["sees_image"] > 0 and v["spelling"] >= -0.03 for v in doc.values()
        )
        preserve = bool(
            coverage
            and allow
            and smaller
            and all(v["floor"]["passed"] and v["worst_collection"] >= -0.03 for v in doc.values())
        )
        valid_clock = bool(device) and all(v["repeatable"] for v in doc.values())
        fast = valid_clock and all(v["pass_ratio"] >= 100 for v in doc.values())
        typical = fast and all(v["median_ratio"] >= 100 for v in doc.values())
        return dict(
            eligible=coverage,
            views=doc,
            quality=quality,
            retention=preserve,
            clock_valid=valid_clock,
            hundredfold_pass=fast,
            hundredfold_typical=typical,
            matched_size=quality and n <= 21275320,
            matched_pass=quality and fast,
            matched_typical=quality and typical,
        )

    core = evaluate("core", r.CORE)
    narrow = evaluate("bilingual", r.BILINGUAL)
    return dict(
        core=core,
        bilingual=narrow,
        cost_model=cost,
        device=device,
        entries=n,
        comparison_entries=nref,
        size_ratio=nref / n,
        propose_replacement=core["retention"],
    )
