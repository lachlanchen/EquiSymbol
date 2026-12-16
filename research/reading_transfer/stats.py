"""Page-paired intervals across both scan qualities. Keep language and print sources intact."""

from __future__ import annotations

import numpy as np

from research.visual_reading import grade as old, reserve as r
from .learning import ARMS

SEED = 412972
REPS = 10000
BASE = "original"
EXTERNAL = "qwen"
SYSTEMS = (BASE, *ARMS)
COMPETITIONS = ((ARMS[1], ARMS[0]), (ARMS[0], BASE), (ARMS[1], BASE))


def rows(group, arm):
    return [dict(key=g["key"], scores=g["systems"][arm]) for g in group]


def per_page(choices):
    def q(k):
        return choices[k].mean(1)

    def both(k):
        return choices[k].prod(1).astype(float)

    out = {}

    def add(label, k):
        out[label] = q(k)
        out[label + "-both"] = both(k)

    for label in ("glyph", "glyph-erased"):
        add(label, label)
    for v in r.VIEWS:
        add(v, "joint-" + v)
        for suffix in ("-spelling", "-joint-hit", "-erased"):
            add(v + suffix, "joint-" + v + suffix)
    for suffix in ("", "-both", "-spelling", "-joint-hit"):
        out["print" + suffix] = np.mean([out[v + suffix] for v in r.VIEWS], axis=0)
    return out


def external(choices):
    out = {}
    for v in (*r.VIEWS, "question"):
        x = choices["qwen-" + v]
        out[v] = x.mean(1)
        out[v + "-both"] = x.prod(1).astype(float)
    for suffix in ("", "-both"):
        out["print" + suffix] = np.mean([out[v + suffix] for v in r.VIEWS], axis=0)
    return out


def systems(group):
    tables = {}
    counts = {}
    for arm in SYSTEMS:
        choices, raw = old.binary(rows(group, arm))
        tables[arm] = per_page(choices)
        counts[arm] = {k: v for k, v in raw.items() if k.startswith(("joint-", "glyph"))}
        if arm == BASE:
            tables[EXTERNAL] = external(choices)
            counts[EXTERNAL] = {k: v for k, v in raw.items() if k.startswith("qwen-")}
    return tables, counts


def summary(series):
    v = series[0]
    low, high = old.interval(series[1:])
    return dict(value=float(v), interval=[low, high])


def report(data):
    arms = {}
    for a, metrics in data.items():
        arms[a] = {s: summary(x) for s, x in metrics.items()}
    transfers = {}
    for a, b in COMPETITIONS:
        transfers[a + "/" + b] = {k: summary(x - data[b][k]) for k, x in data[a].items()}
    comparisons = {}
    for arm in SYSTEMS:
        analysis = {}
        for v in r.VIEWS:
            ref = data[EXTERNAL][v]
            analysis[v] = dict(
                reading=summary(data[arm][v] - data[arm][v + "-erased"]),
                generator=summary(ref - data[EXTERNAL]["question"]),
                extraction=summary(data[arm][v] - ref),
                spelling=summary(data[arm][v + "-spelling"] - ref),
                correct_in_both=summary(data[arm][v + "-joint-hit"] - ref),
                two_questions=summary(data[arm][v + "-both"] - data[EXTERNAL][v + "-both"]),
            )
        comparisons[arm] = analysis
    return dict(rates=arms, continuations=transfers, views=comparisons)


def bootstrap(sample, draws=REPS):
    rng = np.random.Generator(np.random.PCG64(SEED))
    assert set(s["key"] for s in sample) == set(r.NAMES)
    panels = {}
    means = {}
    for key in r.NAMES:
        group = [s for s in sample if s["key"] == key]
        n = len(group)
        assert 0 < n <= 128
        tables, counts = systems(group)
        pick = rng.integers(0, n, size=(draws, n))
        idx = np.vstack((np.arange(n), pick))
        res = {}
        for arm, fields in tables.items():
            res[arm] = {}
            for name, x in fields.items():
                values = x[idx].mean(1)
                res[arm][name] = values
                totals = means.setdefault(arm, {})
                totals[name] = totals.get(name, 0) + values / len(r.NAMES)
        panels[key] = dict(n=n, counts=counts, **report(res))
    return dict(collections=panels, macro=report(means))


def decide(scores):
    overall = scores["macro"]
    source = scores["collections"]
    decisions = {}
    for a, b in COMPETITIONS:
        label = a + "/" + b
        rate = overall["continuations"][label]
        pair = rate["print-both"]["interval"][0] > 0
        sensitivity = all(overall["views"][a][v]["reading"]["interval"][0] > 0 for v in r.VIEWS)
        smallest = min(g["continuations"][label]["print"]["value"] for g in source.values())
        decisions[label] = dict(
            paired=pair,
            sensitive=sensitivity,
            floor=smallest,
            passes=pair and sensitivity and smallest >= -0.02,
        )
    ordinary, interaction = ARMS

    def qualifies(a):
        return decisions[a + "/" + BASE]["passes"]

    choice = BASE
    if qualifies(ordinary):
        choice = ordinary
    if qualifies(interaction) and (choice == BASE or decisions[interaction + "/" + ordinary]["passes"]):
        choice = interaction
    return dict(comparisons=decisions, preferred=choice)


def matched(scores, systems_info, gen, prices):
    refs = scores["macro"]["views"]
    out = {}
    n = gen["parameters"]["learned"]
    assert n == 2_127_532_032
    for arm in ARMS:
        views = {}
        size = systems_info["models"][arm]["inventory"]["total"]
        hardware = old.devices(systems_info, gen)
        for v in r.VIEWS:
            actual = prices[arm]["joint-" + v]
            expensive = prices[arm]["qwen-" + v]
            lower = {
                m: min(c["views"][arm][v][m]["interval"][0] for c in scores["collections"].values())
                for m in ("extraction", "spelling", "correct_in_both")
            }
            views[v] = dict(
                generator=refs[arm][v]["generator"]["interval"][0] > 0,
                sensitive=refs[arm][v]["reading"]["interval"][0] > 0,
                floors=lower,
                correct=actual["exact"],
                unchanged=all(p["unchanged"] == p["calls"] for p in (actual, expensive)),
                ratio=expensive["full"]["median_seconds"] / actual["full"]["median_seconds"],
            )
        quality = all(v["generator"] and v["floors"]["extraction"] >= -0.03 for v in views.values())
        joint = all(v["generator"] and v["floors"]["correct_in_both"] >= -0.03 for v in views.values())
        fast = bool(hardware) and all(v["unchanged"] and v["ratio"] >= 100 for v in views.values())
        out[arm] = dict(
            hardware=hardware,
            parameters=size,
            weight_ratio=n / size,
            extraction=quality,
            with_spelling=joint,
            views=views,
            matched_100x_parameters=n >= 100 * size and quality,
            matched_100x_time=fast and quality,
            matched_100x_time_with_spelling=fast and joint,
        )
    return out
