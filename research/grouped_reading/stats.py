"""Document-resampled test for moving one long visual layer into repeated groups."""

from __future__ import annotations

import numpy as np

from research.reading_transfer.stats import (
    BASE,
    EXTERNAL,
    ARMS as PREVIOUS,
    REPS,
    per_page,
    external,
    rows,
    summary,
)
from research.visual_reading import grade as old, reserve as r
from .learning import ARMS

SEED = 603121
CONTROLS = (BASE, *PREVIOUS, "early", "missing")
SYSTEMS = (*CONTROLS, *ARMS)
COMPETITIONS = ((ARMS[1], ARMS[0]), *((a, b) for a in ARMS for b in CONTROLS))


def systems(group):
    tables = {}
    counts = {}
    for arm in SYSTEMS:
        if arm not in group[0]["systems"]:
            continue
        choices, raw = old.binary(rows(group, arm))
        tables[arm] = per_page(choices)
        counts[arm] = {k: v for k, v in raw.items() if k.startswith(("joint-", "glyph"))}
        if arm == BASE:
            tables[EXTERNAL] = external(choices)
            counts[EXTERNAL] = {k: v for k, v in raw.items() if k.startswith("qwen-")}
    return tables, counts


def report(data):
    arms = {}
    for a, metrics in data.items():
        arms[a] = {s: summary(x) for s, x in metrics.items()}
    transfers = {}
    for a, b in COMPETITIONS:
        if a not in data or b not in data:
            continue
        transfers[a + "/" + b] = {k: summary(x - data[b][k]) for k, x in data[a].items()}
    comparisons = {}
    for arm in SYSTEMS:
        if arm not in data:
            continue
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


def decide(scores, earlier, prices):
    overall = scores["macro"]
    source = scores["collections"]
    decisions = {}
    for a, b in COMPETITIONS:
        label = a + "/" + b
        if label not in overall["continuations"]:
            continue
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
    incumbent = earlier["reading"]
    matching = "missing" if earlier["latent"] else "early"
    if incumbent not in CONTROLS or matching != earlier["preferred"]:
        raise ValueError("Unknown previous decision")
    faster = {}
    for v in r.VIEWS:
        a, b = (prices[x]["joint-" + v] for x in ("grouped", matching))
        assert a["calls"] == a["unchanged"] == b["calls"] == b["unchanged"] == 384
        faster[v] = b["full"]["median_seconds"] / a["full"]["median_seconds"]
    eligible = (
        decisions["grouped/" + matching]["passes"]
        and decisions["grouped/" + incumbent]["passes"]
        and min(faster.values()) >= 1
    )
    return dict(
        comparisons=decisions,
        incumbent=incumbent,
        matched=matching,
        relative=faster,
        eligible=eligible,
        reading="grouped" if eligible else incumbent,
    )


def matched(scores, systems_info, gen, prices):
    refs = scores["macro"]["views"]
    out = {}
    n = gen["parameters"]["learned"]
    assert n == 2_127_532_032
    for arm in systems_info["models"]:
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
