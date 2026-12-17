"""Document-resampled test for matched visual language bodies."""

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
from .learning import MODES as ARMS

SEED = 603160
CONTROLS = (BASE, *PREVIOUS, "early", "missing", "deletion", "grouped")
SYSTEMS = (*CONTROLS, *ARMS)
COMPETITIONS = (
    ("aligned", "direct"),
    ("aligned", "next"),
    ("next", "direct"),
    *((a, b) for a in ARMS for b in CONTROLS),
)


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


def decide(scores, drawing):
    total = scores["macro"]
    groups = scores["collections"]
    candidates = {}
    for a, b in COMPETITIONS:
        label = a + "/" + b
        delta = total["continuations"][label]
        candidates[label] = dict(
            both=delta["print-both"]["interval"][0] > 0,
            positive_over_erasure=all(
                total["views"][a][v]["reading"]["interval"][0] > 0 for v in r.VIEWS
            ),
            individual_floor=min(g["continuations"][label]["print"]["value"] for g in groups.values()),
            spelling=delta["print-spelling"]["value"],
        )
    d = candidates["aligned/direct"]
    predict = (
        d["both"]
        and candidates["aligned/next"]["both"]
        and d["individual_floor"] >= -0.03
        and d["positive_over_erasure"]
    )
    nominee = "aligned" if predict else "direct"
    c = candidates[nominee + "/grouped"]
    compare = drawing["models"][nominee]["reference"]
    retention = all(compare[k]["retained"] for k in ("hidden", "visible"))
    eligible = c["both"] and c["individual_floor"] >= -0.03 and c["spelling"] >= -0.02 and retention
    return dict(
        prediction=predict,
        nominee=nominee,
        retention=retention,
        eligible=eligible,
        comparisons=candidates,
        next_trial=("confirmation" if eligible else "diagnostic"),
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
        quality = all(
            v["generator"] and v["sensitive"] and v["floors"]["spelling"] >= -0.03
            for v in views.values()
        )
        joint = all(v["generator"] and v["floors"]["correct_in_both"] >= -0.03 for v in views.values())
        fast = bool(hardware) and all(v["unchanged"] and v["ratio"] >= 100 for v in views.values())
        out[arm] = dict(
            hardware=hardware,
            parameters=size,
            weight_ratio=n / size,
            spelling=quality,
            with_spelling=joint,
            views=views,
            matched_100x_parameters=n >= 100 * size and quality,
            matched_100x_time=fast and quality,
            matched_100x_time_with_spelling=fast and joint,
        )
    return out
