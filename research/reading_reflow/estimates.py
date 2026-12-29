"""Paired resampling by source title or cause, including missing/failed calls."""

from collections import Counter, defaultdict
import numpy as np
from . import study as s

SCORES = (
    "balanced",
    "positive",
    "negative",
    "location",
    "proposed",
    "together",
    "both_location",
    "proposals",
    "failures",
    "caps",
    "windows",
    "released",
    "multi",
    "cut",
    "holes",
    "inserted",
    "good_gaps",
    "bad_gaps",
    "missed_gaps",
    "marks",
    "visible",
)
RATIOS = (
    ("edit", "edits", "marks"),
    ("ink", "ink_edits", "visible"),
    ("retention", "positive", "proposals"),
)
CONTRASTS = (
    ("region", "original"),
    ("flow", "original"),
    ("region", "separate"),
    ("region", "point"),
    ("point", "flow"),
    ("separate", "original"),
    ("region", "general"),
    ("original", "general"),
    ("typed", "general"),
    ("point", "general"),
    ("flow", "general"),
)


def pair(pos, neg):
    accurate = pos["exact"] and pos["offered"]
    refuse = neg["declined"]
    r = Counter()
    r.update(
        positive=int(accurate),
        negative=int(refuse),
        proposed=int(pos["exact"]),
        together=int(accurate and refuse),
        location=int(pos["location"] and pos["offered"]),
        both_location=int(pos["location"] and pos["offered"] and refuse),
        proposals=int(pos["exact"]),
        cut=int(pos["exact"] and not pos["offered"]),
    )
    r["balanced"] = 0.5 * (r["positive"] + r["negative"])
    for v in (pos, neg):
        r.update(
            failures=int(v["failure"]),
            caps=int(v["cap"]),
            seconds=v["seconds"],
            windows=v["windows"],
            released=int(v["offered"]),
            multi=int(v["windows"] > 1),
        )
    if "visual" in pos:
        if not r["failures"]:
            assert pos["visual"] == neg["visual"]
        r.update(pos["visual"])
    return dict(r)


def conditions(rows):
    clusters = defaultdict(dict)
    for row in rows:
        k = row["group"]
        assert row["absent"] not in clusters[k]
        clusters[k][row["absent"]] = row["laws"]
    groups = []
    for k, v in sorted(clusters.items()):
        assert set(v[True]) == set(v[False]) and len(v) == 2
        groups.append(
            {arm: pair(v[False][arm], v[True][arm]) for arm in sorted(v[False])}
        )
    return groups


def interval(a):
    if not np.isfinite(a[0]):
        return None
    if not np.isfinite(a[1:]).all():
        return {
            "value": float(a[0]),
            "interval": None,
            "undefined": int((~np.isfinite(a[1:])).sum()),
        }
    return {
        "value": float(a[0]),
        "interval": np.quantile(a[1:], [0.025, 0.975]).tolist(),
    }


def study(rows):
    groups = conditions(rows)
    n = len(groups)
    methods = sorted(groups[0])
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    picks = rng.integers(n, size=(10000, n))
    weights = np.empty((10001, n), np.float64)
    weights[0] = 1
    weights[1:] = np.bincount(
        (picks + np.arange(len(picks))[:, None] * n).reshape(-1),
        minlength=n * len(picks),
    ).reshape(-1, n)
    samples = {}
    values = {}
    for arm in methods:
        keys = sorted(groups[0][arm])
        table = np.asarray(
            [[row[arm][name] for name in keys] for row in groups], np.float64
        )
        batch = dict(zip(keys, (weights @ table).T))
        metrics = {k: batch[k] / n for k in SCORES if k in batch}
        with np.errstate(invalid="ignore", divide="ignore"):
            for name, hi, lo in RATIOS:
                if hi in batch:
                    metrics[name] = batch[hi] / batch[lo]
        metrics["seconds"] = batch["seconds"]
        samples[arm] = metrics
        values[arm] = dict(
            totals={
                k: float(v[0]) if k in ("seconds", "balanced") else int(v[0])
                for k, v in batch.items()
            },
            estimates={k: interval(a) for k, a in metrics.items()},
        )
    differences = {}
    for a, b in CONTRASTS:
        if a not in samples or b not in samples:
            continue
        x, y = samples[a], samples[b]
        paired = {}
        for k in sorted(x.keys() & y.keys()):
            if k in ("marks", "visible", "retention"):
                continue
            if k == "seconds":
                paired["speed"] = interval(y[k] / x[k])
            else:
                paired[k] = interval(x[k] - y[k])
        for k in ("positive", "negative", "together", "location"):
            paired[k]["wins"] = sum(g[a][k] > g[b][k] for g in groups)
            paired[k]["losses"] = sum(g[a][k] < g[b][k] for g in groups)
        differences[a + "-" + b] = paired
    return dict(n=n, methods=values, paired=differences)


def qualify(stats, confirmed):
    new = stats["further"]
    en = new["en"]["clean"]
    a = en["methods"]["region"]["estimates"]
    p = en["paired"]

    def lo(r, k):
        return r[k]["interval"][0]

    def lower(r, name):
        return r[name]["interval"][1] < 0

    both = all(confirmed.values())
    original = p["region-original"]
    primary = dict(
        enough=confirmed["en"],
        balanced=lo(original, "balanced") > 0,
        positive=lo(original, "positive") > 0,
        negative=lo(original, "negative") > -0.05,
        level=a["balanced"]["value"] > 0.5,
        answers=a["positive"]["value"] >= 0.25,
        refusals=a["negative"]["value"] >= 0.25,
        retained=bool(a["retention"] and a["retention"]["value"] >= 0.75),
        edits=a["edit"]["value"]
        < en["methods"]["original"]["estimates"]["edit"]["value"],
        visible=a["ink"]["value"]
        < en["methods"]["original"]["estimates"]["ink"]["value"],
    )
    advances = {
        v: lo(new["en"][v]["paired"]["region-original"], "positive") > 0
        for v in s.VIEWS[1:]
    }
    chinese = {
        v: all(
            lo(new["zh"][v]["paired"]["region-original"], k) > -0.05
            for k in ("positive", "negative")
        )
        for v in s.VIEWS
    }
    border = p["flow-original"]
    spaces = lo(border, "balanced") > 0 and border["edit"]["value"] < 0
    regional = p["region-point"]
    region = lo(regional, "positive") > 0 and lower(regional, "ink")
    ratios = {k: new[k]["clean"]["paired"]["region-general"] for k in s.LANG}
    speed = {
        k: confirmed[k]
        and lo(r, "speed") > 100
        and all(lo(r, name) > -0.05 for name in ("positive", "negative", "balanced"))
        for k, r in ratios.items()
    }
    return dict(
        primary=all(primary.values()),
        checks=primary,
        improvement=advances,
        retention=chinese,
        optional=both
        and all(primary.values())
        and all(advances.values())
        and all(chinese.values()),
        region=confirmed["en"] and region,
        spaces=confirmed["en"] and spaces,
        speed=speed,
        hundred=all(speed.values()),
    )
