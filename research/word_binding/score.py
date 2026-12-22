"""Photo-level uncertainty with question weighting and explicit direction."""

from collections import defaultdict
import math
import numpy as np
from .study import SEED, MODES, VIEWS

BASES = ("patch", "distribution")
GROUPS = (
    "all",
    "narrow",
    "short",
    "unseen",
    "not_answer",
    "window_equal",
    "window_different",
)
METRICS = ("hit", "iou", "exact", "joint")


def outcome(found, correct, ended):
    return dict(
        iou=found,
        hit=found >= 0.5,
        exact=bool(correct),
        joint=bool(correct and found >= 0.5),
        finished=ended,
    )


def deltas(grade):
    v = grade["views"]
    x = v["intact"]
    base = x["binding"]
    other = {k: x[k] for k in MODES + BASES if k != "binding"}
    other.update({k: v[k]["binding"] for k in VIEWS[1:]})
    return {
        key + "_" + metric: float(base[metric]) - float(obj[metric])
        for key, obj in other.items()
        for metric in METRICS
    }


def counts(data):
    return {
        key: sum(x[key] for x in data) for key in ("hit", "joint", "exact", "finished")
    } | {"iou": math.fsum(x["iou"] for x in data) / len(data)}


def group(rows):
    if not rows:
        return dict(n=0)
    out = {}
    for view in VIEWS:
        out[view] = {
            k: counts([r["views"][view][k] for r in rows])
            for k in rows[0]["views"][view]
        }
    return dict(
        n=len(rows),
        photos=len({r["image"] for r in rows}),
        offered=sum(r["best"] >= 0.5 for r in rows),
        best=math.fsum(r["best"] for r in rows) / len(rows),
        views=out,
    )


def intervals(rows, draws=10000):
    grouped = defaultdict(list)
    for i, r in enumerate(rows):
        grouped[r["image"]].append(i)
    x = [deltas(r) for r in rows]
    keys = sorted(x[0])
    y = np.asarray([[r[k] for k in keys] for r in x])
    g = np.stack([y[ids].sum(0) for ids in grouped.values()])
    count = np.array([len(ids) for ids in grouped.values()])
    rng = np.random.Generator(np.random.PCG64(SEED))
    sample = []
    for start in range(0, draws, 128):
        b = rng.integers(len(g), size=(min(128, draws - start), len(g)))
        one = np.stack([np.bincount(row, minlength=len(g)) for row in b]).astype(float)
        sample.append((one @ g) / (one @ count)[:, None])
    low, high = np.percentile(np.vstack(sample), [2.5, 97.5], axis=0)
    return {
        k: dict(
            delta=y[:, i].mean().item(),
            low=float(low[i]),
            high=float(high[i]),
            gains=int((y[:, i] > 0).sum()),
            losses=int((y[:, i] < 0).sum()),
        )
        for i, k in enumerate(keys)
    }


def paired(cases, by_pair):
    return dict(
        n=len(cases),
        arms={
            k: dict(own=sum(z[0] for z in results), reversed=sum(z[1] for z in results))
            for k, results in by_pair.items()
        },
    )


def decision(u, pairs):
    def better(*keys):
        return min(u[k + "_hit"]["low"] for k in keys) > 0

    own = pairs["arms"]["binding"]
    question = better("erased", "exchanged", "blind") and own["own"] > own["reversed"]
    return dict(
        question=question,
        marginal=better("mean"),
        prediction=better("selection", "shuffle"),
        beats_peak=better("peak"),
        beats_large=better("large"),
        carry=question and better("peak"),
        within_three_points=u["distribution_hit"]["low"] > -0.03,
    )
