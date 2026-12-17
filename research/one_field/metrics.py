"""Paired document inference, common time units, no missing-case deletion."""

from __future__ import annotations
from statistics import median
import numpy as np

SEED = 603172
DRAWS = 10000


def estimates(cluster, data, contrasts, *, draws=DRAWS, rng=None):
    """Aggregate repeated questions within each independent document before resampling.

    Counts and denominators travel together. Do not average document means across
    documents of unequal size. All methods and contrasts use identical draws.
    """
    rng = rng if rng is not None else np.random.Generator(np.random.PCG64(SEED))
    if not data or len(data) != len(cluster) or not draws:
        raise ValueError("Require one cluster address per row")
    ids = {}
    groups = np.array([ids.setdefault(key, len(ids)) for key in cluster], dtype=np.int64)
    names = tuple(data[0])
    assert names and all(d.keys() == data[0].keys() for d in data)
    rows = np.array([[d[k] for k in names] for d in data], dtype=np.float64)
    if not np.isfinite(rows).all() or rows.min() < 0 or rows.max() > 1:
        raise ValueError("Score out of range")
    counts = np.bincount(groups, minlength=len(ids))
    n = len(ids)
    scores = np.zeros((n, len(names)), dtype=np.float64)
    np.add.at(scores, groups, rows)
    # Use a compact table of multiplicities. The only large object is a small
    # block of document draws, independent of the number of measurements.
    values = np.empty((draws + 1, len(names)), dtype=np.float64)
    values[0] = scores.sum(0) / len(groups)
    for start in range(0, draws, 128):
        b = min(128, draws - start)
        choices = rng.integers(0, n, size=(b, n))
        weights = np.bincount((choices + np.arange(b)[:, None] * n).ravel(), minlength=b * n).reshape(
            b, n
        )
        denominator = weights @ counts
        values[start + 1 : start + 1 + b] = (weights @ scores) / denominator[:, None]
    fields = {name: a for name, a in zip(names, values.T, strict=True)}
    for measure, minuend, subtrahend in contrasts:
        if measure in fields:
            raise ValueError("Repeated column")
        fields[measure] = fields[minuend] - fields[subtrahend]
    return fields


def report(values, n, docs):
    return dict(
        n=n,
        documents=docs,
        measures={
            k: dict(mean=float(v[0]), interval=np.percentile(v[1:], [2.5, 97.5]).tolist())
            for k, v in values.items()
        },
    )


def summarize(cluster, data, pairs, **kwargs):
    return report(estimates(cluster, data, pairs, **kwargs), len(cluster), len(set(cluster)))


def latency(sweeps):
    assert sweeps and all(len(s) == len(sweeps[0]) and s for s in sweeps)
    ns = np.array(sweeps, dtype=np.float64)
    if not np.isfinite(ns).all() or ns.min() <= 0:
        raise ValueError("Clock must advance on every request")
    secs = ns.sum(axis=1) / 1e9
    return dict(
        n=ns.shape[1],
        passes=len(sweeps),
        seconds=secs.tolist(),
        median_seconds=median(secs.tolist()),
        median_ms=float(np.median(ns) / 1e6),
        p95_ms=float(np.percentile(ns, 95) / 1e6),
        p99_ms=float(np.percentile(ns, 99) / 1e6),
    )


def energy(before, after):
    if not all(len(x.get("boards", [])) == 1 for x in (before, after)):
        return dict(uuid=None, joules=None)
    a, b = [x["boards"][0] for x in (before, after)]
    assert a["uuid"] == b["uuid"]
    delta = b["millijoules"] - a["millijoules"]
    if delta < 0:
        raise ValueError("Non-monotone energy counter")
    return dict(uuid=a["uuid"], joules=delta / 1000)


def speed(ours, theirs, match, stable):
    def ratio(key):
        return theirs[key] / ours[key] if match else None

    full = ratio("median_seconds")
    single = ratio("median_ms")
    return dict(
        same_board=bool(match),
        repeatable=bool(stable),
        ratio=full,
        single_ratio=single,
        hundred=bool(stable and full and full >= 100),
        individual=bool(stable and single and single >= 100),
    )
