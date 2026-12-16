"""Replay forecast statistics from the final undisclosed vectors without a model."""

from __future__ import annotations

from collections import Counter
from math import fsum, sqrt
import sys
from time import perf_counter
import numpy as np

from research.glyph_law.future import direction as native
from research.stream_legend import sha, write, read

ARMS = ("detached", "displaced", "ahead")


def dot(a, b):
    return fsum(x * y for x, y in zip(a, b, strict=True))


def normalize(x):
    length = sqrt(dot(x, x))
    return [a / length if length else 0.0 for a in x]


def decompose(x, y, z, **outputs):
    x = list(map(float, x))
    delta = normalize([float(a) - b for a, b in zip(y, x, strict=True)])
    other = normalize([float(a) - float(b) for a, b in zip(y, z, strict=True)])
    eye = normalize(x)
    current = dot(eye, other)
    answers = dict(anchor_margin=-current, recession=-dot(eye, delta))
    for key in ARMS:
        u = normalize(list(map(float, outputs[key])))
        margin = dot(u, other)
        part = dot(eye, u) * current
        answers[key + "_raw"] = margin
        answers[key + "_removed"] = part
        answers[key] = margin - part
        answers[key + "_aligned"] = dot(u, delta)
    for k in ("detached", "displaced"):
        answers["ahead-" + k] = answers["ahead"] - answers[k]
    return answers


def band(a):
    ordered = np.sort(a)

    def quantile(p):
        r = (len(ordered) - 1) * p
        i = int(r)
        return (1 - (r - i)) * ordered[i] + (r - i) * ordered[i + 1]

    return [quantile(0.025), quantile(0.975)]


def replay(status, data, d, trials=10_000):
    rng = np.random.Generator(np.random.PCG64(8125934))
    fields = sorted(data)
    grid = np.zeros((1024, len(fields)))
    n = 0
    for i, item in enumerate(status):
        assert item["group"] == i // 256 and item["unit"] == i % 256
        if item["reason"] == "ok":
            grid[i] = [(data[k][n] + data[k][n + 1]) / 2 for k in fields]
            n += 2
    assert all(len(x) == n for x in data.values())
    errors = []
    statistics = []
    samples = []
    for g, label in enumerate(("opus_en", "opus_zh", "flores_en", "flores_zh")):
        sub = d["groups"][label]
        cases = status[g * 256 : g * 256 + 256]
        assert sub["tally"] == dict(Counter(v["reason"] for v in cases))
        if g % 2 == 0:
            index = rng.integers(0, 256, size=(trials, 256))
            weights = np.stack([np.bincount(a, minlength=256) for a in index]).astype(np.float64)
        valid = [j for j, row in enumerate(cases) if row["reason"] == "ok"]
        rows = grid[np.add(g * 256, valid)]
        w = weights[:, valid]
        simulated = (w @ rows) / w.sum(axis=1, keepdims=True)
        samples.append(simulated)
        means = rows.mean(0)
        statistics.append(means)
        for j, key in enumerate(fields):
            group = sub["measures"][key]
            errors.extend(
                np.subtract([means[j], *band(simulated[:, j])], [group["value"], *group["bounds"]])
            )
    all_means = np.mean(statistics, axis=0)
    all_scores = np.mean(samples, axis=0)
    for j, key in enumerate(fields):
        aggregate = d["macro"][key]
        errors.extend(
            np.subtract(
                [all_means[j], *band(all_scores[:, j])], [aggregate["value"], *aggregate["bounds"]]
            )
        )
    gate = all(
        len([v for v in status if v["group"] == g and v["reason"] == "ok"]) >= 128 for g in range(4)
    )
    passed = gate and all(
        band(all_scores[:, fields.index(k)])[0] > 0
        for k in ("ahead", "ahead-displaced", "ahead-detached")
    )
    assert passed == d["passed"]
    return dict(
        fields=len(fields),
        intervals=5 * len(fields),
        max_abs=float(max(map(abs, errors))),
        passed=passed,
    )


def main(pin):
    start = perf_counter()
    cg = native.src.bounds(8, False)
    dest = native.PUBLIC / "recount.json"
    if dest.exists() or not pin or sha(native.RESULT) != pin:
        raise ValueError("Supply the signed forecast statistic once")
    d = read(native.RESULT)
    assert d["code"] == sha(native.__file__) and d["protocol"] == native.PLAN
    for file, digest in d["files"].items():
        assert sha(native.LOCAL / file) == digest
    states = read(native.LOCAL / "status.json")
    assert len(states) == 1024
    assert len({v for s in states for v in s["ids"]}) == 2048
    with np.load(native.LOCAL / "vectors.npz", allow_pickle=False) as all_values:
        vectors = {k: all_values[k] for k in all_values}
    n = d["requests"]
    assert set(vectors) == {"x", "y", "z", *ARMS}
    assert all(
        v.shape == (n, 384) and v.dtype == np.float32 and np.isfinite(v).all() for v in vectors.values()
    )
    rows = [decompose(**{k: v[i] for k, v in vectors.items()}) for i in range(n)]
    arrays = {k: np.array([row[k] for row in rows]) for k in rows[0]}
    with np.load(native.LOCAL / "metrics.npz", allow_pickle=False) as published:
        assert set(arrays) == set(published)
        merged = {k: published[k] for k in arrays}
    differences = [float(np.max(np.abs(arrays[k] - merged[k]))) for k in arrays]
    assert max(differences) < 1e-12
    at = 0
    for group in ("opus_en", "opus_zh", "flores_en", "flores_zh"):
        item = d["groups"][group]
        stop = at + 2 * item["tally"]["ok"]
        for key, v in merged.items():
            measures = item["measures"][key]
            selected = v[at:stop]
            assert (
                sum(selected == 0) == measures["ties"]
                and sum(selected > 0) == measures["plus"]
                and sum(selected < 0) == measures["minus"]
            )
        at = stop
    assert at == n
    errors = replay(states, arrays, d)
    assert errors["max_abs"] < 1e-12
    cost = native.src.receipt(cg, start)
    assert cost["seconds"] < 3600 and not cost["swap_bytes"]
    write(
        dest,
        dict(
            result=pin,
            code=sha(__file__),
            cases=n,
            largest_cell_error=max(differences),
            replay=errors,
            cost=cost,
        ),
    )
    print("terminal", sha(dest), len(arrays))


if __name__ == "__main__":
    main(*sys.argv[1:])
