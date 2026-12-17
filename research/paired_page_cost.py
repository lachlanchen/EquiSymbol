"""Recount the two-page-view clocks and show sensitivity to article mix.

No networks, predicted letters or accepted answers are opened. The input is
the sealed list of grades and measured request durations. The resampling is
a secondary description of the timed subset, never a model selection rule.
"""

import json
import gzip
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path("evidence/stream-v1")
LOCAL = Path(".local/stream-v1")
TASKS = {
    "direct": ("context-words", "fresh-result.json", "fresh-grades.gz", "nominee"),
    "phrases": ("visual-phrases", "result.json", "grades.gz", "bound"),
}
COHORTS = ("en-news", "en-reviews", "zh-news", "zh-reviews")
VIEWS = ("sans", "serif")
N = 16
DRAWS = 10000
SEED = 603265


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def matched(rows, key, reference):
    """Rows contain two questions with three timed calls per question."""
    times, marks = [], []
    label = "exact" if key.startswith("qwen-") else "spelling"
    for doc in rows:
        samples = doc["scores"][key]
        assert [s["slot"] for s in samples] == [0, 1]
        timing = [s["timing"] for s in samples]
        assert all([z["sweep"] for z in run] == [0, 1, 2] for run in timing)
        for source, repeats in zip(samples, timing, strict=True):
            assert all(
                t["ns"] > 0 and (not t["identical"] or t[label] == source[label]) for t in repeats
            )
        times.append([[t["ns"] for t in run] for run in timing])
        marks.append([[int(t[label]) for t in run] for run in timing])
    t, hits = np.array(times, dtype=np.int64), np.array(marks, dtype=np.int64)
    assert t.shape == hits.shape == (N * len(COHORTS), 2, 3)
    assert hits.sum() == reference[label] and reference["calls"] == hits.size
    assert np.array_equal(t.sum(axis=(0, 1)) / 1e9, reference["full"]["seconds"])
    assert np.median(t) / 1e6 == reference["full"]["median_ms"]
    assert np.percentile(t, 95) / 1e6 == reference["full"]["p95_ms"]
    assert abs(t.sum() / 1e9 / hits.sum() - reference["seconds_per_spelling"]) < 1e-12
    return t, hits


def ratios(g, s, idx):
    """Compute ratios directly from integer ns and binary spelling credits."""
    gt, gh = g[0][idx], g[1][idx]
    st, sh = s[0][idx], s[1][idx]
    if (gh.sum(axis=(1, 2, 3)) == 0).any() or (sh.sum(axis=(1, 2, 3)) == 0).any():
        raise ValueError("No finite cost per correct spelling in every resample")

    def unit(cost, hits):
        return cost.sum(axis=(1, 2, 3)) / hits.sum(axis=(1, 2, 3))

    def one(cost):
        return np.median(cost, axis=(1, 2, 3))

    def full(cost):
        return np.median(cost.sum(axis=(1, 2)), axis=1)

    return np.column_stack((full(gt) / full(st), one(gt) / one(st), unit(gt, gh) / unit(st, sh)))


def sensitivity(generator, reader, draws):
    index = np.arange(len(generator[0]))[None, :]
    actual = ratios(generator, reader, index)[0]
    value = np.concatenate([ratios(generator, reader, k) for k in np.array_split(draws, 40)])
    interval = np.quantile(value, [0.025, 0.975], axis=0)
    return {
        k: dict(ratio=float(actual[j]), interval=interval[:, j].tolist())
        for j, k in enumerate(("pass", "individual", "per_correct"))
    }


def main(study, pin):
    start = perf_counter()
    if not __debug__:
        raise RuntimeError("Validation requires Python checks")
    folder, result, ledger, arm = TASKS[study]
    src = ROOT / folder / result
    private = LOCAL / folder / ledger
    out = src.with_name("timed-articles.json")
    assert digest(src) == pin
    paper = json.loads(src.read_bytes())
    assert digest(private) == paper["ledger"]
    with gzip.open(private) as f:
        rows = list(map(json.loads, f))
    assert len(rows) == paper["articles"] == 385 == len({x["id"] for x in rows})
    trial = [d for name in COHORTS for d in [x for x in rows if x["key"] == name][:N]]
    assert len(trial) == N * len(COHORTS)
    ids = {x["id"] for x in trial}
    rng = np.random.Generator(np.random.PCG64(SEED))
    draws = np.hstack([i * N + rng.integers(N, size=(DRAWS, N)) for i in range(len(COHORTS))])
    reports = {}
    for view in VIEWS:

        def samples(method):
            k = method + "-" + view
            assert all(bool(x["timing"]) == (d["id"] in ids) for d in rows for x in d["scores"][k])
            return matched(trial, k, paper["timing"][k])

        check = sensitivity(samples("qwen"), samples(arm), draws)
        primary = paper["decision"]["views"][view]
        assert abs(check["pass"]["ratio"] - primary["ratio"]) < 1e-12
        assert abs(check["individual"]["ratio"] - primary["individual_ratio"]) < 1e-12
        reports[view] = check
    result = dict(
        study=study,
        result=pin,
        ledger=paper["ledger"],
        program=digest(Path(__file__)),
        articles=len(trial),
        draws=DRAWS,
        seed=SEED,
        views=reports,
        seconds=perf_counter() - start,
    )
    with out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(out, digest(out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
