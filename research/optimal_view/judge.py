"""Compare the size of the second view after every unreused image call is closed."""

from __future__ import annotations

from collections import Counter
import sys
import numpy as np
import pyarrow.parquet as pq

from research.reading_field import mark, recount, validation, study as d
from research.reading_field.study import c
from . import bench as b, audit
from .survey import HERE, OUT

SEED = 1200411
DRAWS = 10000
RESULT = d.HOME / "area-scores.jsonl.gz"
KEYS = ("anls", "exact", "literal", "stop", "invalid", "empty")
FROZEN = ("whole", "field")


def closed(current, reference):
    release = b.check("verified", current)
    recounting = d.read("recount", reference)
    base = d.read("result", recounting["result"])
    assert base["verified"] == {"8b": release["original"], "2b": release["small"]}
    receipt, inputs, original, rows = audit.closed(release["emit"], release["small"])
    assert (
        receipt["original"] == release["original"]
        and release["data"] == base["data"] == receipt["data"]
    )
    assert release["questions"] == release["observations_equal"] == d.TEST_COUNT
    earlier = list(c.consume(d.HOME / "scores.jsonl.gz", base["grades"]))
    assert len(earlier) == len(rows) == d.TEST_COUNT
    for a, u, v, r in zip(inputs, earlier, rows, original["8b"], strict=True):
        assert u["id"] == a["id"] == v["id"] == r["id"]
        assert u["i"] == a["index"] == v["index"] == r["index"]
        assert u["picture"] == a["rgb"] == v["rgb"] == r["rgb"]
        assert v["question"] == c.digest(a["question"]) == r["question"]
        b.check_fixed(r, v["arms"]["variable"]["region"])
    return receipt, inputs, earlier, original["8b"], rows, base


def responses(inputs, earlier, frozen, rows):
    i = 0
    for shard in validation.shards():
        with pq.ParquetFile(shard) as source:
            for batch in source.iter_batches(
                batch_size=32, columns=["questionId", "answers"], use_threads=False
            ):
                for r in batch.to_pylist():
                    item, prior, old, row = inputs[i], earlier[i], frozen[i], rows[i]
                    assert str(r["questionId"]) == item["id"]
                    refs = r["answers"]
                    assert c.digest(c.orjson.dumps(refs)) == prior["references"]
                    region = row["arms"]["variable"]["region"]
                    scores = {}
                    for mode, detail in (
                        row["arms"] | {k: old["arms"][k] for k in FROZEN}
                    ).items():
                        reply = detail["output"]["record"]
                        s = mark.grade(reply, refs)
                        assert s == recount.compare(reply, refs)
                        if mode in FROZEN:
                            assert s == prior["scores"]["8b-" + mode]
                        scores[mode] = s
                    yield dict(
                        i=i,
                        id=item["id"],
                        picture=item["rgb"],
                        scores=scores,
                        timed={k: a["busy_s"] for k, a in row["arms"].items()},
                        area=region["area"],
                        sites=region["sites"],
                        moved=region["fixed_box"] != region["box"],
                        changed_output=row["arms"]["variable"]["output"]["packet"]
                        != old["arms"]["field"]["output"]["packet"],
                    )
                    i += 1
    assert i == len(inputs)


def bounds(v):
    return np.quantile(v, (0.025, 0.975)).tolist()


def clustered(groups, x, n, reps=DRAWS):
    size = np.bincount(groups)
    totals = np.zeros((n, x.shape[1]))
    np.add.at(totals, groups, x)
    rng = np.random.Generator(np.random.PCG64(SEED))
    runs = np.empty((reps, x.shape[1]))
    for i in range(0, reps, 100):
        j = min(i + 100, reps)
        idx = rng.integers(0, n, size=(j - i, n))
        weights = np.zeros((j - i, n), np.int64)
        np.add.at(weights, (np.arange(j - i)[:, None], idx), 1)
        runs[i:j] = (weights @ totals) / (weights @ size)[:, None]
    return runs


def summarize(ledger, modes, reps=DRAWS):
    names = (*modes, *FROZEN)
    pages, groups = np.unique([x["picture"] for x in ledger], return_inverse=True)
    metrics = {
        k: np.array([[a["scores"][m][k] for m in names] for a in ledger], float)
        for k in KEYS
    }
    duration = np.array([[a["timed"][m] for m in modes] for a in ledger])
    if not np.all(np.isfinite(duration) & (duration > 0)):
        raise ValueError("Invalid timing")
    matrix = np.column_stack([metrics["anls"], metrics["exact"], duration])
    bootstrap = clustered(groups, matrix, len(pages), reps)
    starts = {"anls": 0, "exact": len(names), "s": 2 * len(names)}

    def single(m):
        i = names.index(m)
        metrics_here = dict(
            anls=float(metrics["anls"][:, i].mean()),
            bounds=bounds(bootstrap[:, i]),
            **{k: int(metrics[k][:, i].sum()) for k in KEYS[1:]},
        )
        if m in modes:
            metrics_here.update(
                mean_s=float(duration[:, i].mean()),
                median_s=float(np.median(duration[:, i])),
                busy_s=float(duration[:, i].sum()),
            )
        return metrics_here

    def diff(left, right):
        j, k = names.index(left), names.index(right)
        compared = left in modes and right in modes
        stats = {}
        for key, offset in starts.items():
            if key == "s" and not compared:
                continue
            per = matrix[:, offset + j] - matrix[:, offset + k]
            stats[key] = dict(
                delta=float(per.mean()),
                bounds=bounds(bootstrap[:, offset + j] - bootstrap[:, offset + k]),
                greater=int((per > 0).sum()),
                less=int((per < 0).sum()),
                equal=int((per == 0).sum()),
            )
        stats["improves"] = stats["anls"]["bounds"][0] > 0
        if compared:
            stats["speed_ratio"] = float(duration[:, k].sum() / duration[:, j].sum())
            stats["matched_quality_faster"] = bool(
                stats["s"]["bounds"][1] < 0 and stats["anls"]["bounds"][0] > -0.01
            )
        return stats

    v = {k: diff("variable", k) for k in names if k != "variable"}
    uniform = {k: diff(k, "whole") for k in modes if k != "variable"}
    if "full2560" in modes:
        uniform["large_minus_small"] = diff("full2560", "full1280")
    area = np.array([x["area"] / x["sites"] for x in ledger])
    assert np.all((area > 0) & (area <= 1))
    sizes = Counter(str(a["area"]) + "/" + str(a["sites"]) for a in ledger)
    q = [0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
    return dict(
        questions=len(ledger),
        images=len(pages),
        seed=SEED,
        draws=reps,
        arms={k: single(k) for k in names},
        variable_minus=v,
        uniform_minus_whole=uniform,
        coverage=dict(
            quantiles=q,
            fractions=np.quantile(area, q).tolist(),
            histogram=dict(sizes),
            changed=sum(a["moved"] for a in ledger),
            different_replies=sum(a["changed_output"] for a in ledger),
            full_page=int((area == 1).sum()),
        ),
        improves_fixed=v["field"]["improves"],
        offer=all(v[k]["improves"] for k in ("field", "whole", "full1280")),
        timing="Standalone Variable and Full. No timing contrasts with the prior shared trace.",
    )


def run(current, reference):
    tick = b.start("result")
    bound = b.binding() | c.pins(
        [
            HERE / "judge.py",
            HERE / "audit.py",
            d.R / "recount.py",
            d.E / "result.json",
            d.E / "recount.json",
            OUT / "verified.json",
        ]
    )
    receipt, inputs, earlier, original, rows, base = closed(current, reference)
    ledger = list(responses(inputs, earlier, original, rows))
    stats = summarize(ledger, receipt["modes"])
    assert stats["images"] == 500 and stats["questions"] == d.TEST_COUNT
    for m in FROZEN:
        original_arm = base["arms"]["8b-" + m]
        for k in KEYS:
            assert abs(original_arm[k] - stats["arms"][m][k]) < 1e-11
    grades = c.rows(RESULT, ledger)
    b.publish(
        "result",
        tick,
        dict(verified=current, recount=reference, grades=grades, **stats),
        bound,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
