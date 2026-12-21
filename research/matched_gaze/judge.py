"""Evaluate both assignments only when the fixed and variable editions are closed."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import sys

import numpy as np
import pyarrow.parquet as pq

from research.optimal_view import bench, judge as original
from research.reading_field import validation, mark, recount
from research.reading_field.study import c, HOME
from . import series as s, rotation

LEDGER = HOME / "rotation-scores.jsonl.gz"
SEED = rotation.SEED
REPS = 10000


def gate(verified, density):
    status = s.read("verified", verified)
    release = s.read("emit", status["emit"])
    old = bench.check("result", density)
    assert (
        old["verified"] == release["verified"] and status["order"] == release["order"]
    )
    assert status["questions"] == old["questions"] == release["rows"] == 2801
    assert status["returned"] == 5602 and status["calls"] == release["tally"]
    items, intact, sigma, done = s.lineage(release)
    previous = list(c.consume(original.RESULT, old["grades"]))
    for i, (r, q, k) in enumerate(zip(items, done, previous, strict=True)):
        assert r["id"] == q["id"] == k["id"] and k["i"] == q["index"] == i
        assert r["rgb"] == q["rgb"] == k["picture"] == items[sigma[i]]["rgb"]
        assert sigma[i] == q["donor"]
        for m in s.MODES:
            assert q["arms"][m]["own"] == intact[i][m]["request"]
            assert q["arms"][m]["box"] == intact[sigma[i]][m]["region"]["box"]
    return items, intact, sigma, done, previous, old


def labels():
    for shard in validation.shards():
        with pq.ParquetFile(shard) as source:
            for batch in source.iter_batches(
                batch_size=32, columns=["questionId", "answers"], use_threads=False
            ):
                for r in batch.to_pylist():
                    yield str(r["questionId"]), r["answers"]


def collect(items, intact, sigma, done, earlier):
    for i, (x, y, j, v, p, (item, refs)) in enumerate(
        zip(items, intact, sigma, done, earlier, labels(), strict=True)
    ):
        assert x["id"] == item and refs
        arms = {}
        for m in s.MODES:
            a = y[m]["output"]
            b = v["arms"][m]["output"]
            own, swap = [mark.grade(t["record"], refs) for t in (a, b)]
            assert own == recount.compare(a["record"], refs) == p["scores"][m]
            assert swap == recount.compare(b["record"], refs)
            box = y[m]["region"]["box"]
            given = intact[j][m]["region"]["box"]
            if box == given:
                assert a == b
            arms[m] = dict(
                own=own,
                swap=swap,
                box=box,
                given=given,
                changed=b["packet"] != a["packet"],
            )
        yield dict(
            index=i,
            id=item,
            picture=x["rgb"],
            donor=j,
            reference=c.digest(c.orjson.dumps(refs)),
            arms=arms,
        )


def summary(records, replicates=REPS):
    per = defaultdict(list)
    for i, row in enumerate(records):
        per[row["picture"]].append(i)
    pages = [per[h] for h in sorted(per)]
    k = len(pages)
    n = len(records)
    if not n or n != sum(map(len, pages)):
        raise ValueError("No questions")
    counts = np.array([len(x) for x in pages])
    weights = np.empty((replicates, k), np.int32)
    rng = np.random.Generator(np.random.PCG64(SEED))
    for i in range(0, replicates, 128):
        end = min(i + 128, replicates)
        step = rng.integers(0, k, (end - i, k))
        w = weights[i:end]
        w.fill(0)
        np.add.at(w, (np.arange(end - i)[:, None], step), 1)
    denominator = weights @ counts

    def compare(vals, key):
        difference = np.asarray([float(v["own"][key]) - v["swap"][key] for v in vals])
        results = []
        for indices in pages:
            results.append(
                rotation.certificate(
                    [tuple(vals[i]["box"]) for i in indices],
                    [tuple(vals[i]["given"]) for i in indices],
                    difference[indices],
                )
            )
        raw = np.array([v["raw_sum"] for v in results])
        scaled = np.array([v["scaled_sum"] for v in results])
        rms = math.sqrt(np.dot(counts, [v["squared"] for v in results]) / n)
        assert 0 <= rms <= 1 + 1e-12
        assert abs(raw.sum() - difference.sum()) < 1e-10
        assert all(
            abs(raw[j] * (len(indices) - 1) / len(indices) - scaled[j]) < 1e-12
            for j, indices in enumerate(pages)
        )
        runs = weights @ np.column_stack([raw, scaled]) / denominator[:, None]
        limits = np.quantile(runs, [0.025, 0.975], axis=0)
        return dict(
            delta=float(raw.sum() / n),
            bounds=limits[:, 0].tolist(),
            scaled=float(scaled.sum() / n),
            scaled_bounds=limits[:, 1].tolist(),
            rms_lower=rms,
            wins=int((difference > 0).sum()),
            losses=int((difference < 0).sum()),
            tied=int((difference == 0).sum()),
            pages_changed=sum(bool(o["changed"]) for o in results),
            nonzero_page_gap=int((np.abs(raw) > 1e-11).sum()),
        )

    def report(mode):
        v = [row["arms"][mode] for row in records]

        def scored(key):
            return dict(
                anls=math.fsum(u[key]["anls"] for u in v) / n,
                **{
                    field: sum(int(u[key][field]) for u in v)
                    for field in ("exact", "stop", "literal", "invalid", "empty")
                },
            )

        score = compare(v, "anls")
        return dict(
            own=scored("own"),
            swap=scored("swap"),
            anls=score,
            exact=compare(v, "exact"),
            changed_region=sum(x["box"] != x["given"] for x in v),
            changed_packet=sum(int(x["changed"]) for x in v),
            supports_match=score["bounds"][0] > 0,
        )

    return dict(
        questions=n,
        images=k,
        seed=SEED,
        draws=replicates,
        per_image={str(x): y for x, y in sorted(Counter(counts.tolist()).items())},
        modes={m: report(m) for m in s.MODES},
    )


def run(verified, density):
    clock = s.begin("result")
    pins = s.bind() | c.pins(
        [
            s.path("verified"),
            s.HERE / "judge.py",
            s.HERE / "audit.py",
            original.OUT / "result.json",
            original.HERE / "judge.py",
            s.d.R / "recount.py",
        ]
    )
    items, intact, sigma, done, earlier, old = gate(verified, density)
    ledger = list(collect(items, intact, sigma, done, earlier))
    stats = summary(ledger)
    for m, x in stats["modes"].items():
        for k, v in x["own"].items():
            assert abs(v - old["arms"][m][k]) < 1e-11
    assert stats["images"] == 500
    grades = c.rows(LEDGER, ledger)
    s.publish(
        "result",
        clock,
        pins,
        dict(verified=verified, density=density, grades=grades, **stats),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
