"""Quality and cost per original question, clustered by physical page."""

from __future__ import annotations

import math
import sys
import numpy as np
import pyarrow.parquet as pq

from research.optimal_view import bench, judge
from research.reading_field import validation, mark, recount
from . import study as s
from .study import c

COMPETITORS = s.PATHS[1:]
FRESH = {k: "fresh_" + k for k in COMPETITORS}


def keys(items, reference):
    prior = bench.check("result", s.PRIOR)
    if prior["verified"] != s.PREVIOUS or prior["recount"] != s.REFERENCE:
        raise ValueError("Different prior trial")
    previous = list(c.consume(judge.RESULT, prior["grades"]))
    assert len(previous) == len(items) == len(reference)
    refs = []
    for shard in validation.shards():
        with pq.ParquetFile(shard) as table:
            for batch in table.iter_batches(
                batch_size=32, columns=["questionId", "answers"], use_threads=False
            ):
                for sample in batch.to_pylist():
                    i = len(refs)
                    r = reference[i]
                    assert (
                        str(sample["questionId"])
                        == r["id"]
                        == items[i]["id"]
                        == previous[i]["id"]
                    )
                    assert r["i"] == previous[i]["i"] == i
                    assert previous[i]["picture"] == items[i]["rgb"]
                    labels = sample["answers"]
                    assert r["references"] == c.digest(c.orjson.dumps(labels))
                    refs.append(labels)
    assert len(refs) == len(items)
    return refs, previous


def difference(x, y):
    a, b = x["record"], y["record"]
    path = (
        a["feedback"] != b["feedback"]
        or a["boundaries"] != b["boundaries"]
        or x["marks"] != y["marks"]
    )
    return dict(
        trajectory=path,
        stop=a["stop"] != b["stop"],
        display=x["packet"] != y["packet"],
        same_display_other_path=path and x["packet"] == y["packet"],
        wording=a["text"] != b["text"],
        record=x != y,
    )


def row(item, series, i, replies, original, labels, previous):
    j = item["index"]
    earlier = original[j]
    assert earlier["id"] == item["id"] and earlier["rgb"] == item["rgb"]
    outputs = {"open": replies["open"]["output"]}
    for k in COMPETITORS:
        old = earlier["arms"][k]
        outputs[k] = old["output"]
        if k in replies:
            outputs[FRESH[k]] = replies[k]["output"]
            assert (
                replies[k]["prefix"] == old["prefix"]
                and [replies[k]["grid"]] == old["grid"]
            )
        if k == "full2560":
            assert old["prefix"] == replies["open"]["prefix"] and old["grid"] == [
                replies["open"]["grid"]
            ]
    scores = {}
    changes = {}
    for mode, data in outputs.items():
        x = mark.grade(data["record"], labels[j])
        assert x == recount.compare(data["record"], labels[j])
        if mode in COMPETITORS:
            assert x == previous[j]["scores"][mode]
        scores[mode] = x
        if mode != "open":
            changes[mode] = difference(outputs["open"], data)
        if mode in FRESH.values():
            changes["repeat_" + mode] = difference(data, outputs[mode[6:]])
    return dict(i=j, id=item["id"], n=len(series), j=i, scores=scores, changes=changes)


def assemble(records, pages, archive, refs, previous):
    for series, page in zip(pages, records, strict=True):
        every = []
        for i, item in enumerate(series):
            chosen = {k: v["replies"][i] for k, v in page["arms"].items()}
            assert all(x["i"] == item["index"] for x in chosen.values())
            every.append(row(item, series, i, chosen, archive, refs, previous))
        seconds = {
            k: arm["open_s"]
            + math.fsum(x["seconds"] for x in arm["replies"])
            + (page["close_s"] if k == "open" else 0)
            for k, arm in page["arms"].items()
        }
        yield dict(
            page=page["index"],
            n=len(series),
            rgb=page["rgb"],
            questions=every,
            times=seconds,
            scan=page["scan_s"],
            prepare=page["arms"]["open"]["open_s"],
            archive=page["archive_s"],
            close=page["close_s"],
            isolated=math.fsum(q["seconds"] for q in page["isolation"]),
            memory=page["memory"],
            partition=page["source"].get("heights", []),
        )


def interval(a):
    return [float(x) for x in np.quantile(a, [0.025, 0.975])]


def paired(totals, draws):
    # Rows are pages. Ratios use the sum across all questions on the
    # sampled pages, preserving question multiplicity on a repeated page.
    matrix = np.asarray(totals, np.float64)
    a, b = matrix.sum(0)
    assert np.all(matrix[:, 1] > 0) and np.isfinite(matrix).all()
    x, y = draws @ matrix.T[0], draws @ matrix.T[1]
    return dict(observed=float(a / b), interval=interval(x / y))


def samples(n, reps):
    rng = np.random.Generator(np.random.PCG64(s.SEED))
    idx = rng.integers(0, n, (reps, n))
    return np.stack([np.bincount(r, minlength=n) for r in idx]).astype(np.float64)


def quality(group, arms, draws=None):
    questions = [q for p in group for q in p["questions"]]
    n = len(questions)
    output = dict(
        questions=n, pages=len(group), scores={}, differences={}, disagreements={}
    )
    for mode in arms:
        all_scores = [q["scores"][mode] for q in questions]
        tally = {
            k: sum(int(x[k]) for x in all_scores) for k in judge.KEYS if k != "anls"
        }
        tally["anls"] = math.fsum(x["anls"] for x in all_scores) / n
        tally["all_correct"] = sum(
            all(q["scores"][mode]["exact"] for q in p["questions"]) for p in group
        )
        output["scores"][mode] = tally
        if mode == "open":
            continue
        delta = {}
        for metric in ("anls", "exact"):

            def summed(p):
                return sum(
                    q["scores"]["open"][metric] - q["scores"][mode][metric]
                    for q in p["questions"]
                )

            vals = [(summed(p), p["n"]) for p in group]
            delta[metric] = (
                paired(vals, draws)
                if draws is not None
                else dict(observed=math.fsum(y[0] for y in vals) / n)
            )
            raw = [
                q["scores"]["open"][metric] - q["scores"][mode][metric]
                for q in questions
            ]
            delta[metric].update(
                gains=sum(v > 0 for v in raw), losses=sum(v < 0 for v in raw)
            )
        output["differences"][mode] = delta
    for mode in [*arms[1:], *("repeat_" + k for k in arms if k in FRESH.values())]:
        output["disagreements"][mode] = {
            k: sum(q["changes"][mode][k] for q in questions)
            for k in questions[0]["changes"][mode]
        }
    return output


def times(pages, draws=None):
    n = sum(p["n"] for p in pages)
    paired_sample = all(set(p["times"]) == set(s.PATHS) for p in pages)
    arms = s.PATHS if paired_sample else ("open",)
    totals = {k: math.fsum(p["times"][k] for p in pages) for k in arms}
    scan = math.fsum(p["scan"] for p in pages)
    result = dict(
        questions=n,
        pages=len(pages),
        total_s=totals,
        mean_s={k: v / n for k, v in totals.items()},
        with_scan_s={k: (v + scan) / n for k, v in totals.items()},
        scan_s=scan,
        open_s=math.fsum(p["prepare"] for p in pages),
        close_s=math.fsum(p["close"] for p in pages),
        archive_s=math.fsum(p["archive"] for p in pages),
        isolation_s=math.fsum(p["isolated"] for p in pages),
    )
    if paired_sample:
        for key, charge in (("ratio", False), ("ratio_with_scan", True)):
            comparisons = {}
            for k in COMPETITORS:

                def elapsed(p, arm):
                    return p["times"][arm] + (p["scan"] if charge else 0)

                stats = [(elapsed(p, k), elapsed(p, "open")) for p in pages]
                comparisons[k] = (
                    paired(stats, draws)
                    if draws is not None
                    else dict(
                        observed=math.fsum(x[0] for x in stats)
                        / math.fsum(x[1] for x in stats)
                    )
                )
                comparisons[k]["faster_pages"] = sum(x > y for x, y in stats)
            result[key] = comparisons
    return result


def by_count(pages, arms):
    out = {}
    for count in sorted({x["n"] for x in pages}):
        selected = [p for p in pages if p["n"] == count]
        out[str(count)] = dict(quality=quality(selected, arms), times=times(selected))
    return out


def summarize(rows, errors, *, reps=s.BOOT, timed=s.TIMER):
    first = rows[:timed]
    draws = samples(len(first), reps)
    comparison = (*s.PATHS, *FRESH.values())
    full = quality(rows, s.PATHS, samples(len(rows), reps))
    costs = times(first, draws)
    memory = [p["memory"]["bytes"] for p in rows]
    gates = dict(
        low=full["differences"]["full1280"]["anls"]["interval"][0] > 0,
        high=full["differences"]["full2560"]["anls"]["interval"][0] > -0.005,
        faster_reduced=costs["ratio"]["full1280"]["interval"][0] > 1,
        faster_full=costs["ratio"]["full2560"]["interval"][0] > 1,
        isolated=errors == 0,
    )
    bands = [p for p in rows if p["partition"]]
    return dict(
        overall=full,
        by_count=by_count(rows, s.PATHS),
        open_cost=times(rows),
        timed=dict(
            cost=costs,
            quality=quality(first, comparison, draws),
            by_count=by_count(first, comparison),
        ),
        gates=gates,
        recommend=all(gates.values()),
        isolation_errors=errors,
        seed=s.SEED,
        draws=reps,
        bands=dict(
            pages=len(bands),
            questions=sum(p["n"] for p in bands),
            segments=sum(len(p["partition"]) for p in bands),
        ),
        kv_bytes=dict(
            min=min(memory), max=max(memory), mean=math.fsum(memory) / len(memory)
        ),
    )


def joined(verified):
    audit, binding = s.load("verified", verified)
    raw, upstream = s.load("answers", audit["answers"])
    records, _ = s.output(raw)
    assert upstream.items() <= binding.items()
    # No references are read until every split and all public controls close.
    _, items, reference, _, archive, _ = judge.closed(s.PREVIOUS, s.REFERENCE)
    inputs, pages = s.requests()
    assert inputs == items
    refs, earlier = keys(items, reference)
    binding.update(
        c.pins(
            [
                judge.OUT / "verified.json",
                judge.OUT / "result.json",
                judge.HERE / "judge.py",
                s.R / "assess.py",
                s.d.R / "recount.py",
            ]
        )
    )
    return (audit, binding, records, pages, archive, refs, earlier)


def main(verified):
    start = s.begin("result")
    check, binding, *args = joined(verified)
    ledger = list(assemble(*args))
    stats = summarize(ledger, check["isolation_errors"])
    assert (
        stats["overall"]["questions"] == 2801
        and stats["timed"]["cost"]["questions"] == 398
    )
    assert (
        stats["overall"]["scores"]["full2560"]["exact"] == 2227
        and stats["overall"]["scores"]["full1280"]["exact"] == 2098
    )
    score = c.rows(s.RESULT, ledger)
    s.publish("result", start, binding, verified=verified, grades=score, **stats)


if __name__ == "__main__":
    main(*sys.argv[1:])
