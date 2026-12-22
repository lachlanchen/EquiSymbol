"""Paired search times on the first real question on 32 photos per language."""

from __future__ import annotations

from time import perf_counter_ns
import sys
import numpy as np
from equisymbol.visual_dialogue import surface_decision as law
from research.bilingual_evidence import frame, statistics as stats, study as est
from . import emit, seal, study as s, native
from .study import c

SEEDS = {"all": 1200465, "en": 1200466, "zh": 1200467}


def select(rows, limit=32):
    seen = {"en": set(), "zh": set()}
    subset = []
    for r in rows:
        group = seen[r["language"]]
        if len(group) < limit and r["rgb"] not in group:
            subset.append(r["ordinal"])
            group.add(r["rgb"])
    if len(subset) != limit * 2:
        raise ValueError("Insufficient unique photographs")
    return subset


def ready(meta, issued):
    rows, series, dense, check = emit.frozen(
        *(meta[k] for k in ("plan", "proof", "fixed", "field", "prior"))
    )
    ids = select(rows)
    fixed = set(ids)
    for r, _, item, d in emit.inputs(rows, series, dense):
        i = r["ordinal"]
        if i in fixed:
            frame.aligned(issued[i], r)
            assert item["arrays"] == issued[i]["arrays"]
            yield i, d["boxes"], emit.observed.scores(d)["question"]
        if i == ids[-1]:
            break


def describe(cases, lang, seed):
    items = [r for r in cases if lang == "all" or lang == r["language"]]
    times = np.array([r["ns"] for r in items], dtype=np.int64)
    assert times.shape == (len(items), 5, 2) and (times > 0).all()
    # Each observation is the mean saving in ns across its five matched pairs.
    saving = (times[:, :, 0] - times[:, :, 1]).mean(axis=1)
    photos = [r["rgb"] for r in items]
    low, high = map(float, stats.rolled(saving[:, None], photos, seed)[:, 0])
    median = np.median(times.sum(axis=0), axis=0)
    full = sum(r["full"] for r in items)
    fast = sum(r["fast"] for r in items)
    return dict(
        cases=len(items),
        photos=len(set(photos)),
        mean_saving_ns=float(saving.mean()),
        full_median_ns=float(median[0]),
        fast_median_ns=float(median[1]),
        ratio=float(median[0] / median[1]),
        low=low,
        high=high,
        seed=seed,
        mean_faster=int((saving > 0).sum()),
        tests=dict(full=full, fast=fast),
    )


def measure(issued, block, solver):
    slots = []
    assert [j for j, _, _ in block] == select(issued, len(block) // 2)
    for index, b, f in block:
        r = issued[index]
        a = r["arms"]["question"]
        full = solver.compare(b, f, True)
        fast = solver.compare(b, f)
        expected = (a["choice"], a["mass"], a["total"])
        assert fast.tests == a["tests"] and full.tests == len(b) * (len(b) - 1) // 2
        for choice in [fast, full, law.choose(b, f)]:
            assert (choice.index, choice.support, choice.total) == expected
        slots.append(
            dict(
                ordinal=index,
                rgb=r["rgb"],
                language=r["language"],
                sites=len(b),
                fast=fast.tests,
                full=full.tests,
                ns=[],
            )
        )
    for trial in range(5):
        for j, (i, b, f) in enumerate(block):
            elapsed = [0, 0]
            a = issued[i]["arms"]["question"]
            for v in (0, 1) if (j + trial) % 2 == 0 else (1, 0):
                full = v == 0
                start = perf_counter_ns()
                decision = solver.compare(b, f, full=full)
                elapsed[v] = perf_counter_ns() - start
                if (decision.index, decision.support, decision.total) != (
                    a["choice"],
                    a["mass"],
                    a["total"],
                ):
                    raise ArithmeticError("Mismatch during time measurement")
                assert decision.tests == slots[j]["full" if full else "fast"]
            slots[j]["ns"].append(elapsed)
        print("pass", trial + 1, flush=True)
    return slots


def main(pin):
    start = s.begin("timing")
    meta, b, issued, _ = seal.close(pin)
    solver = native.Solver()
    sample = measure(issued, list(ready(meta, issued)), solver)
    assert len(sample) == 64
    summary = {k: describe(sample, k, seed) for k, seed in SEEDS.items()}
    pin_cases = c.rows(s.W / "timing.jsonl.gz", sample)
    h = b | s.bind(s.R / "timing.py", est.R / "statistics.py")
    s.publish(
        "timing",
        start,
        h,
        release=pin,
        observed=pin_cases,
        subsets=summary,
        rounds=5,
        compiler=solver.compiler,
        flags=list(native.OPTIONS),
        zero_mismatches=True,
        recommend_search=summary["all"]["low"] > 0,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
