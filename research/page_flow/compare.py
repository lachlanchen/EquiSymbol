"""Compare two whole first-answer methods on the exact earlier page roster."""

from collections import Counter
from hashlib import sha256
from itertools import groupby
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
import torch

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import sha, read, write
from . import training as t

base, reserve, original = t.base, t.reserve, t.compare
study = original.earlier.STUDY
LOG = t.PRIVATE / "answers.gz"
OUT = t.ROOT / "result.json"
PRIOR = study.freeze.parent / "result.json"
ORDER = ("streamed", "flow")


def authenticate(training, prior):
    if not __debug__ or sha(t.TRIAL) != training or sha(PRIOR) != prior:
        raise ValueError("Require the independent training and benchmark receipts")
    run = read(t.TRIAL)
    b = run["bindings"]
    comparison = read(PRIOR)
    if not run["admitted"] or not comparison["decision"]["deploy"]:
        raise ValueError("No candidate passed the training check")
    assert comparison["answers"] == b["previous"]
    release, check = t.inputs(b["previous"], b["stage"], b["plan"])
    assert b == check and sha(t.TRAIN) == run["ledger"]
    assert all(sha(k) == v for k, v in comparison["code"].items())
    assert sha(study.archive.parent / "grades.gz") == comparison["ledger"]
    return release, comparison, dict(inputs=b, training=training, prior=prior, measurement=sha(__file__))


def tasks(release):
    _, docs, photos = base.enrollment(study)
    records = load_rows(study.archive / "calls.gz", release["files"]["calls.gz"])
    tasks = []
    checked = set()
    with ZipFile(study.archive / "answers.zip") as answers, ZipFile(
        study.archive / "crops.zip"
    ) as crops:
        for meta, row in zip(
            base.work(study, docs, photos, "streamed"),
            (v for v in records if v["camera"] == "streamed"),
            strict=True,
        ):
            assert {k: row[k] for k in meta} == meta
            q = docs[meta["ordinal"]]["questions"][meta["slot"]]
            assert sha256(q.encode()).hexdigest() == meta["question"]
            x = row["reply"]
            for key, archive in (("scan", crops), ("visual", answers), ("evidence", answers)):
                pin = x.get(key)
                if pin and (pin, key) not in checked:
                    assert sha256(archive.read(pin)).hexdigest() == pin
                    checked.add((pin, key))
            tasks.append((q, meta, x))
    assert len(tasks) == 4096
    return tasks


def evaluate(task, method, raw):
    q, meta, expected = task
    r = original.old.query(method, q, raw, "runs", meta["condition"] == "erased", method.device)
    actual = original.pack(r)
    equality = original.compare(actual, expected)
    differences = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
    assert equality["identical"] == (not set(differences) - {"score"})
    return dict(
        **r[3],
        **equality,
        changed=differences,
        original=meta["raster"],
        source=actual.get("observed"),
        visual=actual.get("visible"),
        scan=actual.get("scan"),
        confidence=actual.get("score"),
        discrepancy=None if equality["identical"] else actual,
    )


def measure(tasks, readers, owner, start):
    calls = []
    times = []
    costs = []

    def invoke(pages, name, j):
        task = tasks[j]
        raw = pages.read(task[1]["raster"])
        assert sha256(raw).hexdigest() == task[1]["raster"]
        return evaluate(task, readers[name], raw)

    with ZipFile(study.archive / "pages.zip") as pages:
        initial = base.train.energy(owner.gpus)
        for j, (_, meta, _) in enumerate(tasks):
            record = invoke(pages, "flow", j)
            calls.append(dict(index=j, view=meta["format"], condition=meta["condition"], **record))
            if (j + 1) % 512 == 0:
                print("answers", j + 1, round(perf_counter() - start, 2), flush=True)
                base.train.guard(start)
        full_board = [initial, base.train.energy(owner.gpus)]
        schedule = base.q.sweeps([v[1] for v in tasks])
        for (view, step), pairs in groupby(schedule, key=lambda v: (tasks[v[1]][1]["format"], v[0])):
            indices = [i for _, i in pairs]
            assert len(indices) == 128
            for arm in ORDER[:: (-1 if (step + reserve.VIEWS.index(view)) % 2 else 1)]:
                original.sync(owner.device)
                torch.cuda.reset_peak_memory_stats(owner.device)
                before = base.train.energy(owner.gpus)
                for i in indices:
                    v = invoke(pages, arm, i)
                    times.append(
                        dict(
                            index=i,
                            sweep=step,
                            method=arm,
                            view=view,
                            same_as_full=v["digest"] == calls[i]["digest"],
                            **v,
                        )
                    )
                original.sync(owner.device)
                costs.append(
                    dict(
                        view=view,
                        method=arm,
                        sweep=step,
                        board=[before, base.train.energy(owner.gpus)],
                        peak=torch.cuda.max_memory_allocated(owner.device),
                        reserved=torch.cuda.max_memory_reserved(owner.device),
                    )
                )
                base.train.guard(start)
    assert len(times) == 1536 and len(costs) == 12
    return calls, times, costs, full_board


def summarize(times):
    result = {}
    for name in ORDER:
        x = [v for v in times if v["method"] == name]
        assert len(x) == 384
        elapsed = [v["ns"] for v in x]
        seconds = [sum(v["ns"] for v in x if v["sweep"] == j) * 1e-9 for j in range(3)]
        result[name] = dict(
            calls=len(x),
            seconds=seconds,
            pass_median=median(seconds),
            median_ms=median(elapsed) / 1e6,
            p95_ms=float(np.percentile(elapsed, 95)) / 1e6,
            identical=sum(v["identical"] for v in x),
            score_equal=sum(v["score_equal"] for v in x),
            repeats=sum(v["same_as_full"] for v in x),
        )
    return result


def assess(calls, times, prior, same_device):
    fields = Counter(k for v in calls for k in v["changed"])
    n = sum(v["identical"] for v in calls)
    agreement = dict(
        calls=len(calls),
        identical=n,
        disagreements=fields,
        failures=sum(v["failed"] for v in calls),
        score_error=max((v["score_error"] or 0) for v in calls),
        score_equal=sum(v["score_equal"] for v in calls),
        scans=sum("scan" not in v["changed"] for j, v in enumerate(calls) if j % 8 in (0, 2)),
    )
    assert len(calls) == 4096 and len(calls[::4]) == 1024
    assert len({(i // 8, v["view"]) for i, v in enumerate(calls)}) == 1024
    timing = {}
    for view in reserve.VIEWS:
        r = summarize([v for v in times if v["view"] == view])
        old = prior["decision"]["views"][view]
        gen = prior["timing"]["qwen-" + view]["full"]
        new = r["flow"]
        elapsed = new["pass_median"]
        timing[view] = dict(
            **r,
            ratio=r["streamed"]["pass_median"] / elapsed,
            generator_pass=gen["median_seconds"] / elapsed,
            generator_single=gen["median_ms"] / new["median_ms"],
            original_quality={
                k: old[k] for k in ("image_gain", "physical_floor", "spelling_floor", "combined_floor")
            },
        )
    repeats = all(v["identical"] and (v["method"] == "streamed" or v["same_as_full"]) for v in times)
    valid = bool(n == len(calls) and repeats and same_device)
    faster = all(t["ratio"] > 1 for t in timing.values())
    fast = valid and all(t["generator_pass"] >= 100 for t in timing.values())
    margin = {
        k: valid
        and all(
            t["original_quality"]["image_gain"] and t["original_quality"][k + "_floor"] >= -0.03
            for t in timing.values()
        )
        for k in ("physical", "spelling", "combined")
    }
    decision = dict(
        eligible=valid,
        faster=faster,
        deploy=valid and faster,
        repeatable=repeats,
        comparable=margin,
        same_device=same_device,
        ratio_100=fast,
        matched_100x=fast and all(margin.values()),
        parameters=prior["decision"]["total"],
        weight_ratio=prior["decision"]["weight_ratio"],
    )
    return agreement, timing, decision


@torch.inference_mode()
def main(*pins):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if OUT.exists() or LOG.exists():
        raise FileExistsError(OUT)
    release, prior, bindings = authenticate(*pins)
    job = tasks(release)
    with base.train.job(0.68) as owner:
        assert owner.world == 1
        before = base.train.energy(owner.gpus)
        readers, setup = t.load(release, owner.device)
        ready = base.train.guard(start)
        calls, times, intervals, board = measure(job, readers, owner, start)
        after = base.train.energy(owner.gpus)
        same = all(
            len(a["boards"]) == 1 and a["boards"][0]["uuid"] == prior["decision"]["device"]
            for a in (before, after, *board, *(a for c in intervals for a in c["board"]))
        )
        result, stats, decision = assess(calls, times, prior, same)
        stamp = save_rows(LOG, calls + times)
        assert list(load_rows(LOG, stamp)) == calls + times
        assert authenticate(*pins)[2] == bindings
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 3600
        write(
            OUT,
            dict(
                bindings=bindings,
                setup=setup,
                ready=ready,
                full_board=board,
                ledger=stamp,
                result=result,
                comparison=stats,
                decision=decision,
                intervals=intervals,
                board=[before, after],
                cost=cost,
            ),
        )
        print("terminal", decision["deploy"], sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
