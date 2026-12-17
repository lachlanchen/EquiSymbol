"""Replay two complete readers on real pictures, including aperture and spellings.

The pilot can only read the earlier 32 training pages. The held mode requires a
successful pilot and binds every result to the original release and scoring.
"""

from collections import Counter
from hashlib import sha256
from itertools import groupby
from pathlib import Path
from statistics import median
from time import perf_counter
from zipfile import ZipFile
import sys

import numpy as np
import torch

from equisymbol import ribbon as camera
from equisymbol.page_flow import FlowReader
from research.page_flow import compare as prior
from research.stream_legend import read, write, sha
from research.stream_exam_kit import load_rows, save_rows

base = prior.base
old = prior.original
stage = prior.t.stages
arms = ("flow", "ribbon")
views = prior.reserve.VIEWS
area = Path("evidence/stream-v1/ribbon")
home = Path(".local/stream-v1/ribbon")
plan = "4766beb562f11d9a7f5fa83ceacdf77c06e692f2b4741441f910673c1599c55f"


def audit(last, registration):
    if (
        not __debug__
        or registration != plan
        or sha(area / "protocol.md") != plan
        or sha(prior.OUT) != last
    ):
        raise ValueError("Bind the prior measurements and protocol before execution")
    r = read(prior.OUT)
    b = r["bindings"]
    release, report, check = prior.authenticate(b["training"], b["prior"])
    assert b == check and r["decision"]["deploy"] and r["result"]["identical"] == 4096
    assert sha(prior.LOG) == r["ledger"]
    return (
        release,
        report,
        dict(previous=last, protocol=plan, flow=b, runtime=sha(camera.__file__), program=sha(__file__)),
    )


def open_models(release, device):
    torch.cuda.reset_peak_memory_stats(device)
    lang, info = old.open_reader(release, device)
    models = {}
    measured = {}
    for name, factory in zip(arms, (FlowReader, camera.RibbonReader), strict=True):
        start = perf_counter()
        before = torch.cuda.memory_allocated(device)
        model = factory(lang.language, capture=True)
        old.sync(device)
        measured[name] = dict(
            seconds=perf_counter() - start,
            extra_device_bytes=torch.cuda.memory_allocated(device) - before,
            peak_device_bytes=torch.cuda.max_memory_allocated(device),
        )
        models[name] = model
        assert base.hash_cells(model.register) == release["register"]
        assert model.aux_bytes == lang.aux_bytes
    assert models["flow"].kernels_info == models["ribbon"].kernels_info
    fast = models["ribbon"]
    return models, dict(
        preparation=info,
        camera=measured,
        common=fast.kernels_info,
        host=fast.bands.staging_bytes + fast.gather.staging_bytes,
        added_source=Path(camera.__file__).stat().st_size,
    )


def observe_training(r, q, raw):
    state = r.observe(q, raw, controls=False)
    x = state.answer(r.attention)
    value = stage.key(x, x.spelling())
    return state, value[:2] + value[3:], value[2]


def agreement(a, b):
    x, y = a.field, b.field
    assert a.question == b.question
    cuts = np.array_equal(x.boxes, y.boxes)
    codes = np.array_equal(x.choices, y.choices)

    def drift(u, v):
        return float(np.max(np.abs(u - v))) if u.shape == v.shape else None

    return dict(
        boxes=cuts,
        choices=codes,
        confidence=drift(x.confidence, y.confidence),
        head=drift(a.head.cpu().numpy(), b.head.cpu().numpy()),
        layout=drift(a.expected, b.expected),
        values=drift(a.mean.cpu().numpy(), b.mean.cpu().numpy()),
    )


def compare_pilot(models):
    pages = list(stage.cases())
    assert len(pages) == 64
    rows = {}
    ref = {}
    for index, raw, q in pages:
        a, left, score = observe_training(models["flow"], q, raw)
        b, right, p = observe_training(models["ribbon"], q, raw)
        # Neither observation can change when the shared work buffers are reused.
        ref[index] = (left, right, score, p)
        rows[index] = dict(
            view=index[0],
            number=index[1],
            source=sha256(raw).hexdigest(),
            question=sha256(q.encode()).hexdigest(),
            old=sha256(repr(left).encode()).hexdigest(),
            new=sha256(repr(right).encode()).hexdigest(),
            equal=left == right,
            drift=abs(score - p),
            repeatable=True,
            profile=agreement(a, b),
            sites=len(a.field),
            times=[],
        )
    print("checked", len(rows), flush=True)
    for rep in range(5):
        for ix, raw, q in pages[:: (-1 if rep % 2 else 1)]:
            row = rows[ix]
            scope = {}
            for name in arms[:: (-1 if (rep + ix[1]) % 2 else 1)]:
                key, p, timing = prior.t.key(models[name], raw, q)
                j = arms.index(name)
                row["repeatable"] &= bool(key == ref[ix][j] and p == ref[ix][j + 2])
                scope[name] = timing["ns"]
            row["times"].append(scope)
    summary = {}
    for view in views:
        sub = [v for k, v in rows.items() if k[0] == view]
        assert len(sub) == 32
        stats = {n: prior.t.metrics([t[n] for x in sub for t in x["times"]]) for n in arms}
        diff = {}
        for key in ("head", "confidence", "layout", "values"):
            drift = [x["profile"][key] for x in sub]
            diff[key] = None if None in drift else max(drift)
        summary[view] = dict(
            **stats,
            matched=sum(x["equal"] for x in sub),
            exact_fields=sum(x["profile"]["boxes"] and x["profile"]["choices"] for x in sub),
            drift=max(x["drift"] for x in sub),
            max_error=diff,
            repeatable=all(x["repeatable"] for x in sub),
            ratio=stats["flow"]["ns"] / stats["ribbon"]["ns"],
        )
    valid = all(
        r["matched"] == r["exact_fields"] == 32 and r["repeatable"] and r["ratio"] > 1
        for r in summary.values()
    )
    return list(rows.values()), dict(admitted=valid, measurements=summary)


def pass_time(rows):
    assert len(rows) == 384
    seconds = [sum(x["ns"] for x in rows if x["sweep"] == j) * 1e-9 for j in range(3)]
    duration = [x["ns"] for x in rows]
    return dict(
        calls=len(duration),
        seconds=seconds,
        pass_median=median(seconds),
        median_ms=median(duration) * 1e-6,
        p95_ms=float(np.percentile(duration, 95)) * 1e-6,
        repeats=sum(x["same"] for x in rows),
        correct_transfers=sum(x["identical"] for x in rows),
    )


def summarize(calls, times, report, device_match):
    assert len(calls) == 4096 and len(times) == 1536
    by = {}
    for view in views:
        row = {n: pass_time([r for r in times if r["view"] == view and r["method"] == n]) for n in arms}
        flow, fast = row["flow"], row["ribbon"]
        generator = report["timing"]["qwen-" + view]["full"]
        target = report["decision"]["views"][view]
        row.update(
            ratio=flow["pass_median"] / fast["pass_median"],
            generator_pass=generator["median_seconds"] / fast["pass_median"],
            generator_single=generator["median_ms"] / fast["median_ms"],
            original_quality={
                k: target[k]
                for k in ("image_gain", "physical_floor", "spelling_floor", "combined_floor")
            },
        )
        by[view] = row
    match = sum(x["identical"] for x in calls)
    repeated = all(r["same"] and r["identical"] for r in times)
    valid = bool(device_match and match == len(calls) and repeated)
    quicker = all(r["ratio"] > 1 for r in by.values())
    speed = valid and all(r["generator_pass"] >= 100 for r in by.values())
    margin = {
        k: valid
        and all(
            r["original_quality"]["image_gain"] and r["original_quality"][k + "_floor"] >= -0.03
            for r in by.values()
        )
        for k in ("physical", "spelling", "combined")
    }
    return dict(
        result=dict(
            identical=match,
            requests=len(calls),
            score_equal=sum(x["score_equal"] for x in calls),
            failures=sum(x["failed"] for x in calls),
            score_error=max((x["score_error"] or 0) for x in calls),
            changed=dict(Counter(k for x in calls for k in x["changed"])),
        ),
        comparison=by,
        decision=dict(
            eligible=valid,
            same_device=device_match,
            deploy=valid and quicker,
            repeatable=repeated,
            faster=quicker,
            ratio_100=speed,
            matched_100x=speed and all(margin.values()),
            comparable=margin,
            parameters=report["decision"]["total"],
            weight_ratio=report["decision"]["weight_ratio"],
        ),
    )


def held(models, release, report, owner, start):
    tasks = prior.tasks(release)
    log = load_rows(prior.LOG, read(prior.OUT)["ledger"])
    flow = [next(log) for _ in tasks]
    assert all(x["identical"] and x["score_equal"] for x in flow)
    times = []
    intervals = []
    calls = []

    def invoke(name, j):
        q, meta, x = tasks[j]
        raw = pages.read(meta["raster"])
        assert sha256(raw).hexdigest() == meta["raster"]
        return prior.evaluate((q, meta, x), models[name], raw)

    with ZipFile(prior.study.archive / "pages.zip") as pages:
        before = base.train.energy(owner.gpus)
        for j, (_, meta, _) in enumerate(tasks):
            assert flow[j]["index"] == j and flow[j]["original"] == meta["raster"]
            v = invoke("ribbon", j)
            calls.append(dict(index=j, view=meta["format"], condition=meta["condition"], **v))
            if (j + 1) % 512 == 0:
                print("measured", j + 1, round(perf_counter() - start, 2), flush=True)
                base.train.guard(start)
        full_board = [before, base.train.energy(owner.gpus)]
        schedule = base.q.sweeps([t[1] for t in tasks])
        for (view, rep), pairs in groupby(schedule, key=lambda v: (tasks[v[1]][1]["format"], v[0])):
            selected = [i for _, i in pairs]
            assert len(selected) == 128
            for name in arms[:: (-1 if (rep + views.index(view)) % 2 else 1)]:
                old.sync(owner.device)
                torch.cuda.reset_peak_memory_stats(owner.device)
                first = base.train.energy(owner.gpus)
                for j in selected:
                    v = invoke(name, j)
                    expected = flow[j] if name == "flow" else calls[j]
                    times.append(
                        dict(
                            index=j,
                            view=view,
                            method=name,
                            sweep=rep,
                            same=v["digest"] == expected["digest"],
                            **v,
                        )
                    )
                old.sync(owner.device)
                intervals.append(
                    dict(
                        method=name,
                        view=view,
                        sweep=rep,
                        board=[first, base.train.energy(owner.gpus)],
                        allocated=torch.cuda.max_memory_allocated(owner.device),
                        reserved=torch.cuda.max_memory_reserved(owner.device),
                    )
                )
                base.train.guard(start)
    same = all(
        len(x["boards"]) == 1 and x["boards"][0]["uuid"] == report["decision"]["device"]
        for x in [*full_board, *(v for row in intervals for v in row["board"])]
    )
    return calls + times, dict(
        intervals=intervals, full_board=full_board, **summarize(calls, times, report, same)
    )


@torch.inference_mode()
def main(mode, last, reg, *extra):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    release, report, b = audit(last, reg)
    if mode == "compare":
        (pin,) = extra
        old_file = area / "training.json"
        assert sha(old_file) == pin
        trial = read(old_file)
        assert (
            trial["bindings"] == b and trial["admitted"] and sha(home / "training.gz") == trial["ledger"]
        )
        b = {**b, "pilot": pin}
        seconds = 3600
    elif mode == "training":
        assert not extra
        seconds = 1800
    else:
        raise ValueError(mode)
    out = area / (mode + ".json")
    log = home / (mode + ".gz")
    if out.exists() or log.exists():
        raise FileExistsError(out)
    with base.train.job(0.68) as owner:
        assert owner.world == 1
        before = base.train.energy(owner.gpus)
        models, setup = open_models(release, owner.device)
        ready = base.train.guard(start)
        rows, reporting = (
            held(models, release, report, owner, start) if mode == "compare" else compare_pilot(models)
        )
        board = base.train.energy(owner.gpus)
        stamp = save_rows(log, rows)
        assert list(load_rows(log, stamp)) == rows
        assert all(b[k] == v for k, v in audit(last, reg)[2].items())
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < seconds
        write(
            out,
            dict(
                bindings=b,
                board=[before, board],
                setup=setup,
                ready=ready,
                cost=cost,
                ledger=stamp,
                **reporting,
            ),
        )
        print(
            "terminal", mode, reporting.get("admitted", reporting.get("decision")), sha(out), flush=True
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
