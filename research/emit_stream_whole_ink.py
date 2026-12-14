"""Autonomous output from the whole-picture writer, before either readback.

Hold all prompts and lookups fixed. A lookup alone can invoke the published
optical interpreter to issue the next request. It never sees an assessment label.
"""

from __future__ import annotations
from collections import Counter
from contextlib import closing, nullcontext
from itertools import islice
from time import perf_counter
import sys
import torch

from radial import stream_whole_ink_desk as pen
from research import stream_written_cases as plan, audit_stream_written_sources as sweep
from research import emit_stream_written_answers as first
from research.stream_exam_kit import load_rows, save_rows
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import write, sha, read

BIND = first.BIND + (
    "research/emit_stream_written_answers.py",
    "research/emit_stream_whole_ink.py",
    "radial/stream_whole_ink.py",
    "radial/stream_whole_ink_desk.py",
    "radial/stream_cursive.py",
    "radial/stream_cursive_desk.py",
    "radial/stream_glance.py",
    "radial/stream_thumbnail.py",
    "radial/stream_thumbnail.cpp",
)
OPTIONS = first.OPTIONS
compose = first.compose
tally = first.tally
LARGE = "f9396a21b4ff61ae76f6e9751379d80164d59844764a89a75f974522cd707415"
CENSUS = "5b6727d4327461ccf24a0b97970cadafdd371bd4d916fbe6f157f82901defb69"


def folder(arm):
    if arm != "whole":
        raise ValueError("Invalid writer")
    return pen.DOC / "generation"


def directory(arm):
    return pen.LOCAL / "generation"


def paths(arm, suite):
    if suite not in plan.SUITES:
        raise ValueError("Unknown task")
    return folder(arm) / (suite + ".json"), directory(arm) / (suite + ".jsonl.gz")


def freeze(arm):
    return folder(arm) / "freeze.json"


def bindings(arm, fit_pin, large):
    if not __debug__:
        raise ValueError("Assertions required")
    spec, _ = first.live(large)
    if spec["fit"] != LARGE or spec["census"] != CENSUS:
        raise ValueError("Need the original prediction cohort")
    _, state = pen.release(arm, fit_pin)
    if state["replay"] != spec["interpreter"]:
        raise ValueError("Different independent reader")
    return dict(
        arm=arm,
        fit=fit_pin,
        census=CENSUS,
        parent=large,
        model=state["selected"]["weights"],
        encoder=state["encoder"],
        interpretation="frozen optical CPU",
        pictures=state["atlas"],
        interpreter=state["replay"],
        options=OPTIONS,
        assets=plan.bindings(sweep.TRANSFER),
        software={k: sha(k) for k in BIND},
    )


def calls(suite, net, source, cache, registry, counts):
    queries = sweep.verify(suite, source.cases(suite, sweep.TRANSFER), registry)
    t0 = perf_counter()
    load = suite == "search"
    reader = pen.w.visual.Interpreter.load(net.spec["replay"]) if load else None
    with closing(plan.app.library()) if load else nullcontext() as shelf:
        done = 0
        while True:
            items = list(islice(queries, OPTIONS["lookahead"]))
            if not items:
                break
            for item in compose(items, net, cache, source, shelf, reader):
                done += 1
                tally(counts["initial"], item["call"])
                if item["visit"] is not None:
                    counts["visits"][item["visit"]["status"]] += 1
                if item["continuation"] is not None:
                    tally(counts["follow"], item["continuation"])
                yield item
            if done % (OPTIONS["lookahead"] * 4) == 0 or done == len(registry[suite]):
                print(suite, done, len(registry[suite]), round(perf_counter() - t0, 2), flush=True)
        assert done == len(registry[suite])


def checked(suite, spec, registry):
    path, raw = paths(spec["arm"], suite)
    seal = read(path)
    if (
        seal["suite"] != suite
        or seal["n"] != len(registry[suite])
        or seal["bind"] != spec
        or sha(raw) != seal["outputs"]
    ):
        raise ValueError("Invalid completed suite")
    return seal


def live(arm, pin, *, verify_weights=False):
    FREEZE = freeze(arm)
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Authenticate the complete visual output")
    manifest = read(FREEZE)
    spec = manifest["bind"]
    if spec["arm"] != arm or spec["census"] != CENSUS:
        raise ValueError("Different prediction cohort")
    if verify_weights:
        if bindings(arm, spec["fit"], spec["parent"]) != spec:
            raise ValueError("Updated writer or unverified parent")
    elif (
        spec["assets"] != plan.bindings(sweep.TRANSFER)
        or any(sha(k) != v for k, v in spec["software"].items())
        or spec["options"] != OPTIONS
    ):
        raise ValueError("Changed release")
    registry = sweep.load(spec["census"])
    if set(manifest["suites"]) != set(plan.SUITES):
        raise ValueError("Incomplete freeze")
    for name in plan.SUITES:
        if sha(paths(arm, name)[0]) != manifest["suites"][name]:
            raise ValueError("Unsigned suite")
        checked(name, spec, registry)
    return spec, registry


def saved(arm, suite, registry):
    path, raw = paths(arm, suite)
    for result, target in zip(load_rows(raw, read(path)["outputs"]), registry[suite], strict=True):
        if result["uid"] != target["uid"] or (target["input"] is None) != (result["call"] is None):
            raise ValueError("Prediction missing")
        if result["call"] is not None and result["call"]["page"] != target["input"]:
            raise ValueError("Response on a foreign input")
        if (
            suite != "search"
            and result["visit"] is not None
            or ((result["visit"] or {}).get("status") == "found") != (result["continuation"] is not None)
        ):
            raise ValueError("Incomplete search")
        yield result


def main(arm, fit_pin, large):
    FREEZE = freeze(arm)
    source_pin = CENSUS
    start = perf_counter()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    spec = bindings(arm, fit_pin, large)
    registry = sweep.load(source_pin)
    with job(0.69) as gpu:
        if gpu.world != 1:
            raise ValueError("Use one board")
        prior = energy(gpu.gpus)
        source = plan.Sources()
        writer = pen.Writer.load(arm, fit_pin, device=gpu.device)
        cache = pen.Window(compiled=True, capacity=OPTIONS["cache_bytes"], maximum=OPTIONS["max_items"])
        ready = perf_counter() - start
        signatures = {}
        print("restored", spec["model"], round(ready, 3), flush=True)
        for suite in plan.SUITES:
            path, raw = paths(arm, suite)
            if not path.exists():
                if raw.exists():
                    raise FileExistsError(raw)
                t = perf_counter()
                cache.clear()
                counts = {k: Counter() for k in ("initial", "visits", "follow")}
                before = cache.info()
                outputs = save_rows(raw, calls(suite, writer, source, cache, registry, counts))
                torch.cuda.synchronize()
                cost = resources(t)
                if cost["swap"] or cost["allocated"] > 19 * 2**30 or cost["cgroup_peak"] > 16 * 2**30:
                    raise RuntimeError(cost)
                write(
                    path,
                    dict(
                        suite=suite,
                        n=len(registry[suite]),
                        bind=spec,
                        cache_before=before,
                        cache_after=cache.info(),
                        outputs=outputs,
                        cost=cost,
                        events={k: dict(v) for k, v in counts.items()},
                    ),
                )
            checked(suite, spec, registry)
            signatures[suite] = sha(path)
        assert bindings(arm, fit_pin, large) == spec
        for suite in plan.SUITES:
            assert sum(1 for _ in saved(arm, suite, registry)) == len(registry[suite])
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 7200
        write(
            FREEZE,
            dict(
                bind=spec,
                suites=signatures,
                device=gpu.usage(),
                cost=cost,
                preparation=ready,
                board=[prior, energy(gpu.gpus)],
                thumb=cache.prepare.digest,
            ),
        )
        print("Terminal predictions", sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
