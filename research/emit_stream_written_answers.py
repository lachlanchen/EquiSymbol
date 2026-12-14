"""Generate and sign visible answers before restoring any evaluation labels."""

from __future__ import annotations
from collections import Counter
from contextlib import closing, nullcontext
from itertools import islice
from time import perf_counter
import sys
import torch

from radial import stream_written_page as pen, stream_written_log as record
from radial.stream_written_cache import CameraCache
from research import stream_written_cases as plan, audit_stream_written_sources as sweep
from research.stream_exam_kit import load_rows, save_rows
from research.stream_foreign_features import resources
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.stream_legend import write, sha, read

FREEZE = plan.PUBLIC / "freeze.json"
BIND = (
    "research/stream_foreign_features.py",
    "research/train_stream_corpus.py",
    "research/audit_stream_written_sources.py",
    "radial/stream_illustrated_writer.py",
)
OPTIONS = dict(positions=16384, batch=32, lookahead=96, width=4096, cache_bytes=64 << 20, max_items=8192)


def paths(suite):
    if suite not in plan.SUITES:
        raise ValueError("Unknown task")
    return plan.PUBLIC / (suite + ".json"), plan.FOLDER / (suite + ".jsonl.gz")


def bindings(fit_pin, source_pin):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    _, state = pen.release(fit_pin)
    _, prior = pen.visual.receipt(state["replay"])
    if state["encoder"] != prior["selected"]["weights"]:
        raise ValueError("Changed visual parent")
    if sha(sweep.DOCUMENT) != source_pin:
        raise ValueError("Authenticate input census")
    return dict(
        fit=fit_pin,
        census=source_pin,
        model=state["selected"]["weights"],
        encoder=state["encoder"],
        interpreter=state["replay"],
        options=OPTIONS,
        assets=plan.bindings(sweep.TRANSFER),
        software={k: sha(k) for k in BIND},
    )


def batch(items):
    """Pack whole requests of similar size, restoring stream order afterwards."""
    group = []
    for i, q in sorted(enumerate(items), key=lambda z: (z[1].limit, z[1].length)):
        if q.page is None:
            continue
        cap = 4 * ((q.length + 3) // 4)
        if group and (
            len(group) == OPTIONS["batch"]
            or (len(group) + 1) * cap > OPTIONS["positions"]
            or q.limit != items[group[0]].limit
        ):
            yield group
            group = []
        group.append(i)
    if group:
        yield group


def evaluate(items, net, cache):
    predictions = [None] * len(items)
    for group in batch(items):
        answers = cache.write_batch(
            net, [items[j].page for j in group], maximum=items[group[0]].limit, width=OPTIONS["width"]
        )
        for j, v in zip(group, answers, strict=True):
            assert predictions[j] is None and len(v.decisions.events) <= items[j].limit
            predictions[j] = v
    assert all((p is None) == (q.page is None) for p, q in zip(predictions, items, strict=True))
    return predictions


def compose(items, net, cache, source, shelf, reader):
    predictions = evaluate(items, net, cache)
    outgoing = []
    index = []
    visits = [None] * len(items)
    if shelf is not None:
        for j, (q, answer) in enumerate(zip(items, predictions, strict=True)):
            if answer is not None:
                visits[j], next_query = source.retrieve(q, answer, reader, shelf)
                if next_query is not None:
                    index.append(j)
                    outgoing.append(next_query)
    second = evaluate(outgoing, net, cache) if outgoing else []
    returned = dict(zip(index, zip(outgoing, second, strict=True), strict=True))
    for j, (q, prediction) in enumerate(zip(items, predictions, strict=True)):
        a = b = None
        if prediction is not None:
            a = record.write(q.page, prediction)
            assert record.read(q.page, a) == prediction
        if j in returned:
            query, answer = returned[j]
            b = record.write(query.page, answer)
            assert record.read(query.page, b) == answer
        yield dict(uid=q.uid, call=a, visit=visits[j], continuation=b)


def tally(counts, sequence):
    if sequence is None:
        counts["no_input"] += 1
        return
    counts[sequence["stop"]] += 1
    counts["observed"] += 1
    for e in sequence["trace"]:
        counts["actions"] += 1
        counts["cells"] += e["width"]
        counts["selected"] += e["inspected"]
        counts["ties"] += int(e["ties"] > 1)
        counts[("draw", "lift", "halt", "find", "field")[e["verb"]]] += 1


def calls(suite, net, source, cache, registry, counts):
    queries = sweep.verify(suite, source.cases(suite, sweep.TRANSFER), registry)
    t0 = perf_counter()
    load = suite == "search"
    reader = pen.visual.Interpreter.load(net.spec["replay"]) if load else None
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
    path, raw = paths(suite)
    seal = read(path)
    if (
        seal["suite"] != suite
        or seal["n"] != len(registry[suite])
        or seal["bind"] != spec
        or sha(raw) != seal["outputs"]
    ):
        raise ValueError("Invalid completed suite")
    return seal


def live(pin, *, verify_weights=False):
    if not __debug__ or sha(FREEZE) != pin:
        raise ValueError("Authenticate the complete visual output")
    manifest = read(FREEZE)
    spec = manifest["bind"]
    if verify_weights:
        if bindings(spec["fit"], spec["census"]) != spec:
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
        if sha(paths(name)[0]) != manifest["suites"][name]:
            raise ValueError("Unsigned suite")
        checked(name, spec, registry)
    return spec, registry


def saved(suite, registry):
    path, raw = paths(suite)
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


def main(fit_pin, source_pin):
    start = perf_counter()
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    spec = bindings(fit_pin, source_pin)
    registry = sweep.load(source_pin)
    with job(0.69) as gpu:
        if gpu.world != 1:
            raise ValueError("Use one board")
        prior = energy(gpu.gpus)
        source = plan.Sources()
        writer = pen.Writer.load(fit_pin, device=gpu.device)
        cache = CameraCache(writer.camera, capacity=OPTIONS["cache_bytes"], maximum=OPTIONS["max_items"])
        ready = perf_counter() - start
        signatures = {}
        print("restored", spec["model"], round(ready, 3), flush=True)
        for suite in plan.SUITES:
            path, raw = paths(suite)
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
        assert bindings(fit_pin, source_pin) == spec
        for suite in plan.SUITES:
            assert sum(1 for _ in saved(suite, registry)) == len(registry[suite])
        cost = resources(start)
        assert not cost["swap"] and cost["wall_seconds"] < 5400
        write(
            FREEZE,
            dict(
                bind=spec,
                suites=signatures,
                device=gpu.usage(),
                cost=cost,
                preparation=ready,
                board=[prior, energy(gpu.gpus)],
            ),
        )
        print("Terminal predictions", sha(FREEZE), cost, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
