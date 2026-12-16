"""Complete queries, including locating the glyphs again on each call."""

from collections import defaultdict
import sys
from time import perf_counter, perf_counter_ns
from zipfile import ZipFile

import numpy as np
import torch

from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows
from research.answer_transfer import emit as large, verify, sources
from . import train, emit, grade

OUT = train.PUBLIC / "cost.json"
TIMES = train.PRIVATE / "clock.gz"
NAMES = ("linked", "predict", "pages")


def prepare(key, device, model):
    start = perf_counter()
    bound = model["bindings"]
    if key == "linked":
        pipe = emit.restore(bound, device)
        sensor = pipe.layer.eye.net
        reader = pipe.intervals.reader
        layers = (reader.layer, sensor)
    else:
        old = large.old
        if key == "predict":
            reader = emit.reader.restore("predict", bound["reader"], bound["trial"], device)
            extra = ()
        else:
            assert key == "pages"
            reader = old.prior.base.whole.load(old.prior.base.PAGES, device=device)
            extra = (reader.eye,)
        layer = large.VisualInput(device=device, match=False)
        sensor = layer.eye.net
        pipe = large.AnswerPipeline(reader, layer=layer, device=device)
        layers = (reader.layer, sensor, *extra)
    large.time.sync(device)
    elapsed = perf_counter() - start
    tensors = [p for layer in layers for p in layer.parameters()]
    buffers = [p for layer in layers for p in layer.buffers()]
    count = sum(p.numel() for p in tensors)
    assert count == dict(linked=404954, predict=633304, pages=40813398)[key]
    return pipe, dict(
        load_seconds=elapsed,
        learned=count,
        camera=sum(p.numel() for p in sensor.parameters()),
        learned_bytes=sum(p.numel() * p.element_size() for p in tensors),
        all_buffers_bytes=sum(p.numel() * p.element_size() for p in buffers),
        frozen=not any(p.requires_grad for p in tensors),
    )


def collect(doc, rows):
    inputs = sources.inputs(large.COHORT)
    _, previous = large.closed(doc["bindings"]["earlier"])
    press = large.Press()
    counts = defaultdict(int)
    jobs = []
    with ZipFile(large.STORE / "pages.zip") as pictures:
        for data, new, old in zip(inputs, rows, previous, strict=True):
            key = data["key"]
            if counts[key] >= 8:
                continue
            counts[key] += 1
            assert data["id"] == new["id"] == old["id"] and new["raster"] == old["raster"]
            _, questions, image, _ = press.item(data)
            raw = verify.verified_bytes(pictures, new["raster"])
            assert raw == large.png(image)
            for j, q in enumerate(questions):
                target = next(
                    r["result"] for r in new["records"] if (r["arm"], r["slot"]) == ("linked", j)
                )
                prior = next(
                    r["arms"]
                    for r in old["records"]
                    if (r["view"], r["slot"], r["question"]) == ("image", j, "aligned")
                )
                jobs.append(
                    (q, raw, dict(linked=target, predict=prior["predict"], pages=prior["pages"]))
                )
    assert len(jobs) == 64
    return jobs


def once(model, device, q, raw, previous):
    large.time.sync(device)
    start = perf_counter_ns()
    try:
        result = model.read(q, raw)
        pixels = result.evidence
        error = None
    except ValueError as exc:
        error = str(exc)
    large.time.sync(device)
    elapsed = perf_counter_ns() - start
    if error is not None:
        if previous.get("error") not in ("width", "camera"):
            raise RuntimeError("Unexpected failure during timing")
        return dict(ns=elapsed, failed=previous["error"], error=error)
    assert not previous.get("error") and result.status == "quoted"
    assert result.reply.origin[0]["position"] == previous["left"]
    assert (
        pixels.fingerprint == previous["observed"] and result.visual.fingerprint == previous["visible"]
    )
    return dict(ns=elapsed, failed=None, pixels=pixels.fingerprint)


def summarize(rows):
    costs = {}
    for k in NAMES:
        samples = [r for r in rows if r["model"] == k]
        vals = np.array([r["ns"] for r in samples], np.int64)
        assert len(samples) == 192 and vals.min() > 0
        costs[k] = dict(
            calls=len(samples),
            failures=sum(bool(s["failed"]) for s in samples),
            total_seconds=vals.sum().item() / 1e9,
            median_ms=float(np.median(vals)) / 1e6,
            p95_ms=float(np.percentile(vals, 95)) / 1e6,
            seconds=[sum(s["ns"] for s in samples if s["sweep"] == j) / 1e9 for j in range(3)],
        )
    common = {(s["i"], s["sweep"]) for s in rows if s["failed"]}
    n = 192 - len(common)
    for k in NAMES:
        sub = [x["ns"] for x in rows if x["model"] == k and (x["i"], x["sweep"]) not in common]
        assert len(sub) == n
        costs[k].update(common_returns=n, common_seconds=sum(sub) / 1e9)
    return costs


@torch.inference_mode()
def main(pin):
    t = perf_counter()
    if OUT.exists() or TIMES.exists():
        raise FileExistsError(OUT)
    if not __debug__ or sha(grade.OUT) != pin:
        raise ValueError("Require pinned quality comparisons")
    decision = read(grade.OUT)
    assert sha(grade.LEDGER) == decision["rows"] and sha(grade.before.OUTPUT) == decision["previous"]
    assert {k: sha(k) for k in grade.CODE} == decision["code"]
    train.bounds(20, True)
    large.old.prior.base.previous.fit.data.lens.numerical()
    doc, rows = emit.closed(decision["answers"])
    jobs = collect(doc, rows)
    records = []
    with emit.reader.job(0.64) as gpu:
        assert gpu.world == 1
        start = emit.reader.energy(gpu.gpus)
        device = gpu.device
        models = {}
        assets = {}
        for k in NAMES:
            models[k], assets[k] = prepare(k, device, doc)
        for sweep in range(3):
            for j, (q, raw, expected) in enumerate(jobs):
                for key in NAMES if (sweep + j) % 2 == 0 else reversed(NAMES):
                    record = once(models[key], device, q, raw, expected[key])
                    records.append(dict(i=j, sweep=sweep, model=key, **record))
            print("clock", sweep + 1, len(records), flush=True)
        energy = [start, emit.reader.energy(gpu.gpus)]
        costs = summarize(records)
        ratio = costs["pages"]["total_seconds"] / costs["linked"]["total_seconds"]
        h = save_rows(TIMES, records)
        result = dict(
            quality=pin,
            seconds_and_latency=costs,
            load=assets,
            speed_ratio=ratio,
            speed_100x=bool(decision["comparable"] and ratio >= 100),
            board=energy,
            ledger=h,
            source=sha(__file__),
            cost=train.guard(t),
        )
        write(OUT, result)
        print(sha(OUT), ratio, result["cost"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
