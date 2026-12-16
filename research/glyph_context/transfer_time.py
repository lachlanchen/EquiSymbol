"""Uncached whole-page and question latency, including finding the glyphs again each time."""

from __future__ import annotations
from collections import Counter
from zipfile import ZipFile
import sys
import numpy as np
from time import perf_counter
import torch
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.visual_anchors import time as earlier
from . import transfer, transfer_grade as grade, train

OUT = transfer.ROOT / "cost.json"
TIMES = transfer.ARCHIVE / "private-times.gz"
CODE = ("research/visual_anchors/time.py", "research/glyph_context/transfer_time.py")


def load(doc, gpu):
    sync = transfer.large.time.sync
    active = doc["bindings"]["models"]
    device = gpu.device
    sync(device)
    begin = perf_counter()
    member = train.restore("shared", active["terminals"]["shared"], active["trial"], device)
    layer = transfer.large.VisualInput(device=device, match=False)
    model = transfer.large.AnswerPipeline(member, layer=layer, device=device)
    sync(device)
    elapsed = perf_counter() - begin
    parts = member.layer, member.eye, layer.eye.net
    params = [p for m in parts for p in m.parameters()]
    count = sum(p.numel() for p in params)
    assert count == 16_624_555 and len({p.data_ptr() for p in params}) == len(params)
    return model, dict(
        load_seconds=elapsed,
        learned=count,
        camera=sum(p.numel() for p in layer.eye.net.parameters()),
        learned_bytes=sum(p.numel() * p.element_size() for p in params),
        all_buffers_bytes=sum(p.numel() * p.element_size() for m in parts for p in m.buffers()),
        frozen=not any(p.requires_grad for p in params),
    )


def collect(rows, hits):
    inputs = transfer.sources.inputs(transfer.large.COHORT)
    press = transfer.large.Press()
    counts = Counter()
    jobs = []
    with ZipFile(transfer.large.STORE / "pages.zip") as pictures:
        for page, record, score in zip(inputs, rows, hits, strict=True):
            assert page["id"] == record["id"] == score["id"]
            key = page["key"]
            assert key == score["key"]
            assert score["timed"] == [counts[key] < 8] * 2
            counts[key] += 1
            if not score["timed"][0]:
                continue
            _, qs, image, _ = press.item(page)
            raw = earlier.verify.verified_bytes(pictures, record["raster"])
            assert raw == transfer.large.png(image)
            for j, q in enumerate(qs):
                expected = next(
                    r["arms"]["shared"]
                    for r in record["records"]
                    if (r["view"], r["slot"], r["question"]) == ("image", j, "aligned")
                )
                right = score["image"]["shared"][j]["exact"]
                jobs.append((q, raw, expected, right))
    assert len(jobs) == 64 and set(counts.values()) == {64} and len(counts) == 4
    return jobs


def summary(rows):
    assert [(r["sweep"], r["i"]) for r in rows] == [(j, i) for j in range(3) for i in range(64)]
    ns = np.array([r["ns"] for r in rows], np.int64)
    assert ns.min() > 0
    assert all(not r["failed"] or not r["correct"] for r in rows)
    successful = sum(int(r["correct"]) for r in rows)
    assert successful % 3 == 0
    return dict(
        calls=len(rows),
        failures=sum(bool(s["failed"]) for s in rows),
        total_seconds=int(ns.sum()) / 1e9,
        median_ms=float(np.median(ns)) / 1e6,
        p95_ms=float(np.percentile(ns, 95)) / 1e6,
        seconds=[int(t) / 1e9 for t in ns.reshape(3, -1).sum(1)],
        timed_correct=successful // 3,
    )


@torch.inference_mode()
def main(pin):
    start = perf_counter()
    code = {p: sha(p) for p in CODE}
    train.bounds(20, True)
    if OUT.exists() or TIMES.exists() or sha(grade.OUT) != pin:
        raise ValueError("Need terminal transfer result and a new timing path")
    result = read(grade.OUT)
    assert result["code"] == {p: sha(p) for p in grade.CODE}
    assert result["ledger"] == sha(grade.LEDGER)
    doc, rows = transfer.frozen(result["answers"])
    transfer.large.old.prior.base.previous.fit.data.lens.numerical()
    cases = collect(rows, load_rows(grade.LEDGER, result["ledger"]))
    assert result["comparison"] == sha(grade.qwen.OUT)
    prices = read(grade.qwen.OUT)["price"]
    records = []
    with train.job(0.64) as gpu:
        assert gpu.world == 1
        initial = train.energy(gpu.gpus)
        model, state = load(doc, gpu)
        for j in range(3):
            for i, (q, raw, expected, right) in enumerate(cases):
                out = earlier.once(model, gpu.device, q, raw, expected)
                records.append(dict(i=i, sweep=j, correct=right, **out))
            print("pass", j + 1, len(records), flush=True)
        final = train.energy(gpu.gpus)
        assert all(b["boards"][0]["uuid"] == prices["physical_board"] for b in (initial, final))
        h = save_rows(TIMES, records)
        cost = summary(records)
        reference = prices["latency"]["image"]
        assert cost["calls"] == reference["calls"] == 192
        assert cost["timed_correct"] == sum(
            r["arms"]["shared"]["timed_correct"] for r in result["image"]["collections"].values()
        )
        assert state["learned"] == result["decision"]["reader"]
        assert summary(list(load_rows(TIMES, h))) == cost and code == {p: sha(p) for p in CODE}
        ratio = reference["total_seconds"] / cost["total_seconds"]
        seconds = cost["total_seconds"] / (3 * cost["timed_correct"]) if cost["timed_correct"] else None
        per = prices["seconds_per_correct"]["image"]
        valid = result["decision"]["quality"] and prices["verified"]
        report = dict(
            answers=result["answers"],
            quality=pin,
            comparison=result["comparison"],
            board=[initial, final],
            seconds_and_latency=cost,
            load=state,
            generator=prices,
            seconds_per_correct=seconds,
            ratio_time_per_correct=per / seconds if per and seconds and prices["verified"] else None,
            speed_ratio=ratio,
            speed_at_quality=bool(valid and ratio >= 100),
            parameters_at_quality=valid and result["decision"]["parameters_at_quality"],
            ledger=h,
            source=code,
            cost=train.original.guard(start),
        )
        write(OUT, report)
        print("cost", ratio, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
