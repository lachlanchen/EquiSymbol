"""Uncached whole-page and question latency, including finding the glyphs again each time."""

from __future__ import annotations
import sys
from time import perf_counter
import torch
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.visual_anchors import time as earlier
from . import transfer, transfer_grade as grade, train

OUT = transfer.ROOT / "cost.json"
TIMES = transfer.ARCHIVE / "private-times.gz"
CODE = ("research/visual_anchors/time.py", "research/pooled_reader/transfer_time.py")


def load(doc, gpu):
    from equisymbol.anchor_reader import AnchorReader

    sync = transfer.large.time.sync
    device = gpu.device
    b = doc["bindings"]
    previous = read(transfer.camera.OUT)
    assert previous["bindings"] == b["earlier"]
    models = {}
    assets = {}
    for k in ("predict", "pages"):
        models[k], assets[k] = earlier.prepare(k, device, previous)
    sync(device)
    begin = perf_counter()
    active = b["models"]
    member = train.restore("aligned", active["terminals"]["aligned"], active["trial"], device)
    camera = transfer.camera.train.load(b["earlier"]["fit"], device)
    models["linked"] = AnchorReader(member, camera)
    sync(device)
    elapsed = perf_counter() - begin
    parts = member.layer, camera.net
    params = [p for layer in parts for p in layer.parameters()]
    count = sum(p.numel() for p in params)
    assert count == 401421 and not any(p.requires_grad for p in params)
    assets["linked"] = dict(
        load_seconds=elapsed,
        learned=count,
        camera=sum(p.numel() for p in camera.net.parameters()),
        learned_bytes=sum(p.numel() * p.element_size() for p in params),
        all_buffers_bytes=sum(p.numel() * p.element_size() for layer in parts for p in layer.buffers()),
        frozen=True,
    )
    return models, assets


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
    cases = earlier.collect(read(transfer.camera.OUT), [transfer.for_arm(r, "aligned") for r in rows])
    records = []
    with train.job(0.64) as gpu:
        assert gpu.world == 1
        initial = train.energy(gpu.gpus)
        models, assets = load(doc, gpu)
        for j in range(3):
            for i, (q, raw, expected) in enumerate(cases):
                for k in earlier.NAMES if (i + j) % 2 == 0 else reversed(earlier.NAMES):
                    one = earlier.once(models[k], gpu.device, q, raw, expected[k])
                    records.append(dict(i=i, sweep=j, model=k, **one))
            print("pass", j + 1, len(records), flush=True)
        final = train.energy(gpu.gpus)
        costs = earlier.summarize(records)
        ratio = costs["pages"]["total_seconds"] / costs["linked"]["total_seconds"]
        h = save_rows(TIMES, records)
        assert earlier.summarize(list(load_rows(TIMES, h))) == costs and code == {
            p: sha(p) for p in CODE
        }
        common = costs["linked"]["common_seconds"]
        common_ratio = costs["pages"]["common_seconds"] / common if common else None
        qualified = result["image"]["decision"]["parameters_100x_at_quality"]
        report = dict(
            answers=doc["bindings"]["readers"],
            quality=pin,
            labels={
                "linked": "aligned + question camera",
                "predict": "predict + line camera",
                "pages": "pages + line camera",
            },
            board=[initial, final],
            seconds_and_latency=costs,
            load=assets,
            speed_ratio=ratio,
            common_speed_ratio=common_ratio,
            speed_100x=bool(qualified and ratio >= 100 and common and common_ratio >= 100),
            ledger=h,
            source=code,
            cost=train.original.guard(start),
        )
        write(OUT, report)
        print("cost", ratio, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
