"""Read the book-restoration PNGs after full context training, including visible sites."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import torch
import numpy as np

from research.stream_legend import read, sha, write
from research.glyph_context import drawing as old, train as book
from equisymbol.grouped_reading import restore
from . import train, emit


OUT = train.PUBLIC / "drawing.json"
DEST = train.PRIVATE / "drawing"
CODE = (*old.CODE, *emit.CODE, "research/context_words/drawing.py")
TOLERANCE = {"hidden": 2, "visible": 1}


def check(folder, files):
    if {f.name: sha(f) for f in folder.iterdir()} != files:
        raise ValueError("Missing drawing decisions or pixels")


def original(pin):
    if not __debug__ or sha(old.OUTPUT) != pin:
        raise ValueError("Need the original drawing measurements")
    record = read(old.OUTPUT)
    assert record["fits"]["shared"] == train.PARENT
    folder = old.DEST / "shared"
    base = record["methods"]["shared"]
    check(folder, base["files"])
    with np.load(folder / "decisions.npz", allow_pickle=False) as pack:
        before = dict(pack)
    assert old.summarize(before, True) == base["scores"]
    return before, base["scores"]


def comparisons(data, before):
    comparison = old.comparisons(data, before)
    for k, limit in TOLERANCE.items():
        item = comparison[k]
        item["retained"] = (item["gains"] - item["losses"]) * 100 >= -limit * item["n"]
    return comparison


def closed(pin, release):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require the complete signed restoration result")
    record = read(OUT)
    before, base = original(record["prior"])
    assert record["release"] == release and record["reference"] == base
    assert record["code"] == {p: sha(p) for p in CODE}
    assert set(record["models"]) == set(train.learning.MODES)
    for arm, item in record["models"].items():
        check(DEST / arm, item["files"])
        with np.load(DEST / arm / "decisions.npz", allow_pickle=False) as pack:
            pred = dict(pack)
        assert old.summarize(pred, True) == item["scores"]
        assert item["reference"] == comparisons(pred, before)
    return record


@torch.inference_mode()
def main(pin, prior):
    t = perf_counter()
    book.bounds(20, True)
    if OUT.exists() or DEST.exists():
        raise FileExistsError("Keep the terminal comparison")
    release = emit.closed(pin)
    code = {p: sha(p) for p in CODE}
    before, base = original(prior)
    with book.job(0.72) as worker, TemporaryDirectory(dir=train.PRIVATE) as tmp:
        assert worker.world == 1
        device = worker.device
        start = book.energy(worker.gpus)
        bench = old.windows(worker)
        views = book.images.Images.load(device)
        keys, bank, observer = old.prior.palette(views)
        assert observer == read(old.prior.RECEIPT)["observer"]
        results = {}
        for arm, row in release["bindings"]["fits"].items():
            loc = train.paths(arm)[1] / "weights.safetensors"
            net = restore(loc, row["reader"], "deletion", device).layer
            assert net.plain() is net.encoder
            assert train.immutable(net) == read(train.TRIAL)["measure"][arm]["stationary"]
            data, item = old.replay(net, bench, views, keys, bank, Path(tmp) / arm, device, before, None)
            item["reference"] = comparisons(data, before)
            results[arm] = item
            print(arm, item["reference"], flush=True)
        assert code == {p: sha(p) for p in CODE}
        record = dict(
            prior=prior,
            release=pin,
            reference=base,
            code=code,
            models=results,
            observer=observer,
            begin=start,
            end=book.energy(worker.gpus),
            cost=book.original.guard(t),
        )
        assert record["cost"]["wall_seconds"] < 7200
        Path(tmp).rename(DEST)
        write(OUT, record)
        print("drawing", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
