"""Audit a full post-save replay without changing the states used for evaluation."""

import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

from research.stream_runtime import job
from research.follow_ink import machine as m
from . import train
from .publish import seal
from .study import ARMS, PREFIX, PROJECT, R, E, W, c, f, old, start, receipt


def compare(first, replay):
    if len(first) != len(replay) or not first:
        raise ValueError("Different training length")
    if any(
        (x["step"], y["step"], x["lr"]) != (i, i, y["lr"])
        for i, (x, y) in enumerate(zip(first, replay, strict=True), 1)
    ):
        raise ValueError("Changed schedule")
    maxima = {}
    for name in ARMS:
        diff = np.abs(
            np.array([x[name] for x in first]) - np.array([x[name] for x in replay])
        )
        if diff.shape != (len(first), 4) or not np.isfinite(diff).all():
            raise ValueError("Invalid losses")
        maxima[name] = diff.max(axis=0).tolist()
    return maxima


def restore(folder, name, pin):
    return train.Projection.restore(
        folder / (name + ".safetensors"), pin, "cpu", paired=name != "before"
    ).state_dict()


def run(pin, original_pin):
    tick = start("fit", 20)
    first = c.read(E / "initial.json", original_pin)
    q = receipt("queries", pin)
    prev = old.receipt("fit", PROJECT)
    prefix = f.receipt("prefix", PREFIX)
    if (
        q["prefix"] != PREFIX
        or q["decisions"] != 108204
        or prev["prefix"] != PREFIX
        or first["queries"] != pin
    ):
        raise ValueError("Wrong queries")
    c.check(R / "train.py", first["producer"])
    original = {k: restore(W / "weights", k, first["files"][k]) for k in ARMS}
    reference = list(c.consume(E / "training.jsonl.gz", first["rows"]))
    if len(reference) != first["updates_each"] or len(reference) != 3472:
        raise ValueError("Incomplete ledger")
    with TemporaryDirectory(dir=W) as tmp, job(0.78) as service:
        folder = Path(tmp)
        if len(service.gpus) != 1:
            raise ValueError("One GPU")
        torch.set_float32_matmul_precision("highest")
        before = m.sample(service.gpus[0])
        a = m.now()
        cache, items = train.prepare(q, prefix, service.device)
        seconds = m.now() - a
        mid = m.sample(service.gpus[0])
        out, logs = train.fit(cache, folder, service.device)
        after = m.sample(service.gpus[0])
        peak = torch.cuda.max_memory_allocated()
        if peak > 19 << 30:
            raise MemoryError("GPU ceiling")
        if out["order_sha"] != prev["order"]:
            raise ValueError("Schedule changed")
        loss = compare(reference, logs)
        weights = {}
        for k in ARMS:
            rerun = restore(folder, k, out["files"][k])
            if set(original[k]) != set(rerun):
                raise ValueError("Different model")
            weights[k] = max(
                (original[k][j] - p).abs().max().item() for j, p in rerun.items()
            )
            if not np.isfinite(weights[k]):
                raise ValueError("Invalid weights")
        print("Replay", weights, loss, flush=True)
        again = c.rows(folder / "training.jsonl.gz", logs)
    replay = dict(
        files=out.pop("files"),
        rows=again,
        maximum_parameter_delta=weights,
        maximum_ledger_delta=loss,
        identical_states=all(x == 0 for x in weights.values()),
        identical_losses=reference == logs,
    )
    seal(
        "fit",
        tick,
        [
            R / "train.py",
            R / "confirm.py",
            E / "initial.json",
            E / "training.jsonl.gz",
            E / "queries.json",
            old.R / "fit.py",
            old.E / "fit.json",
            f.E / "prefix.json",
            *q["bindings"],
        ],
        queries=pin,
        original=original_pin,
        files=first["files"],
        rows=first["rows"],
        replay=replay,
        scope="First states and ledger used throughout. Timings, memory and energy below refer only to the independent repeat.",
        prepare_s=seconds,
        cache=items,
        peak=peak,
        meters=[before, mid, after],
        prepare_j=m.consumed(before, mid),
        fit_j=m.consumed(mid, after),
        **out,
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
