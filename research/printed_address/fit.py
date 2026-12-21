"""Fit posterior, matched point objective and the patch comparator."""

import sys
import numpy as np
import torch
from safetensors.torch import save
from research.visual_dialogue import common as c
from research.reading_field import study as device
from equisymbol.visual_dialogue import regional_learning as base, regional_evidence as e
from equisymbol.visual_dialogue import (
    print_learning as learn,
    print_location as address,
)
from . import study as s, source, record


def constant(rows):
    data = np.array([v["box"] for v in rows]) / np.tile([x["size"] for x in rows], 2)
    return np.sort(data, axis=0)[(len(rows) - 1) // 2].tolist()


def main(pin):
    begin = s.start("fit", True)
    closed = s.read("record", pin)
    roster = source.roster(closed["source"])
    rows = source.data("train", roster)
    if (
        len(rows) != closed["rows"]
        or closed["ink"] != s.INK
        or any(s.weight(m).exists() for m in s.WEIGHTS)
    ):
        raise ValueError("Registration mismatch or existing assets")
    bound = s.bind(
        "fit",
        s.path("record"),
        s.path("source"),
        s.R / "record.py",
        s.M / "print_learning.py",
        s.M / "print_location.py",
        s.M / "regional_learning.py",
        "research/reading_field/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
    )
    stats, models, out, gpu = {}, {}, {}, {}

    def progress(m, v):
        print(m, v["epoch"], v["updates"], round(v["loss"], 7), flush=True)

    with device.device(gpu) as dev:
        torch.backends.cuda.matmul.allow_tf32 = True
        data = base.Data.collect(rows, record.Examples(rows, closed), dev, stats)
        if int(data.valid.sum().item()) != closed["sites"]:
            raise ValueError("Different site count")
        task = learn.labels(rows, dev)
        torch.cuda.synchronize()
        for m in s.WEIGHTS:
            start = device.NOW()
            net, info = learn.train(data, task, m, progress)
            torch.cuda.synchronize()
            info["seconds"] = device.NOW() - start
            models[m] = net
            out[m] = info
    for k in ("order", "updates"):
        if len({v[k] for v in out.values()}) != 1:
            raise ValueError("Unmatched schedule")
    if out["distribution"]["initial"] != out["absolute"]["initial"]:
        raise ValueError("Unmatched weights")
    for m, net in models.items():
        f = s.weight(m)
        data = net.state_dict()
        digest = c.install(
            f, lambda handle: handle.write(save(data, metadata={"mode": m}))
        )
        f.chmod(0o644)
        loaded = e.restore(f, e.PRIMARY) if m == "patch" else address.load(f)
        if not all(torch.equal(x, loaded.state_dict()[k]) for k, x in data.items()):
            raise ArithmeticError("Inexact load")
        out[m].update(weights=digest, bytes=f.stat().st_size)
    s.release(
        "fit",
        begin,
        bound,
        record=pin,
        source=closed["source"],
        models=out,
        gpu=gpu,
        rows=len(rows),
        sites=closed["sites"],
        constant=constant(rows),
        batch=base.BATCH,
        epochs=base.EPOCHS,
        seed=s.SEED,
        patch=stats,
        ink=s.INK,
        tf32=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
