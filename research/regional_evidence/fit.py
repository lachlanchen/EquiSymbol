"""Matched training on recorded final observations, without validation data."""

import sys
import torch
from safetensors.torch import save
from research.answer_region import record, source, study as old
from research.reading_field import study as device
from research.visual_dialogue import common as c
from equisymbol.visual_dialogue import (
    regional_evidence as e,
    regional_learning as train,
)
from . import study as s


def main(pin):
    start = s.start("fit", True)
    if pin != s.RECORD or any(s.weight(mode).exists() for mode in e.MODES):
        raise ValueError("Training archive changed or weights exist")
    bound = s.bind(
        "fit",
        old.path("record"),
        old.R / "record.py",
        s.M / "regional_learning.py",
        "research/reading_field/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
    )
    closed = old.read("record", pin)
    _, rows, _ = source.sources(closed["source"])
    if len(rows) != s.N or len(rows) != closed["train"]:
        raise ValueError("Training count")
    examples = record.Examples(rows, closed)
    gpu, stats, results = {}, {}, {}
    models = {}

    def progress(mode, x):
        print(mode, x["epoch"], x["updates"], round(x["loss"], 7), flush=True)

    with device.device(gpu) as dev:
        torch.backends.cuda.matmul.allow_tf32 = True
        arrays = train.Data.collect(rows, examples, dev, stats)
        if int(arrays.valid.sum().item()) != closed["sites"]:
            raise ValueError("Site count mismatch")
        mom = arrays.moments()
        torch.cuda.synchronize()
        for mode in e.MODES:
            t = device.NOW()
            models[mode], rec = train.train(arrays, mode, mom, progress)
            torch.cuda.synchronize()
            rec["seconds"] = device.NOW() - t
            results[mode] = rec
    if any(
        len({v[k] for v in results.values()}) != 1
        for k in ("initial", "order", "parameters", "updates")
    ):
        raise ValueError("Different order, initialization or training effort")
    for mode, net in models.items():
        f = s.weight(mode)
        state = net.state_dict()
        h = c.install(
            f, lambda stream: stream.write(save(state, metadata={"mode": mode}))
        )
        f.chmod(0o644)
        replica = e.restore(f, mode)
        if not all(torch.equal(x, replica.state_dict()[k]) for k, x in state.items()):
            raise ArithmeticError("Inexact restored predictor")
        results[mode].update(weights=h, bytes=f.stat().st_size)
    s.release(
        "fit",
        start,
        bound,
        record=pin,
        source=closed["source"],
        ink=closed["ink"],
        gpu=gpu,
        rows=len(rows),
        sites=closed["sites"],
        labels=stats,
        models=results,
        tf32=True,
        epochs=train.EPOCHS,
        batch=train.BATCH,
        seed=train.SEED,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
