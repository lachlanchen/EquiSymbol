"""One shared pass per batch through the five conditional estimators."""

import sys
import torch
from safetensors.numpy import save
from equisymbol.visual_dialogue import region_learning as m, answer_region as r
from research.reading_field import study as device
from research.visual_dialogue import common as c
from . import source, record, study as s


def main(pin):
    start = s.start("fit", gpu=True)
    closed = s.read("record", pin)
    _, train, _ = source.sources(closed["source"])
    bound = s.bind(
        "fit",
        s.path("record"),
        s.R / "source.py",
        s.R / "record.py",
        s.M / "region_learning.py",
        "research/reading_field/study.py",
        "research/follow_ink/machine.py",
        "research/stream_runtime.py",
    )
    if s.WEIGHT.exists() or len(train) != closed["train"]:
        raise ValueError("Existing coefficients or incorrect input count")
    data = record.Examples(train, closed)
    gpu = {}

    def show(row):
        print("epoch", row["epoch"], row["updates"], row["loss"], flush=True)

    with device.device(gpu) as dev:
        arrays = m.Batch.collect(data, dev)
        if int(arrays.valid.sum().item()) != closed["sites"]:
            raise ValueError("Incomplete training grid")
        torch.cuda.synchronize()
        t = device.NOW()
        params, history = m.train(arrays, report=show)
        torch.cuda.synchronize()
        seconds = device.NOW() - t
    digest = c.install(s.WEIGHT, lambda stream: stream.write(save(params)))
    s.WEIGHT.chmod(0o644)
    check = r.coefficients(c.check(s.WEIGHT, digest))
    if not all((check[k] == params[k]).all() for k in r.ARMS):
        raise ValueError("Serving coefficients changed")
    s.release(
        "fit",
        start,
        bound,
        record=pin,
        source=closed["source"],
        ink=closed["ink"],
        gpu=gpu,
        rows=len(train),
        parameters={k: x.size for k, x in params.items()},
        sites=closed["sites"],
        weights=digest,
        bytes=s.WEIGHT.stat().st_size,
        epochs=history,
        updates=history[-1]["updates"],
        training_s=seconds,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
