"""Four matched assignments on all pages. No reference values."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import sys

import torch
from research import stream_runtime
from research.follow_ink import machine
from research.amount_reader import emit as prior, fit
from equisymbol.visual_dialogue import transfer_amounts as agent
from . import study as s, teachers, train
from .study import c, old

OUT = s.W / "production"
RECORDS = OUT / "output.jsonl.gz"
PACKETS = OUT / "output.zip"


def bind(pins):
    original, b = fit.checked("detector", s.DETECTOR, s.SOURCE)
    b.update(
        s.bind(
            s.R / "emit.py",
            old.R / "emit.py",
            c.M / "transfer_amounts.py",
            c.M / "reading.py",
            "equisymbol/visible_reply.py",
            "equisymbol/read_amounts.py",
            "equisymbol/read_receipt.py",
        )
    )
    assert agent.CONDITIONS == s.METHODS and s.PUBLIC_KEYS == tuple(s.METHODS)
    fits = {}
    for name, pin in zip(s.PARTS, pins, strict=True):
        rec, h = s.read(name, pin)
        assert rec["role"] + "-" + rec["condition"] == name
        b.update(h)
        fits[name] = rec
        b[str(s.weight(name))] = rec["weights"]
    assert len({x["observations"] for x in fits.values()}) == 1
    for k in ("pen", "assign"):
        train.matched(fits[k + "-inside"], fits[k + "-outside"])
    params = {
        key: dict(
            detector=original["weights"],
            assign=fits["assign-" + a]["weights"],
            pen=fits["pen-" + p]["weights"],
        )
        for key, (a, p) in s.METHODS.items()
    }
    c.verify(b)
    return params, b


def measure(net, raw):
    torch.cuda.synchronize()
    start = perf_counter()
    page = agent.photo(raw)
    decode = perf_counter()
    result = net.page(page)
    torch.cuda.synchronize()
    return dict(seconds=perf_counter() - start, decode_s=decode - start), result, page


def prepare(params, device, raw):
    begin = perf_counter()
    models = {}
    clocks = {}
    for mode, pins in params.items():
        i = perf_counter()
        model = agent.Reader.load(device=device, mode=mode, expected=pins)
        torch.cuda.synchronize()
        setup = perf_counter()
        model.capture(agent.photo(raw))
        elapsed, _, _ = measure(model, raw)
        clocks[mode] = dict(
            restore=setup - i,
            first=perf_counter() - setup,
            warmup=elapsed,
            parameters=model.parameters,
            assets=model.pins,
        )
        models[mode] = model
    return models, dict(by_mode=clocks, total=perf_counter() - begin)


def run(models, folder, cases):
    records = []
    seen = set()
    with ZipFile(folder / PACKETS.name, "x") as z:
        for split in old.FOLDS:
            for doc, raw in zip(cases[split], old.pixels(split), strict=True):
                assert doc["source"] == c.digest(raw)
                order = prior.occasion(len(records), s.PUBLIC_KEYS)
                outputs = {k: measure(models[k], raw) for k in order}
                arms = {k: prior.record(z, seen, k, outputs[k]) for k in order}
                assert all(entry["rgb"] == doc["rgb"] for entry in arms.values())
                records.append(dict(**doc, arms=arms, order=order))
                del outputs, arms
                if len(records) % 20 == 0:
                    print(
                        split,
                        len(records),
                        round(sum(r["arms"]["outside"]["seconds"] for r in records), 3),
                        flush=True,
                    )
    assert len(records) == 200
    return dict(
        count=len(records),
        records=c.rows(folder / RECORDS.name, records),
        packets=c.sha(folder / PACKETS.name),
        members=len(seen),
    )


def main(*pins):
    t = s.begin("emit", True)
    if OUT.exists():
        raise FileExistsError(OUT)
    params, b = bind(pins)
    cases, h = old.groups("source", s.SOURCE)
    teachers.configure()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with TemporaryDirectory(dir=s.W) as folder:
        with stream_runtime.job(0.94) as job:
            assert job.gpus == (0,)
            models, setup = prepare(params, job.device, prior.warmup(cases))
            before = machine.sample(0)
            observations = run(models, Path(folder), cases)
            torch.cuda.synchronize()
            after = machine.sample(0)
            gpu = job.usage()
        c.verify(b | h)
        Path(folder).rename(OUT)
    s.publish(
        "emit",
        t,
        b | h,
        gpu=gpu,
        energy=[before, after],
        board_j=machine.consumed(before, after),
        load=setup,
        fits=list(pins),
        source=s.SOURCE,
        **observations,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
