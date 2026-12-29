"""Return four private sets of transcriptions and original ink on all photographs."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import torch
from research.follow_ink import machine
from research.amount_reader import emit as writer
from . import study as s, contract as l, train
from .study import c
from .contract import api

OUT = s.W / "production"
LEDGER = OUT / "forms.jsonl.gz"
PACK = OUT / "streams.zip"
SYSTEMS = ("outside", *api.SYSTEMS)
FOLDS = (*s.cord.FOLDS, "vendors")


def inputs():
    for split in s.cord.FOLDS:
        for x, raw in zip(s.cord_rows(split), s.cord.pixels(split), strict=True):
            assert x["source"] == c.digest(raw)
            yield (
                dict(
                    split=split,
                    index=x["index"],
                    source=x["source"],
                    size=x["size"],
                    rgb=x["rgb"],
                ),
                raw,
            )
    for x, raw, _ in s.stream(l.SPLIT, "report"):
        yield (
            dict(
                split="vendors",
                index=x["ordinal"],
                source=x["source"],
                size=[x["width"], x["height"]],
                rgb=x["picture"],
            ),
            raw,
        )


def weights(prepare, preflight, states):
    assert (
        l.read("preflight", preflight)["prepare"] == prepare
        and l.read("prepare", prepare)["admit"]
    )
    data = {}
    b = c.pins([s.path("prepare"), s.path("preflight")])
    for i, (name, h) in enumerate(zip(l.ORDER, states, strict=True)):
        a = l.read(name, h)
        assert (
            a["parents"] == list(states[:i])
            and a["prepare"] == prepare
            and a["preflight"] == preflight
        )
        w = l.path(name)
        data[w.name] = a["weights"]
        b |= c.pins([s.path(name), c.check(w, a["weights"])])
    c.verify(b)
    return data, b


def measure(model, raw):
    torch.cuda.synchronize()
    now = perf_counter()
    page = s.photo(raw)
    decode = perf_counter() - now
    result = model.page(page)
    torch.cuda.synchronize()
    return dict(seconds=perf_counter() - now, decode_s=decode), result, page


def initialize(data, device):
    example = next(s.cord.pixels("train"))
    assert c.digest(example) == s.cord_rows("train")[0]["source"]
    models = {}
    setup = {}
    for name in SYSTEMS:
        start = perf_counter()
        if name == "outside":
            net = api.prior.Reader.load(device=device, mode=name, expected=api.PAST)
        else:
            net = api.Reader.load(l.DIR, device=device, mode=name, expected=data)
        torch.cuda.synchronize()
        ts = perf_counter()
        net.capture(s.photo(example))
        warm, _, _ = measure(net, example)
        setup[name] = dict(
            restore_s=ts - start,
            capture_and_warm_s=perf_counter() - ts,
            example=warm,
            parameters=net.parameters,
            components=net.pins,
        )
        models[name] = net
    return models, setup


def collect(folder, models):
    lines = []
    seen = set()
    with ZipFile(folder / PACK.name, "x") as z:
        for info, raw in inputs():
            order = writer.occasion(len(lines), SYSTEMS)
            arms = {}
            for name in order:
                result = measure(models[name], raw)
                a = writer.record(z, seen, name, result)
                assert a["rgb"] == info["rgb"] and list(result[2].size) == info["size"]
                arms[name] = a
                del result
            lines.append(dict(**info, order=order, arms=arms))
            if len(lines) % 20 == 0:
                print(len(lines), flush=True)
    assert (
        len(lines) == 347
        and len(set(r["rgb"] for r in lines if r["split"] == "vendors")) == 147
    )
    return dict(
        n=len(lines),
        members=len(seen),
        records=c.rows(folder / LEDGER.name, lines),
        packets=c.sha(folder / PACK.name),
    )


def main(prepare, preflight, *states):
    t, b = s.begin(
        "emit",
        *l.bindings(),
        s.R / "train.py",
        s.R / "emit.py",
        s.cord.R / "emit.py",
        s.cord.ROSTER,
        s.M / "reading.py",
        "equisymbol/visible_reply.py",
        gpu=True,
    )
    if OUT.exists():
        raise FileExistsError(OUT)
    weights_by_key, extra = weights(prepare, preflight, states)
    with TemporaryDirectory(dir=s.W) as root:
        with train.device() as job:
            first = machine.sample(0)
            models, setup = initialize(weights_by_key, job.device)
            ready = machine.sample(0)
            result = collect(Path(root), models)
            torch.cuda.synchronize()
            last = machine.sample(0)
            cost = train.final(job, first)
        c.verify(b | extra)
        Path(root).rename(OUT)
    s.finish(
        "emit",
        t,
        b | extra,
        split=l.SPLIT,
        prepare=prepare,
        preflight=preflight,
        states=states,
        weights=weights_by_key,
        setup=setup,
        warm_energy=[ready, last],
        warm_j=machine.consumed(ready, last),
        **result,
        **cost,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
