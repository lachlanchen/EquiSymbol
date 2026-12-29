"""One clean pass per arm and photograph, with no score or label access."""

import sys
from time import perf_counter
from zipfile import ZipFile
import torch
from safetensors.torch import load_file
from equisymbol.visual_dialogue import transfer_amounts as app
from research import stream_runtime
from research.detector_transfer import emit as e
from research.follow_ink import machine

from . import study as t, fit
from .study import old, c, prev


def restore(device, name, expected):
    sources = app.sources(
        app.ROOT, app.receipts.DEFAULT / "detector.safetensors", "outside"
    )
    if name in t.FIT:
        sources["assign"] = t.W / t.weight(name)
    net = app.receipts.Machine()
    for key, layer in zip(
        ("detector", "pen", "assign"),
        (net.detector, net.pen, net.allocate),
        strict=True,
    ):
        layer.load_state_dict(
            load_file(c.check(sources[key], expected[key])), strict=True
        )
    assert torch.equal(net.pen.code, app.lens.simplex(len(app.lens.ALPHABET) + 1))
    net.eval().requires_grad_(False).to(
        device=device, memory_format=torch.channels_last
    )
    total = sum(p.numel() for p in net.parameters())
    assert total == t.TOTAL
    return app.Reader(
        app.receipts.Compiled(net, device),
        app.receipts.Printer(),
        name,
        total,
        expected.copy(),
    )


def collect(fd, models, groups, records, seen):
    with ZipFile(fd, "w") as store:
        for part in old.FOLDS:
            for row, payload in zip(groups[part], old.pixels(part), strict=True):
                assert c.digest(payload) == row["source"]
                order = e.prior.occasion(len(records), t.READ)
                responses = {k: e.measure(models[k], payload) for k in order}
                arms = {k: e.prior.record(store, seen, k, responses[k]) for k in order}
                assert all(q["rgb"] == row["rgb"] for q in arms.values())
                records.append(row | dict(order=order, arms=arms))
                if len(records) % 25 == 0:
                    print(part, len(records), flush=True)


def main(*digests):
    tick, b = t.begin(
        "write",
        t.path("target"),
        *(t.path(key) for key in t.FIT),
        t.R / "fit.py",
        t.R / "write.py",
        gpu=True,
    )
    models = {}
    assets = {}
    lookup = dict(zip(t.FIT, digests, strict=True))
    fits = [t.read(k, p) for k, p in lookup.items()]
    target = fits[0]["target"]
    prior = t.read("target", target)
    for i, (k, f) in enumerate(zip(t.FIT, fits)):
        fit.match(fits[0], f)
        assert f["comparators"] == list(digests[:i])
        assert c.sha(t.file(f, t.weight(k))) == f["weights"]
        assets[k] = prior["pins"] | dict(assign=f["weights"])
    assert len({f["weights"] for f in fits}) == 3
    assets["outside"] = prior["pins"]
    cases, inputs = old.groups("source", prev.SOURCE)
    frozen, _ = prev.read("emit", t.BASE)
    original, extra = e.bind(frozen["fits"])
    assert original["outside"] == assets["outside"]
    groups = cases
    e.teachers.configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    startup = {}
    with stream_runtime.job(t.FRACTION) as job:
        assert job.gpus == (0,)
        warm = e.prior.warmup(cases)
        for name in t.READ:
            start = perf_counter()
            net = restore(job.device, name, assets[name])
            torch.cuda.synchronize()
            ready = perf_counter()
            net.capture(app.photo(warm))
            elapsed, result, page = e.measure(net, warm)
            startup[name] = dict(
                load=ready - start,
                graph_and_first=perf_counter() - ready,
                warmup=elapsed,
            )
            del result, page
            models[name] = net
        records = []
        seen = set()
        before = machine.sample(0)
        c.install(
            t.W / t.PACKETS, lambda fd: collect(fd, models, groups, records, seen)
        )
        torch.cuda.synchronize()
        after = machine.sample(0)
        gpu = job.usage()
    assert len(records) == 200
    c.rows(t.W / t.MARKS, records)
    t.publish(
        "write",
        tick,
        b | inputs | extra,
        [t.MARKS, t.PACKETS],
        gpu=gpu,
        source=prev.SOURCE,
        load=startup,
        fits=lookup,
        members=len(seen),
        count=len(records),
        expected=assets,
        target=target,
        parameters=t.TOTAL,
        energy=[before, after],
        board_j=machine.consumed(before, after),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
