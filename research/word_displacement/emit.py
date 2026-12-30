"""Freeze matched observations from two trained models before joining references."""

from __future__ import annotations
from time import perf_counter
import gc
import os
import sys
import torch
from research.field_communication import emit as pages
from research.page_memory import documents as d
from research.stream_legend import read, sha, write
from research.stream_exam_kit import save_rows, load_rows
from . import learn as l

OUT = l.OUT / "responses.json"
ROWS = l.WORK / "responses.gz"
IMAGES = l.WORK / "marks.zip"
NAMES = ("difference", "sum", "erased", "exchange")
FIELDS = ("id", "page", "index", "clean", "document", "donor", "query", "pixels")


def bind(pm_freeze, trial, difference, summed):
    if not __debug__:
        raise ValueError("Enable release checks")
    b = pages.bind(pm_freeze)
    pack = d.release.verify(b["model"])
    admitted = l.admit(trial)["inputs"]
    clock, _, control, _ = pack["bindings"]["inputs"]
    assert clock == admitted["trial"] and control == admitted["page"]
    trained = dict(zip(l.CONDITIONS, (difference, summed), strict=True))
    for arm, pin in trained.items():
        receipt, folder = l.paths(arm)
        row = l.authenticated.read(receipt, pin)
        l.authenticated.check(folder / "delta.safetensors", row["weights"])
        assert row["job"]["trial"] == trial and row["job"]["condition"] == arm
        assert row["job"]["schedule"] == admitted["schedule"]
        assert row["updates"] == admitted["schedule"]["steps"]
        assert row["parent"] == admitted["parent"] and row["parameters"] == 1620576
    return dict(
        inputs=[pm_freeze, trial, difference, summed],
        pages=b,
        training=trained,
        program=sha(__file__),
        protocol=admitted["protocol"],
        trial=trial,
        page_weights=control,
        experiment=sha(pages.__file__),
    )


def install(model, arm, binding):
    # The native page reader and paragraph reader must share the same language core.
    body = model.scans.net.base
    net = l.restore(body, arm, binding["training"][arm], binding["trial"])
    assert net.base is body
    model.scans.net = net
    return model


def main(*args):
    os.umask(0o077)
    _, t = d.c.setup([OUT, ROWS, IMAGES], cpu=False)
    b = bind(*args)
    items, anchors, _ = pages.data(b["pages"])
    del anchors
    work = [dict(source={k: x[k] for k in FIELDS}, outputs={}) for x in items[0]]
    package = read(d.release.OUT)
    params = package["models"]["page"]["inventory"]["parameters"] + 384
    assert params == 19292247
    layouts = {}
    meters = {}
    gc.collect()
    with d.job(0.77) as run:
        assert run.world == 1
        before = d.energy(run.gpus)
        model = d.release.restore(package, "page", run.device, capture=True)
        with d.witness.Store(IMAGES, True) as pictures:
            for arm, channel in zip(l.CONDITIONS, ("page", "local"), strict=True):
                install(model, arm, b)
                torch.cuda.synchronize(run.device)
                start = perf_counter()
                # Page requests the original and both damage conditions. Local
                # requests only the original. These switches never select weights.
                preds = d.outputs(model, channel, items, pictures, layouts, t)
                torch.cuda.synchronize(run.device)
                seconds = perf_counter() - start
                meters[arm] = dict(
                    seconds=seconds,
                    conditions=len(d.channels(channel)),
                    requests=len(preds),
                )
                for obs, pred in zip(work, preds, strict=True):
                    assert set(pred) == set(d.channels(channel))
                    pred[arm] = pred.pop(channel)
                    assert not set(pred).intersection(obs["outputs"])
                    obs["outputs"].update(pred)
                print("emitted", arm, seconds, flush=True)
                del preds
        assert len(work) == 5349 and all(set(r["outputs"]) == set(NAMES) for r in work)
        hashes = dict(rows=save_rows(ROWS, work), images=sha(IMAGES))
        assert sum(1 for _ in load_rows(ROWS, hashes["rows"])) == 5349
        write(
            OUT,
            dict(
                bindings=b,
                files=hashes,
                counts={k: len(work) for k in NAMES},
                parameters=params,
                meters=meters,
                cost=d.c.device_cost(t, 5400),
                board=[before, d.energy(run.gpus)],
                complete=True,
            ),
        )
        print("terminal", params, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
