"""Process camera and print inputs before comparing their positions or scores."""

import sys
from zipfile import ZipFile
from time import perf_counter
import torch
from equisymbol.camera_intervals import Model
from research.screen_glass import collect, panels, seal
from . import study as a
from .study import g, s, c


def measure():
    t, b = a.begin("outputs", gpu=True)
    _, prior, source = a.previous()
    events = list(
        collect.jobs(
            "adapted", c.consume(panels.ROOT / "index.gz", source["files"]["index.gz"])
        )
    )
    assert len(events) == 640
    items = set()
    rows = []
    start = s.energy()
    net = Model.restore(
        g.EYE,
        prior["weights"]["adapted"],
        s.W / "predict.safetensors",
        prior["weights"]["context"],
        "cuda",
    )
    torch.cuda.synchronize()
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", source["files"]["photos.zip"])
    ) as images, ZipFile(a.W / "outputs.zip", "x") as outputs:
        for event in events:
            image = seal.image(images, event["source"])
            tic = perf_counter()
            answer = net.read(image, auto=event["view"] != "reference")
            torch.cuda.synchronize()
            seconds = perf_counter() - tic
            out = {
                k: collect.store(outputs, items, getattr(answer, k), k)
                for k in ("eqg", "png")
            }
            rows.append(dict(**event, seconds=seconds, response=answer.record(), **out))
    device = s.measure(start)
    files = {
        "outputs.zip": c.sha(a.W / "outputs.zip"),
        "outputs.gz": c.rows(a.W / "outputs.gz", rows),
    }
    a.emit(
        "outputs",
        t,
        b,
        previous=a.PREVIOUS,
        files=files,
        device=device,
        assets=len(items),
        n=len(rows),
        seconds=sum(x["seconds"] for x in rows),
    )


def compare(view, prev, now):
    x, y = prev["response"], now["response"]
    assert all(x[k] == y[k] for k in ("status", "cuts", "span"))
    assert all(len(x[k]) == len(y[k]) for k in ("passage", "question"))
    if view == "reference":
        assert prev["eqg"] == now["eqg"] and prev["png"] == now["png"]
        assert x["passage"] == y["passage"] and x["question"] == y["question"]
    return abs((x["score"] or 0.0) - (y["score"] or 0.0))


def close(pin):
    t, b = a.begin("seal")
    out = a.read("outputs", pin)
    _, prior, source = a.previous()
    base = g.read("adapted", prior["outputs"]["adapted"])
    events = list(
        collect.jobs(
            "adapted", c.consume(panels.ROOT / "index.gz", source["files"]["index.gz"])
        )
    )
    seen = set()
    diffs = []
    deltas = []
    counts = 0
    with ZipFile(
        c.check(panels.ROOT / "photos.zip", source["files"]["photos.zip"])
    ) as photos, ZipFile(
        c.check(a.W / "outputs.zip", out["files"]["outputs.zip"])
    ) as answers:
        for event, before, after in zip(
            events, seal.rows("adapted", base), a.rows(out), strict=True
        ):
            assert {k: before[k] for k in event} == event
            counts += seal.authenticate("lift", after, event, photos, answers, seen)
            deltas.append(compare(event["view"], before, after))
            diffs.append(before["eqg"] != after["eqg"])
        assert (
            set(answers.namelist()) == seen
            and len(seen) == len(answers.namelist()) == out["assets"]
        )
    assert len(diffs) == out["n"] == 640
    a.emit(
        "seal",
        t,
        b,
        outputs=pin,
        previous=a.PREVIOUS,
        unchanged_decisions=len(diffs),
        changed_streams=sum(diffs),
        packets=counts,
        maximum_drift=max(deltas),
    )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        measure()
    else:
        close(*sys.argv[1:])
