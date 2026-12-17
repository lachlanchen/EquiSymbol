"""Re-evaluate the four-block reader with automatic measurement of the page."""

from __future__ import annotations
import sys
import os
from time import perf_counter
import torch
from hashlib import sha256
from zipfile import ZipFile
from research.stream_legend import read, sha, write
from research.stream_exam_kit import load_rows, save_rows
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.one_field import common as c, paragraphs as earlier, records
from research.evidence_geometry import emit, selection
from research.question_change import paths as d
from . import release, prepare as a, documents as docs

ROOT = a.PRIVATE / "prints"
OUT = a.PUBLIC / "prints.json"
ANSWERS = ROOT / "answers.gz"
TIMES = ROOT / "timed.gz"
IMAGES = ROOT / "marks.zip"
FILES = ANSWERS, TIMES, IMAGES
CODE = ("research/page_memory/prints.py", "research/page_memory/documents.py", *earlier.SOURCES)


def binding(compiled):
    package = release.verify(compiled)
    adapter = d.read(release.learn.TRIAL, package["bindings"]["inputs"][0])["bindings"]
    chosen = selection.verify(adapter["nomination"])
    dev = d.read(selection.DEV, chosen["development"])
    prior = emit.closed("development", dev["native"])
    assert prior["bindings"]["models"] == adapter["language"]
    assert prior["bindings"]["plan"] == emit.STUDY
    assert chosen["short"] == adapter["name"]
    return dict(
        compiled=compiled,
        baseline=dev["native"],
        paper=sha(emit.archive("development", "pages")),
        language=chosen["short"],
        protocol=a.RULE,
        plan=emit.STUDY,
        code={k: sha(k) for k in CODE},
    )


def originals(b):
    stage = "development"
    f, root = emit.paths(stage)
    earlier = d.read(f, b["baseline"])
    calls, items = emit.dev.inputs(b["plan"])
    photos = read(emit.dev.LEDGER)
    catalog = list(emit.work(items, photos, b["language"]))
    prior = [
        r
        for r in load_rows(root / "calls.gz", earlier["files"]["calls.gz"])
        if r["camera"] == b["language"]
    ]
    assert len(prior) == len(catalog) == len(items) * 8 == 3080 and len(calls) == len(items) * 6
    assert all({k: r[k] for k in m} == m for m, r in zip(catalog, prior, strict=True))
    images = {m["raster"] for m in catalog}
    with ZipFile(d.check(emit.archive(stage, "pages"), b["paper"])) as stream:
        assert images == set(stream.namelist()) and len(stream.namelist()) == 770
        pages = {k: stream.read(k) for k in images}
    assert all(sha256(v).hexdigest() == k for k, v in pages.items())
    return catalog, items, pages, prior


def summary(results, times):
    stats = {}
    assert len(results) == 3080 and len(times) == 768
    for view in emit.r.VIEWS:
        group = [z for z in results if z["format"] == view]
        layout = {z["page"]: z["reply"]["auto"]["camera"] for z in group}
        assert len(layout) == 385
        hits = [z for z in times if z["format"] == view]
        assert len(hits) == 384
        stats[view] = dict(
            pages=len(layout),
            routed=sum(y == "lines" for y in layout.values()),
            questions=len(group),
            serial=len(hits),
            same=sum(z["reply"] == results[z["index"]]["reply"]["auto"] for z in hits),
        )
    return stats


def saved(pin):
    x = d.read(OUT, pin)
    b = x["bindings"]
    assert x["complete"] and b == binding(b["compiled"])
    assert x["files"] == {f.name: sha(f) for f in FILES}
    rows, clock = [list(load_rows(f, x["files"][f.name])) for f in FILES[:2]]
    assert summary(rows, clock) == x["stats"]
    return x, rows, clock


def main(compiled):
    _, t = c.setup((OUT, *FILES), cpu=False)
    b = binding(compiled)
    package = read(release.OUT)
    material = originals(b)
    rows, items, images, _ = material
    outputs = []
    with job(0.73) as owner, docs.witness.Store(IMAGES, True) as store:
        before = energy(owner.gpus)
        start = perf_counter()
        net = release.restore(package, "page", owner.device, capture=True)
        torch.cuda.synchronize(owner.device)
        restore = perf_counter() - start
        decisions = {k: records.route(raw, net) for k, raw in images.items()}
        for i, (m, q) in enumerate(earlier.release_cases(rows, items)):
            data = images[m["page"]]
            reply = docs.predictions(
                net,
                store,
                decisions[m["page"]],
                data,
                q,
                intended="lines",
                erase=m["condition"] == "erased",
            )
            outputs.append(dict(**m, reply=reply))
            if (i + 1) % 512 == 0:
                print("paragraphs", i + 1, c.device_cost(t, 5400)["wall_seconds"], flush=True)
        times, meters = earlier.repeats(net, material, store, owner, t)
        after = energy(owner.gpus)
        counts = summary(outputs, times)
        report = net.inventory()
        device = c.device_cost(t, 5400)
    for file, records_ in ((ANSWERS, outputs), (TIMES, times)):
        assert list(load_rows(file, save_rows(file, records_))) == records_
    write(
        OUT,
        dict(
            bindings=b,
            inventory=report,
            restore=restore,
            files={f.name: sha(f) for f in FILES},
            cost=device,
            board=[before, after],
            serial=meters,
            stats=counts,
            complete=True,
        ),
    )
    print("terminal", counts, sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
