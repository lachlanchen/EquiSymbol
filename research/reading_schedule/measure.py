"""A single warmed reader answers Q1, then sees Q2, with no cross-page cache."""

from contextlib import ExitStack
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys

import torch

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.evidence_geometry import emit, selection, requests as q, release
from research.page_inquiries import runtime as m, observe as earlier
from equisymbol.reading_schedule import Schedule
from . import trial

train = m.p.BASE.train
FILES = ("sessions.gz", "sweeps.gz", "inks.zip")
SOURCES = (
    "research/reading_schedule/measure.py",
    "research/page_inquiries/observe.py",
    "research/evidence_geometry/emit.py",
    "research/visual_phrases/focused_replay.py",
    "research/evidence_geometry/execution.py",
)


def files(kind):
    if kind != "retained":
        raise ValueError(kind)
    return trial.PUBLIC / "frozen.json", trial.PRIVATE / "output"


def bind(kind, first, native):
    files(kind)
    assert trial.authentic(first)["admitted"]
    a = emit.closed("fresh", native)
    x = selection.verify(a["bindings"]["decision"])
    name = x["for_cost"]
    return dict(
        kind=kind,
        trial=first,
        original="852ad3c740968718a15afa575bac0a2ed7171952c70db974ada2369b6d315784",
        native=native,
        arm=name,
        method=a["bindings"]["methods"][name],
        runtime=m.code(*SOURCES),
        plan=release.PLAN,
    )


def check(kind, pin):
    path, folder = files(kind)
    assert __debug__ and sha(path) == pin
    x = read(path)
    b = x["bindings"]
    assert b == bind(kind, b["trial"], b["native"])
    assert x["files"] == {f: sha(folder / f) for f in FILES}
    return x


groups, prior, tally, run = earlier.groups, earlier.prior, earlier.tally, earlier.run


@torch.inference_mode()
def main(first, native):
    kind = "retained"
    t = perf_counter()
    path, folder = files(kind)
    assert __debug__ and not folder.exists() and not path.exists()
    train.bounds(20, True)
    m.p.BASE.numerical()
    b = bind(kind, first, native)
    _, docs = q.inputs(b["plan"])
    arm = b["arm"]
    previous = earlier.check(kind, b["original"])
    assert previous["bindings"]["native"] == native and previous["bindings"]["arm"] == arm
    pages = q.page_bytes(docs)
    meta = list(groups(docs, arm))
    assert len(meta) == 2 * len(docs) and all(m.digest(pages[x["raster"]]) == x["raster"] for x in meta)
    old = prior(native, docs, arm)
    with train.job(0.77) as owner, TemporaryDirectory(dir=folder.parent) as tmp:
        assert owner.world == 1
        stage = Path(tmp) / "record"
        stage.mkdir()
        start = train.energy(owner.gpus)
        tic = perf_counter()
        base = m.p.open_reader(arm, owner.device)
        actor = Schedule(base)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tic
        inventory = base.inventory()
        assert inventory["total"] == b["method"]["inventory"]["total"]
        print("restored", arm, kind, elapsed, flush=True)
        with ExitStack() as stack:
            frozen = {
                name: stack.enter_context(ZipFile(emit.archive("fresh", name)))
                for name in ("answers", "crops")
            }
            inks = stack.enter_context(
                ZipFile(stage / "inks.zip", "x", compression=ZIP_DEFLATED, compresslevel=1)
            )
            rows, samples, energy = run(kind, base, actor, owner, docs, pages, meta, frozen, old, inks)
        assert len(samples) * 2 == q.expected(docs) and len(rows) == len(meta)
        stats = tally(rows)
        for file, records in zip(FILES[:2], (rows, samples), strict=True):
            pin = save_rows(stage / file, records)
            assert list(load_rows(stage / file, pin)) == records
        assert b == bind(kind, first, native)
        costs = train.guard(t)
        assert costs["wall_seconds"] < 3600 and costs["allocated"] < 19 * 2**30
        report = dict(
            bindings=b,
            inventory=inventory,
            load=elapsed,
            prepared_bytes=actor.prepared_bytes,
            energy=[start, *energy],
            cost=costs,
            counts=dict(Counter(x["key"] for x in meta)),
            routes=dict(getattr(actor, "routes", {})),
            extra_host_bytes=getattr(actor, "host_bytes", 0),
            auxiliary_bytes=base.aux_bytes,
            comparisons=stats,
            sessions=len(rows),
            timed=len(samples),
            repeat=sum(v["verified"] for v in samples),
            memory={
                k: m.summary([x["memory"].get(k, 0) for x in rows])
                for k in sorted({k for x in rows for k in x["memory"]})
            },
            files={k: sha(stage / k) for k in FILES},
        )
        stage.rename(folder)
        write(path, report)
        print("terminal", kind, stats, report["repeat"], sha(path), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
