"""A single warmed reader answers Q1, then sees Q2, with no cross-page cache."""

from contextlib import ExitStack
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import json
import os
import sys

import torch

from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, write, sha
from research.visual_phrases import focused_replay as traces
from research.evidence_geometry import emit, selection, requests as q, release
from . import runtime as m, trial

train = m.p.BASE.train
FILES = ("sessions.gz", "sweeps.gz", "inks.zip")
SOURCES = (
    "research/page_inquiries/observe.py",
    "research/evidence_geometry/emit.py",
    "research/visual_phrases/focused_replay.py",
    "research/evidence_geometry/execution.py",
)


def files(kind):
    if kind not in m.ARM:
        raise ValueError(kind)
    return m.PUBLIC / (kind + ".json"), m.PRIVATE / kind


def bind(kind, first, native):
    files(kind)
    trial.authentic(first)
    a = emit.closed("fresh", native)
    x = selection.verify(a["bindings"]["decision"])
    name = x["for_cost"]
    return dict(
        kind=kind,
        trial=first,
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


def groups(docs, arm):
    """Order is document, typeface, then the two questions, always in source order."""
    from itertools import groupby

    photos = read(q.LEDGER)
    for i, items in groupby(emit.work(docs, photos, arm), key=lambda rec: rec["ordinal"]):
        items = list(items)
        for v in q.r.VIEWS:
            pair = [rec for rec in items if rec["condition"] == "aligned" and rec["format"] == v]
            assert [r["slot"] for r in pair] == [0, 1]
            assert pair[0]["ordinal"] == pair[1]["ordinal"] == i
            x = [
                {k: v for k, v in rec.items() if k not in ("slot", "question", "condition", "camera")}
                for rec in pair
            ]
            assert x[0] == x[1]
            yield x[0] | dict(questions=[rec["question"] for rec in pair])


def prior(native, docs, arm):
    header, folder = emit.paths("fresh")
    assert sha(header) == native
    seq = (
        r
        for r in load_rows(folder / "calls.gz", read(header)["files"]["calls.gz"])
        if r["camera"] == arm
    )
    old = {}
    for x, meta in zip(seq, emit.work(docs, read(q.LEDGER), arm), strict=True):
        assert x == meta | {k: x[k] for k in ("reply", "ns", "physical")}
        if x["condition"] == "aligned":
            old[x["id"], x["format"], x["slot"]] = x["reply"]
    assert len(old) == 4 * len(docs)
    return old


def pack(output):
    data = {}
    rec = output.record()
    if output.source is not None:
        blob = json.dumps(
            m.run.scan(output.source), sort_keys=True, allow_nan=False, separators=(",", ":")
        ).encode()
        key = m.digest(blob)
        data[key] = blob
        rec["scan"] = key
    if output.answer is not None:
        for f in traces.SLOTS:
            blob = m.run.original.serialize(getattr(output.answer, f))
            assert m.digest(blob) == rec[f]
            data[rec[f]] = blob
    return rec, data


def tally(rows):
    outcomes = [item for x in rows for item in x["comparison"]]
    return dict(
        calls=len(outcomes),
        equivalent=sum(x["same"] for x in outcomes),
        raw=sum(all(x["pictures"].values()) for x in outcomes),
        scans=sum(x["scan"] for x in outcomes),
        fields=sum(x["fields"] for x in outcomes),
        max_score=max(x["probability"] for x in outcomes),
        max_confidence=max(x["confidence"] for x in outcomes),
    )


def run(kind, base, actor, owner, docs, pages, metas, frozen, old, inks):
    sessions = []
    samples = []
    added = set()

    def read_twice(meta):
        doc = docs[meta["ordinal"]]
        assert doc["id"] == meta["id"]
        out, times, space = m.request(kind, base, actor, pages[meta["raster"]], iter(doc["questions"]))
        assert len(out) == 2
        replies = []
        diff = []
        for j, x in enumerate(out):
            rec, data = pack(x)
            for key, blob in data.items():
                if key not in added:
                    inks.writestr(key, blob)
                    added.add(key)

            def lookup(i, category, key, here=data):
                if not key:
                    return None
                blob = here[key] if i else frozen[category].read(key)
                assert m.digest(blob) == key
                return blob

            diff.append(traces.equivalent(old[meta["id"], meta["format"], j], rec, lookup))
            replies.append(rec)
        return meta | dict(ns=times, memory=space, replies=replies, comparison=diff)

    before = train.energy(owner.gpus)
    for i, meta in enumerate(metas):
        sessions.append(read_twice(meta))
        if i % 128 == 127:
            print("sessions", kind, i + 1, flush=True)
    middle = train.energy(owner.gpus)
    for sweep, i in q.sweeps(sessions):
        row = read_twice(metas[i])
        initial = sessions[i]
        same = initial | dict(ns=row["ns"]) == row
        samples.append(
            dict(index=i, sweep=sweep, ns=row["ns"], verified=same, change=None if same else row)
        )
    after = train.energy(owner.gpus)
    return sessions, samples, [before, middle, after]


@torch.inference_mode()
def main(kind, first, native):
    t = perf_counter()
    path, folder = files(kind)
    assert __debug__ and not folder.exists() and not path.exists()
    train.bounds(20, True)
    m.p.BASE.numerical()
    b = bind(kind, first, native)
    _, docs = q.inputs(b["plan"])
    arm = b["arm"]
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
        actor = m.actor(base, kind, b["method"]["execution"])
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
        assert costs["wall_seconds"] < 7200 and costs["allocated"] < 19 * 2**30
        report = dict(
            bindings=b,
            inventory=inventory,
            load=elapsed,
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
