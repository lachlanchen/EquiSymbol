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
from research.evidence_geometry import requests as q
from research.page_inquiries import runtime as m, observe as earlier
from time import perf_counter_ns
from equisymbol.retained_language import Library
from . import release, inputs as c, grade, emit
from research.question_change import paths as d

train = m.p.BASE.train
FILES = ("sessions.gz", "sweeps.gz", "inks.zip")
SOURCES = (
    "equisymbol/retained_language.py",
    "research/page_first/measure.py",
    "research/page_first/test_retained.py",
    "research/page_inquiries/observe.py",
    "research/visual_phrases/focused_replay.py",
    "equisymbol/line_packing.py",
)
pack, tally, traces, groups = earlier.pack, earlier.tally, earlier.traces, earlier.groups


def files(kind):
    if kind != "retained":
        raise ValueError(kind)
    return c.PUBLIC / "cached.json", c.PRIVATE / "cache"


def bind(kind, first, native):
    files(kind)
    decision = d.read(c.PUBLIC / "decision.json", first)
    assert decision["code"] == grade.code() and decision["inputs"][0] == native
    assert sha(grade.output("fresh")) == decision["fresh"]
    a = emit.closed("fresh", native)["bindings"]
    assert a["models"] == decision["release"] and a["protocol"] == c.DESIGN
    name = decision["eligible_for_replay"] or "page"
    return dict(
        kind=kind,
        trial=first,
        native=native,
        arm=name,
        diagnostic=decision["eligible_for_replay"] is None,
        method=a["methods"][name],
        runtime=m.code(*SOURCES),
        models=a["models"],
        plan=a["plan"],
    )


def check(kind, pin):
    path, folder = files(kind)
    assert __debug__ and sha(path) == pin
    x = read(path)
    b = x["bindings"]
    assert b == bind(kind, b["trial"], b["native"])
    assert x["files"] == {f: sha(folder / f) for f in FILES}
    return x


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


def request(kind, base, actor, raw, questions):
    """Ordered arrival. Charge the page to Q1, record its own component as well."""
    dev = base.device
    outputs = []
    torch.cuda.synchronize(dev)
    t = perf_counter_ns()
    page = reason = None
    try:
        page = actor.open(raw)
    except ValueError as exc:
        if str(exc) not in m.CAMERA:
            raise
        reason = str(exc)
    torch.cuda.synchronize(dev)
    opening = perf_counter_ns()
    ticks = []
    for question in questions:
        q = base.model.prepare(question)
        error = why = answer = text = None
        source = m.cut(page)
        if source is None:
            error, why = "camera", reason
        elif len(q) + len(page) > m.LIMIT:
            error, why = "width", "recovered length exceeds the registered window"
        else:
            answer = page.answer(q)
        torch.cuda.synchronize(dev)
        if answer is not None:
            text = answer.spelling()
        torch.cuda.synchronize(dev)
        ticks.append(perf_counter_ns())
        outputs.append((q, source, answer, text, error, why))
    assert len(ticks) == len(outputs) == 2
    replies = []
    for q, source, answer, text, error, why in outputs:
        reply = dict(length=len(q), question=q.working.fingerprint, error=error, reason=why)
        if text is not None:
            reply.update(
                left=answer.left,
                right=answer.right,
                score=answer.probability,
                spelling=text.text,
                holes=list(text.holes),
            )
        replies.append(m.Output(source, answer, reply))
    times = dict(
        opening=opening - t,
        query=ticks[0] - opening,
        first=ticks[0] - t,
        second=ticks[1] - ticks[0],
        total=ticks[1] - t,
    )
    return replies, times, {} if page is None else page.storage()


def run(kind, base, actor, owner, docs, pages, metas, frozen, old, inks):
    sessions = []
    samples = []
    added = set()

    def read_twice(meta):
        doc = docs[meta["ordinal"]]
        assert doc["id"] == meta["id"]
        out, times, space = request(kind, base, actor, pages[meta["raster"]], iter(doc["questions"]))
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
    book = release.verify(b["models"])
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
        base = release.restore(arm, book, owner.device)
        actor = Library(base)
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
            routes=dict(actor.routes),
            camera_routes=dict(actor.camera.routes),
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
