"""Measure automatic and forced reading on the earlier fixed paragraph pictures."""

from __future__ import annotations
from collections import Counter
import gc
from hashlib import sha256
import os
import sys
from time import perf_counter
from zipfile import ZipFile
import torch

from research.context_words.confirmation import emit as printing
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write, read
from research.stream_runtime import job
from research.train_stream_corpus import energy
from . import common as c, release, records
from .documents import witness

PUBLIC = c.PUBLIC / "paragraphs.json"
ROOT = c.PRIVATE / "paragraphs"
ANSWERS = ROOT / "answers.gz"
CLOCK = ROOT / "timing.gz"
IMAGES = ROOT / "marks.zip"
FILES = (ANSWERS, CLOCK, IMAGES)
SOURCES = (
    "research/one_field/paragraphs.py",
    "research/one_field/records.py",
    "research/one_field/documents.py",
    "research/emit_stream_glance.py",
    "research/context_words/confirmation/emit.py",
    "research/observe_stream_crop_learning.py",
)


def binding(compiled, signed):
    package = release.verified(compiled)
    original = printing.closed(signed)
    b = original["bindings"]
    name = printing.selection.NOMINEE
    nominee = b["methods"][name]
    assert nominee["reader"] in c.ORDER and nominee["archive"] == package["bindings"]["study"]
    return dict(
        **c.bind(c.RULE, *SOURCES),
        model=compiled,
        earlier=signed,
        printing_plan=b["plan"],
        nominee=nominee["reader"],
    )


def originals(b):
    signed = read(printing.OUT)
    calls, docs = printing.q.inputs(b["printing_plan"])
    photos = read(printing.q.LEDGER)
    rows = list(printing.work(docs, photos, printing.selection.NOMINEE))
    prev = [
        v
        for v in load_rows(printing.FOLDER / "calls.gz", signed["files"]["calls.gz"])
        if v["camera"] == printing.selection.NOMINEE
    ]
    assert len(prev) == len(rows) == len(docs) * 8 and len(calls) == 6 * len(docs)
    assert all(meta == {k: v[k] for k in meta} for v, meta in zip(prev, rows, strict=True))
    images = {p[v] for p in photos for v in printing.r.VIEWS}
    with ZipFile(printing.FOLDER / "pages.zip") as z:
        assert images == set(z.namelist()) and len(z.namelist()) == 2 * len(docs)
        pages = {key: z.read(key) for key in images}
    assert all(sha256(v).hexdigest() == k for k, v in pages.items())
    return rows, docs, pages, prev


def row(q):
    return {k: v for k, v in q.items() if k not in ("raster", "question", "camera")} | dict(
        page=q["raster"], question=q["question"]
    )


def release_cases(rows, docs):
    for r in rows:
        d = docs[r["ordinal"]]
        question = d["questions"][r["slot"]]
        assert r["id"] == d["id"] and sha256(question.encode("utf8")).hexdigest() == r["question"]
        assert r["condition"] in ("aligned", "erased")
        yield row(r), question


def run_pass(arm, net, sources, store, results, t, layouts, nominee):
    rows, docs, pages, prev = sources
    checks = 0
    matched = 0
    for i, (x, question) in enumerate(release_cases(rows, docs)):
        raw = pages[x["page"]]
        erased = x["condition"] == "erased"
        if erased and arm not in ("aligned", nominee):
            continue
        # Include the earlier nominee's erasure only for checking its original output.
        meta = layouts[x["page"]]
        out = records.predictions(net, store, meta, raw, question, intended="lines", erase=erased)
        if arm == nominee:
            checks += 1
            matched += records.old_match(records.programmed(out), prev[i]["reply"])
        results[i]["outputs"][arm] = out
        if (i + 1) % 512 == 0:
            print(
                arm,
                "paragraphs",
                i + 1,
                round(perf_counter() - t, 1),
                c.device_cost(t, 5400)["allocated"],
                flush=True,
            )
    assert checks in (0, len(rows))
    return dict(calls=sum(arm in r["outputs"] for r in results), checks=checks, matches=matched)


def repeats(net, sources, store, worker, t):
    rows, docs, pages, _ = sources
    times = []
    measures = []
    batch = []
    for step, i in printing.q.sweeps(rows):
        record = rows[i]
        assert record["clock"] and record["condition"] == "aligned"
        raw = pages[record["raster"]]
        question = docs[record["ordinal"]]["questions"][record["slot"]]
        if not batch:
            before = energy(worker.gpus)
        response, ns = records.timed(net, question, raw)
        batch.append(dict(index=i, format=record["format"], sweep=step, ns=ns, reply=response))
        if len(batch) == 128:
            measures.append(
                dict(format=record["format"], sweep=step, board=[before, energy(worker.gpus)])
            )
            assert all(v["format"] == record["format"] and v["sweep"] == step for v in batch)
            for v in batch:
                times.append(v | dict(reply=records.record(v["reply"], store)))
            batch = []
            c.device_cost(t, 5400)
    assert not batch and len(measures) == 6 and len(times) == 768
    return times, measures


def counts(cases, times, nominee):
    images = {}
    answered = Counter()
    extra = Counter()
    for r in cases:
        expected = set(c.ORDER) if r["condition"] == "aligned" else {"aligned", nominee}
        assert set(r["outputs"]) == expected
        key = r["page"]
        for name, reply in r["outputs"].items():
            arm = name + "-" + r["condition"]
            auto = reply["auto"]
            actual = (r["format"], auto["camera"], auto["logit"])
            assert images.setdefault(key, actual) == actual
            assert (auto["camera"] == "scan") == ("prescribed" in reply)
            assert records.programmed(reply)["camera"] == "lines"
            answered[arm] += int(auto["status"] == "ok")
            extra[arm] += int("prescribed" in reply)
    stats = {}
    for fmt in printing.r.VIEWS:
        predicted = [v[1] for v in images.values() if v[0] == fmt]
        stats[fmt] = dict(n=len(predicted), lines=predicted.count("lines"))
        assert len(predicted) * 8 == len(cases)
    matches = Counter()
    for (s, i), r in zip(printing.q.sweeps(cases), times, strict=True):
        assert (s, i) == (r["sweep"], r["index"]) and r["format"] == cases[i]["format"]
        a, b = r["reply"], cases[i]["outputs"]["aligned"]["auto"]
        matches["identical"] += int(a == b)
        matches["text"] += int(a["text"] == b["text"])
        matches["camera"] += int(a["camera"] == b["camera"])
        matches["physical"] += int(
            a.get("original") == b.get("original") and a.get("visual") == b.get("visual")
        )
    return dict(
        routes=stats,
        answered=dict(answered),
        additional=dict(extra),
        timed=len(times),
        matches=dict(matches),
    )


def saved(pin):
    if not pin or not __debug__ or sha(PUBLIC) != pin:
        raise ValueError("Original paragraph generation required")
    x = read(PUBLIC)
    b = x["bindings"]
    if (
        not x["complete"]
        or binding(b["model"], b["earlier"]) != b
        or x["files"] != {f.name: sha(f) for f in FILES}
    ):
        raise ValueError("Incomplete paragraph experiment")
    a, h = [list(load_rows(f, x["files"][f.name])) for f in (ANSWERS, CLOCK)]
    assert counts(a, h, b["nominee"]) == x["counts"]
    return x, a, h


def main(compiled, signed):
    os.umask(0o077)
    _, t = c.setup([PUBLIC, *FILES], cpu=False)
    printing.base.numerical()
    b = binding(compiled, signed)
    package = read(release.OUT)
    sources = originals(b)
    data = [row(r) | dict(outputs={}) for r in sources[0]]
    meters = {}
    with job(0.73) as worker:
        assert worker.world == 1
        before = energy(worker.gpus)
        with witness.Store(IMAGES, True) as store:
            for arm in c.ORDER:
                gc.collect()
                torch.cuda.empty_cache()
                begin = perf_counter()
                net = release.restore(package, arm, worker.device, capture=True)
                torch.cuda.synchronize(worker.device)
                loaded = perf_counter() - begin
                board = energy(worker.gpus)
                clock = perf_counter()
                if arm == c.ORDER[0]:
                    layouts = {k: records.route(raw, net) for k, raw in sources[2].items()}
                info = run_pass(arm, net, sources, store, data, t, layouts, b["nominee"])
                torch.cuda.synchronize(worker.device)
                meters[arm] = dict(
                    restore=loaded,
                    seconds=perf_counter() - clock,
                    board=[board, energy(worker.gpus)],
                    inventory=net.inventory(),
                    **info,
                )
                if arm == "aligned":
                    serial, panels = repeats(net, sources, store, worker, t)
                del net
        after = energy(worker.gpus)
        for file, seq in ((ANSWERS, data), (CLOCK, serial)):
            assert list(load_rows(file, save_rows(file, seq))) == seq
        summary = counts(data, serial, b["nominee"])
        write(
            PUBLIC,
            dict(
                bindings=b,
                models=meters,
                serial=panels,
                board=[before, after],
                counts=summary,
                cost=c.device_cost(t, 5400),
                files={p.name: sha(p) for p in FILES},
                complete=True,
            ),
        )
        print("terminal paragraphs", summary["routes"], sha(PUBLIC), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
