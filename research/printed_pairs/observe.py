"""Measure independent, uncached requests and retain all returned pictures before scoring."""

from collections import Counter
from pathlib import Path
from time import perf_counter, perf_counter_ns
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import os
import numpy as np
import torch
from equisymbol import printed_pairs as eyes
from research.page_inquiries import observe as previous
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, write
from . import sources as s

m = previous.m
train = previous.train
OUT = s.PUBLIC / "freeze.json"
HERE = s.HOME / "predictions"
LEDGER = "reads.jsonl.gz"
ARCHIVE = "returned.zip"
ROUTES = ("typed", "original", "point", "paired", "erased")
EARLIER = "fa34a68b920f14d2520dda386096af3c3369e38a5a432c68cd705642d4da2fd8"
PROGRAM = (
    "research/printed_pairs/observe.py",
    "equisymbol/printed_pairs.py",
    "equisymbol/printed_pairs.cpp",
    "equisymbol/page_flow.py",
    "equisymbol/visual_runs.py",
    *previous.SOURCES,
)


def bind(sources, native):
    assert native == EARLIER and __debug__
    s.verify(sources)
    b = previous.emit.closed("fresh", native)
    assert b["bindings"]["plan"] == s.PREVIOUS
    return dict(
        sources=sources, native=native, system=b["bindings"]["methods"]["bound"], code=m.code(*PROGRAM)
    )


def closed(pin):
    x = s.d.read(OUT, pin)
    b = x["bindings"]
    assert b == bind(b["sources"], b["native"])
    assert x["files"] == {k: sha(HERE / k) for k in (LEDGER, ARCHIVE)}
    return x


def tick(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    return perf_counter_ns()


@torch.inference_mode()
def request(model, mode, question, page):
    if mode not in ROUTES or ((mode == "typed") != isinstance(question, str)):
        raise ValueError("Input differs from method")
    probe = mode in ("point", "paired", "erased")
    obs = field = reply = query = a = b = measure = method = None
    fail = reason = None
    dev = model.device
    start = tick(dev)
    camera = agreement = None
    try:
        if question is None:
            fail, reason = "question", "unsupported question"
        elif probe:
            a = eyes.scan(model, question)
            b = eyes.scan(model, page)
            field = b.field
            camera = tick(dev)
            if len(a) + len(b) <= m.LIMIT:
                method = eyes.pair(model, a, b, fixed=mode == "point")
                measure = method.estimates
                obs = method.observation
                agreement = tick(dev)
                query = obs.question
                reply = method.answer(erase=mode == "erased")
            else:
                query = a.stream()
        else:
            obs = model.observe(question, page, controls=False)
            field, query = obs.field, obs.question
            if obs.head is not None:
                reply = obs.answer(model.attention)
    except ValueError as exc:
        fail = "camera"
        reason = str(exc)
    if fail is None and reply is None:
        fail, reason = "width", "recovered length exceeds the registered window"
    letters = reply.spelling() if reply is not None else None
    end = tick(dev)
    elapsed = dict(total=end - start)
    if camera is not None:
        elapsed["camera"] = camera - start
    if agreement is not None:
        elapsed.update(matching=agreement - camera, reader=end - agreement)
    rec = dict(
        length=None if query is None else len(query),
        question=None if query is None else query.fingerprint,
        error=fail,
        reason=reason,
    )
    if reply is not None:
        rec.update(
            left=reply.left,
            right=reply.right,
            score=reply.probability,
            spelling=letters.text,
            holes=list(letters.holes),
        )
    record, blobs = previous.pack(m.Output(field, reply, rec))
    qink = None
    if query is not None:
        pixels = m.run.original.serialize(query)
        qink = m.digest(pixels)
        blobs[qink] = pixels
    if a is not None and b is not None:
        bytes_seen = a.bytes() + b.bytes()
    else:
        bytes_seen = 0
    bands = None
    if measure is not None:
        # Bounds concern fixed-window occurrence, independently of correct answers.
        w = measure.widths()
        if not np.isfinite(w).all() or not (-1e-6 <= w.min() <= w.max() <= 1.00001):
            raise ArithmeticError("Invalid uncertainty width")
        bands = dict(
            n=len(w),
            sum=float(w.sum()),
            below_1e_3=int((w <= 1e-3).sum()),
            above_1e_2=int((w > 1e-2).sum()),
            maximum=float(w.max()),
            sha256=m.digest(w.tobytes()),
        )
    return dict(reply=record, query=qink, ns=elapsed, fields=bytes_seen, interval=bands), blobs


def run(model, items, questions, source, archive):
    seen = set()
    for index, item in enumerate(items):
        raw = source.read(item["source"])
        small = source.read(item["image"]) if item["image"] else None
        text = questions[item["article"]][item["slot"]]
        assert s.digest(text.encode()) == item["question"] and s.digest(raw) == item["source"]
        assert small is None or s.digest(small) == item["image"]
        records = {}
        start = index % len(ROUTES)
        for mode in ROUTES[start:] + ROUTES[:start]:
            out, blobs = request(model, mode, text if mode == "typed" else small, raw)
            for key, payload in blobs.items():
                if key not in seen:
                    assert key == s.digest(payload)
                    seen.add(key)
                    archive.writestr(key, payload)
            records[mode] = out
        if (index + 1) % 128 == 0:
            print("completed", index + 1, flush=True)
        yield item | dict(arms=records)


@torch.inference_mode()
def main(sources, native):
    start = perf_counter()
    assert not OUT.exists() and not HERE.exists() and __debug__
    os.umask(0o077)
    train.bounds(20, True)
    m.p.BASE.numerical()
    binding = bind(sources, native)
    items = list(s.cases(s.verify(sources)))
    _, docs = s.q.inputs(s.PREVIOUS)
    assert len(items) == len(docs) * 8
    questions = [x["questions"] for x in docs]
    with train.job(0.77) as worker, TemporaryDirectory(dir=s.HOME) as td:
        assert worker.world == 1
        folder = Path(td) / "release"
        folder.mkdir()
        initial = train.energy(worker.gpus)
        t = perf_counter()
        eyes.kernel()
        setup = perf_counter() - t
        t = perf_counter()
        model = m.p.open_reader("bound", worker.device)
        torch.cuda.synchronize()
        restore = perf_counter() - t
        inventory = model.inventory()
        assert inventory["total"] == binding["system"]["inventory"]["total"]
        before = train.energy(worker.gpus)
        with ZipFile(s.PAGES) as src, ZipFile(
            folder / ARCHIVE, "x", compression=ZIP_DEFLATED, compresslevel=1
        ) as archive:
            rows = list(run(model, items, questions, src, archive))
        after = train.energy(worker.gpus)
        errors = {
            k: dict(Counter(v["arms"][k]["reply"]["error"] or "returned" for v in rows)) for k in ROUTES
        }
        pin = save_rows(folder / LEDGER, rows)
        assert rows == list(load_rows(folder / LEDGER, pin))
        assert binding == bind(sources, native)
        limits = train.guard(start)
        assert limits["wall_seconds"] < 7200 and limits["allocated"] < 19 * 2**30
        report = dict(
            bindings=binding,
            inventory=inventory,
            restore=restore,
            compile_seconds=setup,
            requests=len(rows),
            calls=len(rows) * len(ROUTES),
            conditions=errors,
            files={k: sha(folder / k) for k in (LEDGER, ARCHIVE)},
            energy=[initial, before, after],
            cost=limits,
        )
        folder.rename(HERE)
        write(OUT, report)
        print("sealed", errors, sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
