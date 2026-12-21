"""Collect all six responses before opening any target. One request at a time."""

from __future__ import annotations
from contextlib import ExitStack
from collections import Counter
from time import perf_counter
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import gc
import sys

import torch
from equisymbol import interval_reader as access
from research.stream_runtime import job
from research.stream_exam_kit import load_rows, save_rows
from research.evidence_geometry import emit as old, release, requests as q
from research.follow_ink import machine
from . import study as s
from .study import c

RESULT = q.r.PUBLIC / "result.json"
FOLDER = s.W / "responses"
PAGES = old.archive("fresh", "pages")
ASSETS = ("calls.gz", "clock.gz", "answers.zip", "crops.zip")


def sources():
    plan = c.read(RESULT, s.PINS[str(RESULT)])
    spec = c.read(release.OUT, plan["release"])
    head = release.header("deep")
    c.check(head, spec["models"]["deep"]["manifest"])
    photo = c.read(old.paths("fresh")[0], plan["native"])
    assert photo["bindings"]["plan"] == release.PLAN
    c.check(PAGES, photo["files"]["pages.zip"])
    _, docs = q.inputs(release.PLAN)
    assert len(docs) == 357
    photos = c.read(q.LEDGER, c.read(q.OUT, release.PLAN)["pages"])
    return spec, docs, photos, photo["files"]["pages.zip"]


def engine(mode, fit, book, device, *, capture=True):
    if mode == "deep":
        return release.restore(mode, book, device=device, capture=capture)
    name, law = access.LAWS[mode]
    files = fit["files"]
    weights = (s.W / (name + ".safetensors"), files[name]["sha256"]) if name else None
    return access.load(
        (release.header("deep"), book["models"]["deep"]["manifest"]),
        weights,
        s.STOCK / "embedding.npy",
        law=law,
        device=device,
        capture=capture,
    )


def binding(book):
    paths = list(book["bindings"]["code"])
    assert all(not Path(x).is_absolute() for x in paths)
    c.verify(book["bindings"]["code"])
    return s.bind(
        s.R / "emit.py",
        s.P / "interval_reader.py",
        s.P / "interval_numerics.py",
        "research/stream_exam_kit.py",
        "research/reading_confirmation/emit.py",
        "research/visual_uncertainty/emit.py",
        "research/visual_reading/emit.py",
        "research/evidence_geometry/emit.py",
        "research/evidence_geometry/release.py",
        "research/evidence_geometry/reserve.py",
        "research/evidence_geometry/requests.py",
        old.paths("fresh")[0],
        release.header("deep"),
        *paths,
    )


def sweep(name, owner, book, fit, docs, photos, z):
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t = perf_counter()
    before = machine.sample(0)
    model = engine(name, fit, book, owner.device)
    register = old.base.hash_cells(model.register)
    torch.cuda.synchronize()
    start = perf_counter()
    params = model.inventory()
    head = book["models"]["deep"]["inventory"]
    for k, w in head["groups"].items():
        if k != "reader":
            assert params["groups"][k] == w
    if name == "deep":
        assert params["total"] == head["total"]
    else:
        assert params["groups"]["reader"] == fit["fixed"] + (
            0 if name == "prior" else fit["trainable_per_law"]
        )
    assert len(model.attention.buffers) >= 1
    print("ready", name, params["total"], round(start - t, 3), flush=True)
    checks = {}
    calls = []
    log = []
    run_length = []
    meta = list(old.work(docs, photos, name))

    def ask(info):
        model.attention.last_layout = None
        row = old.one("runs", model, info, docs, z, checks, owner.device)
        if model.attention.last_layout is None:
            assert row["reply"]["error"]
        return row

    for i, record in enumerate(meta, 1):
        row = ask(record)
        calls.append(row)
        if model.attention.last_layout is not None:
            glyphs, runs = model.attention.last_layout
            run_length.append((record["condition"], glyphs, runs))
        if i % 512 == 0:
            print(name, i, round(perf_counter() - start, 3), flush=True)
    for sweep, j in q.sweeps(calls):
        r = ask(meta[j])
        equal = r["reply"] == calls[j]["reply"]
        log.append(
            dict(
                sweep=sweep,
                camera=name,
                index=j,
                verified=equal,
                ns=r["ns"],
                physical=r["physical"],
                difference=None if equal else r["reply"],
            )
        )
    assert len(calls) == 8 * len(docs) and len(log) == q.expected(docs)
    torch.cuda.synchronize()
    end = machine.sample(0)
    ledger = dict(
        calls=len(calls),
        timed=len(log),
        changed=sum(not r["verified"] for r in log),
        register=register,
        inventory=params,
        load_s=start - t,
        sweep_s=perf_counter() - start,
        lengths={
            k: old.previous.distribution(run_length, k) for k in old.base.large.ASK
        },
        counts=dict(Counter(row["reply"]["error"] or "returned" for row in calls)),
        gpu=owner.usage(),
        board=[before, end],
        joules=machine.consumed(before, end),
    )
    print(
        "end",
        name,
        ledger["changed"],
        ledger["counts"],
        round(ledger["sweep_s"], 3),
        flush=True,
    )
    return calls, log, ledger


@torch.inference_mode()
def main(fitted):
    access.strict.prepare()
    t = s.start("emit")
    if FOLDER.exists():
        raise FileExistsError(FOLDER)
    fit, b = s.read("fit", fitted)
    assert fit["complete"] and not fit["reset"] and fit["repeatable"]
    assert set(fit["files"]) == {"conserve", "flat"}
    old.base.numerical()
    book, docs, photos, pages = sources()
    b.update(binding(book))
    arms = {}
    with TemporaryDirectory(dir=s.W) as td:
        tmp = Path(td) / "outputs"
        tmp.mkdir()
        raw, clock = [], []
        with job(0.94) as owner, ExitStack() as stack:
            assert owner.gpus == (0,)

            def arch(file):
                return stack.enter_context(
                    ZipFile(tmp / file, "x", compression=ZIP_DEFLATED)
                )

            z = (
                stack.enter_context(ZipFile(PAGES)),
                arch("crops.zip"),
                arch("answers.zip"),
                set(),
                set(),
            )
            for name in s.ARMS:
                rows, bench, meta = sweep(name, owner, book, fit, docs, photos, z)
                raw.extend(rows)
                clock.extend(bench)
                arms[name] = meta
        for file, ledger in (("calls.gz", raw), ("clock.gz", clock)):
            pin = save_rows(tmp / file, ledger)
            assert list(load_rows(tmp / file, pin)) == ledger
        assert len({v["register"] for v in arms.values()}) == 1
        assert all(v["lengths"] == arms["conserve"]["lengths"] for v in arms.values())
        stamps = {k: c.sha(tmp / k) for k in ASSETS}
        c.check(PAGES, pages)
        c.verify(b)
        tmp.rename(FOLDER)
    s.save(
        "emit",
        t,
        b,
        arms=arms,
        pages=pages,
        files=stamps,
        articles=len(docs),
        calls=len(raw),
        clock=len(clock),
        complete=True,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
