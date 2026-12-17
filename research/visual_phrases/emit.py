"""Compare both phrase readers on the original two prints, with the original clock."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import gc
import sys

import torch

from research.visual_reading import emit as base
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from research.context_words import requests as q
from research.context_words.confirmation import emit as prior
from research.reading_confirmation.emit import one
from . import prepare as p, release

OUT = p.PUBLIC / "freeze.json"
FOLDER = p.PRIVATE / "readings"
FILES = tuple(k for k in base.FILES if k != "pages.zip")
PAGES = prior.FOLDER / "pages.zip"


def binding(models, reference):
    book = release.verify(models)
    old = prior.closed(reference)
    assert old["bindings"]["plan"] == p.REQUESTS == sha(q.OUT)
    assert "interaction" in old["models"]
    return dict(
        inputs=[models, reference],
        plan=p.REQUESTS,
        decision=old["bindings"]["decision"],
        protocol=p.PROTOCOL,
        reference=reference,
        models=models,
        manifests={k: v["manifest"] for k, v in book["models"].items()},
        pages=old["files"]["pages.zip"],
        code={"research/visual_phrases/emit.py": sha(__file__)},
    )


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require an external signature for both releases")
    x = read(OUT)
    b = x["bindings"]
    assert binding(*b["inputs"]) == b
    assert x["files"] == {f: sha(FOLDER / f) for f in FILES}
    assert tuple(x["models"]) == release.ARMS
    for k, m in x["models"].items():
        assert m["inventory"]["total"] == read(release.OUT)["models"][k]["inventory"]["total"]
    return x


def distribution(lengths, mode):
    v = [(n, g) for c, n, g in lengths if c == mode]
    return dict(
        requests=len(v),
        glyphs=sum(n for n, _ in v),
        groups=sum(g for _, g in v),
        extended=sum(g > 512 for _, g in v),
        longest=max((g for _, g in v), default=0),
    )


def answers(arm, book, docs, photos, files, owner, t):
    gc.collect()
    device = owner.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tic = perf_counter()
    model = release.restore(arm, book, device, capture=True)
    inventory = model.inventory()
    register = base.hash_cells(model.register)
    aux = model.aux_bytes
    torch.cuda.synchronize(device)
    seconds = perf_counter() - tic
    assert inventory["total"] == book["models"][arm]["inventory"]["total"]
    print("ready", arm, seconds, flush=True)
    rows = []
    checks = {}
    method = "runs"
    lengths = []

    def run(meta):
        return one(method, model, meta, docs, files, checks, device)

    before = base.train.energy(owner.gpus)
    for no, meta in enumerate(prior.work(docs, photos, arm), 1):
        model.attention.last_layout = None
        rows.append(run(meta))
        if model.attention.last_layout is not None:
            n, groups = model.attention.last_layout
            lengths.append((meta["condition"], n, groups))
        else:
            assert rows[-1]["reply"]["error"]
        if no % 256 == 0:
            print(arm, no, round(perf_counter() - t, 2), flush=True)
    aligned = []
    for step, i in q.sweeps(rows):
        src = rows[i]
        meta = {k: v for k, v in src.items() if k not in ("ns", "physical", "reply")}
        # Time from bytes on every invocation. Only the receipts are reused.
        item = run(meta)
        ok = item["reply"] == src["reply"]
        aligned.append(
            dict(
                sweep=step,
                camera=arm,
                index=i,
                verified=ok,
                ns=item["ns"],
                physical=item["physical"],
                difference=None if ok else item["reply"],
            )
        )
    end = base.train.energy(owner.gpus)
    costs = base.train.guard(t)
    assert len(rows) == 8 * len(docs) and len(aligned) == 768
    runinfo = dict(
        lengths={k: distribution(lengths, k) for k in base.large.ASK},
        energy=[before, end],
        calls=len(rows),
        timed=len(aligned),
        inventory=inventory,
        register=register,
        load=seconds,
        peak=costs["allocated"],
        reserved=costs["reserved"],
        auxiliary_bytes=aux,
        errors=dict(Counter(x["reply"]["error"] or "returned" for x in rows)),
    )
    return rows, aligned, runinfo


@torch.inference_mode()
def main(models, reference):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if OUT.exists() or FOLDER.exists():
        raise FileExistsError("Keep original predictions")
    b = binding(models, reference)
    book = read(release.OUT)
    _, docs = q.inputs(p.REQUESTS)
    photos = read(q.LEDGER)
    assert len(docs) == len(photos) == 385 and sha(PAGES) == b["pages"]
    with base.train.job(0.78) as owner, TemporaryDirectory(dir=p.PRIVATE) as tmp:
        assert owner.world == 1
        start = base.train.energy(owner.gpus)
        root = Path(tmp) / "uncut"
        root.mkdir()
        raw, clock, reports = [], [], {}
        with ExitStack() as stack:

            def new(name):
                return stack.enter_context(
                    ZipFile(root / (name + ".zip"), "x", compression=ZIP_DEFLATED)
                )

            files = (stack.enter_context(ZipFile(PAGES)), new("crops"), new("answers"), set(), set())
            for arm in release.ARMS:
                rows, times, info = answers(arm, book, docs, photos, files, owner, t)
                raw.extend(rows)
                clock.extend(times)
                reports[arm] = info
        x, y = reports.values()
        assert x["register"] == y["register"] and x["lengths"] == y["lengths"]
        for k, values in [("calls.gz", raw), ("clock.gz", clock)]:
            h = save_rows(root / k, values)
            assert values == list(load_rows(root / k, h))
        assert b == binding(models, reference)
        files = {f: sha(root / f) for f in FILES}
        costs = base.train.guard(t)
        assert costs["wall_seconds"] < 7200 and costs["allocated"] <= 19 * 2**30
        root.rename(FOLDER)
        write(OUT, dict(bindings=b, before=start, models=reports, files=files, cost=costs))
        print("replies", len(raw), len(clock), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
