"""Secondary execution of a trained phrase model on the original untouched input bytes."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch

from equisymbol.focused import Focus
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import read, sha, write
from research.context_words import requests as q

from . import prepare as p, focus, emit, release

OUT = p.PUBLIC / "focused-freeze.json"
FOLDER = p.PRIVATE / "focused-readings"
ARM = "bound"
base = emit.base


def binding(trial, result):
    admission = focus.verified(trial)
    if not admission["decision"]["admitted"]:
        raise ValueError("Training comparison failed")
    # Authenticate the earlier decision without opening the grades.
    if sha(p.PUBLIC / "result.json") != result:
        raise ValueError("Finish the earlier comparison first")
    a = admission["bindings"]
    original = sha(emit.OUT)
    b = emit.closed(original)["bindings"]
    assert a["models"] == b["models"] and a["manifest"] == b["manifests"][ARM]
    assert b["plan"] == p.REQUESTS and sha(emit.PAGES) == b["pages"]
    return dict(
        inputs=[trial, result],
        code=sha(__file__),
        model=a,
        original=original,
        pages=b["pages"],
        plan=b["plan"],
    )


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require external freeze")
    x = read(OUT)
    b = x["bindings"]
    assert b == binding(*b["inputs"])
    assert x["files"] == {f: sha(FOLDER / f) for f in emit.FILES}
    assert list(x["models"]) == [ARM]
    return x


def gather(reader, docs, photos, archives, device, start):
    scans = {}

    def call(meta):
        return emit.one("runs", reader, meta, docs, archives, scans, device)

    rows = []
    for meta in emit.prior.work(docs, photos, ARM):
        rows.append(call(meta))
        if len(rows) % 512 == 0:
            print("finished", len(rows), round(perf_counter() - start, 3), flush=True)
    times = []
    for step, index in q.sweeps(rows):
        x = rows[index]
        y = call({k: v for k, v in x.items() if k not in ("ns", "physical", "reply")})
        match = x["reply"] == y["reply"]
        times.append(
            dict(
                camera=ARM,
                sweep=step,
                index=index,
                physical=y["physical"],
                ns=y["ns"],
                verified=match,
                difference=None if match else y["reply"],
            )
        )
    assert len(rows) == 3080 and len(times) == 768
    return rows, times


@torch.inference_mode()
def main(trial, result):
    start = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if FOLDER.exists() or OUT.exists() or not __debug__:
        raise ValueError("Retain the first execution")
    b = binding(trial, result)
    _, docs = q.inputs(p.REQUESTS)
    photos = read(q.LEDGER)
    assert len(docs) == len(photos) == 385
    with base.train.job(0.78) as owner, TemporaryDirectory(dir=p.PRIVATE) as tmp:
        assert owner.world == 1
        origin = base.train.energy(owner.gpus)
        device = owner.device
        torch.cuda.reset_peak_memory_stats(device)
        t = perf_counter()
        # The measured pair shares the captured reference and its fallback buffers.
        engine = Focus(release.restore(ARM, read(release.OUT), device, capture=True))
        torch.cuda.synchronize(device)
        elapsed = perf_counter() - t
        inventory = engine.inventory()
        register = base.hash_cells(engine.register)
        assert inventory == read(focus.OUT)["reading"]
        print("ready", elapsed, flush=True)
        root = Path(tmp) / "replies"
        root.mkdir()
        with ZipFile(emit.PAGES) as pages, ZipFile(
            root / "crops.zip", "x", compression=ZIP_DEFLATED
        ) as crops, ZipFile(root / "answers.zip", "x", compression=ZIP_DEFLATED) as answers:
            energy = base.train.energy(owner.gpus)
            rows, times = gather(
                engine, docs, photos, (pages, crops, answers, set(), set()), device, start
            )
            finish = base.train.energy(owner.gpus)
        info = dict(
            inventory=inventory,
            register=register,
            energy=[energy, finish],
            calls=len(rows),
            timed=len(times),
            pinned_bytes=engine.host_bytes,
            routes=dict(engine.routes),
            load=elapsed,
            statuses=dict(Counter(x["reply"]["error"] or "returned" for x in rows)),
        )
        for name, values in (("calls.gz", rows), ("clock.gz", times)):
            h = save_rows(root / name, values)
            assert list(load_rows(root / name, h)) == values
        assert binding(trial, result) == b
        files = {f: sha(root / f) for f in emit.FILES}
        cost = base.train.guard(start)
        assert cost["wall_seconds"] < 5400 and cost["allocated"] < 20 * 2**30 and cost["swap"] == 0
        root.rename(FOLDER)
        write(OUT, dict(bindings=b, before=origin, models={ARM: info}, files=files, cost=cost))
    print("complete", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
