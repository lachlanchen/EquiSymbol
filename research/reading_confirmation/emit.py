"""Freeze unassisted answers to both questions in each independent print."""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_STORED, ZIP_DEFLATED
import gc
import sys

import torch

from research.visual_reading import emit as base
from research.visual_uncertainty import emit as runs
from research.stream_exam_kit import load_rows, save_rows
from research.stream_legend import read, sha, write
from . import reserve as r, requests as q, selection

OUT = r.PUBLIC / "freeze.json"
FOLDER = r.PRIVATE / "uncut"
CODE = sorted({*base.CODE, *runs.CODE, __file__, selection.__file__, r.__file__, q.__file__})


def bind(plan, decision):
    if not __debug__ or sha(q.OUT) != plan or sha(selection.OUT) != decision:
        raise ValueError("Supply the print and candidate receipts")
    chosen = selection.verified(decision)
    assert chosen["plan"] == plan
    return dict(
        plan=plan,
        decision=decision,
        methods=chosen["methods"],
        code={str(Path(p).resolve().relative_to(Path.cwd())): sha(p) for p in CODE},
    )


def closed(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Original completion required")
    x = read(OUT)
    b = x["bindings"]
    assert bind(b["plan"], b["decision"]) == b
    assert list(x["models"]) == list(b["methods"]) and x["files"] == {
        k: sha(FOLDER / k) for k in base.FILES
    }
    return x


def work(docs, photos, arm):
    counts = Counter()
    for j, (doc, photo) in enumerate(zip(docs, photos, strict=True)):
        assert doc["id"] == photo["id"]
        k = doc["key"]
        timed = counts[k] < q.TAKE
        counts[k] += 1
        for slot, v, condition in product((0, 1), r.VIEWS, base.large.ASK):
            yield dict(
                id=doc["id"],
                key=k,
                ordinal=j,
                slot=slot,
                condition=condition,
                camera=arm,
                format=v,
                clock=timed and condition == "aligned",
                raster=photo[v],
                question=sha256(doc["questions"][slot].encode("utf8")).hexdigest(),
            )
    assert all(r.MIN <= counts[k] <= r.KEEP for k in r.NAMES)


def one(method, model, meta, docs, files, checks, device):
    if method == "runs":
        x = runs.one(model, meta | dict(camera="runs"), docs, files, checks, device)
        return x | dict(camera=meta["camera"])
    if method != "ordinary":
        raise ValueError(method)
    return base.collect(model, device, meta, docs[meta["ordinal"]], None, files, checks, False)


def answers(arm, spec, docs, photos, files, owner, t):
    gc.collect()
    device = owner.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    tic = perf_counter()
    model, inventory, register, aux = selection.restore(spec, device)
    torch.cuda.synchronize(device)
    seconds = perf_counter() - tic
    assert inventory["total"] == spec["parameters"]
    print("ready", arm, seconds, flush=True)
    rows = []
    checks = {}
    method = spec["inference"]

    def run(meta):
        return one(method, model, meta, docs, files, checks, device)

    before = base.train.energy(owner.gpus)
    for no, meta in enumerate(work(docs, photos, arm), 1):
        rows.append(run(meta))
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
def main(plan, decision):
    t = perf_counter()
    base.train.bounds(20, True)
    base.numerical()
    if OUT.exists() or FOLDER.exists():
        raise FileExistsError("Keep original predictions")
    b = bind(plan, decision)
    calls, docs = q.inputs(plan)
    pictures = q.page_bytes(docs)
    photos = read(q.LEDGER)
    assert set(pictures) == {x["raster"] for x in calls if x["raster"]}
    with base.train.job(0.78) as owner, TemporaryDirectory(dir=r.PRIVATE) as tmp:
        assert owner.world == 1
        start = base.train.energy(owner.gpus)
        root = Path(tmp) / "uncut"
        root.mkdir()
        with ZipFile(root / "pages.zip", "x", compression=ZIP_STORED) as pages:
            for k, data in pictures.items():
                pages.writestr(k, data)
        assert len(pictures) == len(docs) * 2
        del pictures
        raw, clock, models = [], [], {}
        with ExitStack() as stack:

            def archive(name):
                return stack.enter_context(
                    ZipFile(
                        root / (name + ".zip"), "r" if name == "pages" else "x", compression=ZIP_DEFLATED
                    )
                )

            files = (archive("pages"), archive("crops"), archive("answers"), set(), set())
            for arm, spec in b["methods"].items():
                rows, times, info = answers(arm, spec, docs, photos, files, owner, t)
                raw.extend(rows)
                clock.extend(times)
                models[arm] = info
        for k, values in [("calls.gz", raw), ("clock.gz", clock)]:
            h = save_rows(root / k, values)
            assert values == list(load_rows(root / k, h))
        assert b == bind(plan, decision)
        files = {f: sha(root / f) for f in base.FILES}
        costs = base.train.guard(t)
        assert costs["wall_seconds"] < 7200 and costs["allocated"] <= 19 * 2**30
        root.rename(FOLDER)
        write(OUT, dict(bindings=b, before=start, models=models, files=files, cost=costs))
        print("replies", len(raw), len(clock), sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
