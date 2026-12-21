"""Use the installed writer twice for each photograph, before reading any score key."""

from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED, ZipInfo
import sys

import torch
import cv2

from equisymbol import answer_ink as ink, short_answer as cut
from research.print_transfer import read as tx
from .train import c, HERE, SOURCE, REPORT, WEIGHTS

DEST = c.HOME / "visible-answer" / "replies"
EMIT = HERE / "answers.json"
METHODS = ("visual", "position")
GROUPS = ("en", "zh", "science")


def reserve(items, options, exclude):
    pool = []
    counts = Counter()
    for row, view in zip(items, options, strict=True):
        assert (row["id"], row["frame"], row["view"]) == (
            view["id"],
            view["frame"],
            view["view"],
        )
        if row["split"] != "test":
            continue
        g = row["group"]
        assert g in GROUPS
        counts[g] += 1
        if counts[g] <= 2 * 144:
            continue
        assert row["id"] not in exclude
        pool.append((row, view))
    assert counts == dict.fromkeys(GROUPS, 512)
    assert len(pool) == 672 and len({r["id"] for r, v in pool}) == 336
    for j in range(0, len(pool), 2):
        x, y = pool[j][0], pool[j + 1][0]
        assert x["id"] == y["id"] and x["group"] == y["group"]
        assert (x["view"], y["view"]) == ("plain", "second")
    return pool


def panel(issue, first):
    prev = c.read(tx.EMIT, first)
    assert prev["source"] == issue
    c.verify(prev["bindings"])
    record = c.read(tx.learn.ASSIGNMENT, issue)
    c.verify(record["bindings"])
    assert prev["camera"] == record["camera"]
    assert prev["panels"] == record["panel"]
    pages, pictures = tx.frames.verified("held", record["camera"])
    plans = list(c.consume(tx.learn.CHOICES, record["choices"]))
    previous = tx.sampled(pages, plans)
    assert len(previous) == 768
    history = c.consume(tx.OUT / "answers.jsonl.gz", prev["files"]["answers.jsonl.gz"])
    for row, (old, _) in zip(history, previous, strict=True):
        assert all(old[f] == row[f] for f in ("id", "frame", "view", "group"))
    rows = reserve(pages, plans, {r["id"] for r, _ in previous})
    return prev, rows, pictures


def readers(fit):
    report = c.read(REPORT, fit)
    c.verify(report["bindings"])
    root = c.read(WEIGHTS / "fit.json", report["fit"])
    assert report["files"] == root["files"]
    return {
        name: ink.Reader.load(
            WEIGHTS, position_only=name == "position", expected=report["fit"]
        )
        for name in METHODS
    }


def picked(z, models, prev, used):
    data = z.read(prev["packet"] + ".eqg")
    assert c.digest(data) == prev["packet"]
    a = cut.Carrier.receive(cut.lexicon(), data)
    assert a.ink.fingerprint == prev["record"]["visible"]
    replies = {}
    for name, m in models.items():
        then = perf_counter()
        meta, shorter = cut.quote(m, a)
        seconds = perf_counter() - then
        h = c.digest(shorter.payload)
        if h not in used:
            obj = ZipInfo(h + ".eqg")
            obj.compress_type = ZIP_DEFLATED
            z.writestr(obj, shorter.payload)
            used.add(h)
        replies[name] = dict(
            **meta, packet=h, fingerprint=shorter.ink.fingerprint, seconds=seconds
        )
    return replies


def emit(fit, first, issue):
    base = tx.start("visible-answer", budget=20)
    if DEST.exists() or EMIT.exists():
        raise FileExistsError(DEST)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    prev, items, pictures = panel(issue, first)
    bindings = c.pins(
        [
            SOURCE / "write.py",
            SOURCE / "score.py",
            "equisymbol/short_answer.py",
            tx.EMIT,
            tx.learn.ASSIGNMENT,
            REPORT,
            "research/print_transfer/read.py",
        ]
    )
    projections = c.digest(
        c.orjson.dumps([(q["id"], q["frame"], p["selected"]) for q, p in items])
    )
    then = perf_counter()
    models = readers(fit)
    index_seconds = perf_counter() - then
    DEST.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    used = set()
    with TemporaryDirectory(dir=DEST.parent) as tmp:
        root = Path(tmp) / "replies"
        root.mkdir()
        t0 = perf_counter()
        with tx.api.open_reader(
            device="0", model="page", replay=True, print_mode="choice"
        ) as choice:
            devices = {
                "photo": tx.api.Reader(
                    choice.model, camera=tx.lens.camera("photo", choice.camera.eye)
                ),
                "choice": choice,
            }
            about = choice.model.about
            assert tx.same(about) == prev["about"]
            start = tx.device.tick()
            with ZipFile(pictures) as photos, ZipFile(root / "glyphs.zip", "x") as z:
                for i, (item, plan) in enumerate(items):
                    raw, _ = tx.frames.recover(photos, item)
                    written = {}
                    for name in tx.order(i):
                        turn = tx.produce(devices[name], name, item, plan, raw, z, used)
                        turn["selected_ink"] = picked(z, models, turn, used)
                        written[name] = turn
                    rows.append(
                        {k: item[k] for k in ("id", "frame", "view", "group")}
                        | dict(order=tx.order(i), turns=written)
                    )
                    if (i + 1) % 16 == 0:
                        print(i + 1, round(tx.device.tick() - start, 2), flush=True)
            elapsed = tx.device.tick() - start
            peak = torch.cuda.max_memory_allocated()
            if peak > 19 << 30:
                raise MemoryError("Graphics budget")
        files = {
            "answers.jsonl.gz": c.rows(root / "answers.jsonl.gz", rows),
            "glyphs.zip": c.sha(root / "glyphs.zip"),
        }
        assert list(
            c.consume(root / "answers.jsonl.gz", files["answers.jsonl.gz"])
        ) == tx.same(rows)
        c.verify(bindings)
        root.rename(DEST)
    print(
        c.save(
            EMIT,
            dict(
                bindings=bindings,
                training=fit,
                previous=first,
                issue=issue,
                projection=projections,
                panels=prev["panels"],
                camera=prev["camera"],
                files=files,
                questions=len(rows) // 2,
                calls=2 * len(rows),
                peak=peak,
                answer_load_s=index_seconds,
                load_s=start - t0,
                elapsed_s=elapsed,
                about=about,
                cost=c.cost(base),
            ),
        )
    )


if __name__ == "__main__":
    emit(*sys.argv[1:])
