"""Record the untouched predictions before loading a single answer address."""

from __future__ import annotations
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED
import os
import sys

import cv2
import torch
from equisymbol.article_scale import Article, RULES as METHODS
import numpy as np
from equisymbol.overlap_law import windows
from equisymbol.phrase_system import System
from research.one_field import common as c
from research.stream_exam_kit import save_rows, load_rows
from research.stream_legend import sha, read, write
from research.stream_runtime import job
from research.train_stream_corpus import energy

from . import sources as r, pages as fresh, fit
from research.overlap_reading import inputs as p, emit as legacy


OUT = r.PUBLIC / "freeze.json"
FOLDER = r.HOME / "predictions"
FILES = ("scores.zip", "answers.zip", "calls.gz")
CONDITIONS = ("question", "erased")


def binding(pin):
    summary, vector = fit.load(pin)
    tag = summary["bindings"]
    assert vector.shape == (2310,) and tag["model"] == p.MODEL and sha(p.BOUND) == p.MODEL
    return dict(
        fit=pin,
        model=tag["model"],
        inputs=tag["pages"],
        weights=summary["weights"],
        control=r.PRIOR,
        methods=list(METHODS),
        views=list(p.VIEWS),
        conditions=list(CONDITIONS),
        code=sha(__file__),
    )


def inputs(pin, *, pixels=True):
    docs, photos, images = fresh.requests(pin, pixels=pixels)
    old, tab, known = p.inputs(r.PRIOR, pixels=pixels)
    assert len(old) == 128
    docs += old
    photos += tab
    assert len(set(a["id"] for a in docs)) == len(docs) == len(photos)
    if pixels:
        images.update(known)
        assert len(images) == len(docs) * 2
    return docs, photos, images


class Archive(legacy.Archive):
    def __init__(self, answers, scores, weights):
        super().__init__(answers, scores)
        self.v = weights

    def predictions(self, measured, erased, name):
        field, gate = measured.join(self.v, erase=erased)
        scores = measured.scores[erased]
        assert sum(j - i for i, j in field.cuts) == sum(len(a) for a in scores)
        features = measured.data[erased].astype("<f4", copy=False)
        assert np.isfinite(features).all() and features.shape == (len(scores), 2310)
        values = features.tobytes() + b"".join(a.astype("<f4", copy=False).tobytes() for a in scores)
        self.binary.writestr(name, values)
        spans = {k: self.save(measured.report(field, k)) for k in METHODS}
        return dict(
            file=name,
            digest=sha256(values).hexdigest(),
            widths=[len(x) for x in scores],
            scales=list(field.log_scales),
            seams=field.shared,
            log_gates={k: v.tolist() for k, v in gate.items()},
            answers=spans,
        )


def run_page(model, doc, meta, view, pages, archive, stats, clock):
    """No scorer, boxes or target positions are supplied to either network."""
    media = meta[view]
    stamp = perf_counter()
    source = doc["passage"] if view == "glyph" else pages[media]
    item = dict(
        id=doc["id"], key=doc["key"], view=view, input=media, scan=None, failure=None, queries=[]
    )
    try:
        page = model.open(source)
        long = Article(page)
    except ValueError as e:
        if view == "glyph":
            raise
        item["failure"] = str(e)
        stats["camera_failures"] += 1
        return item
    clock["open"] += perf_counter() - stamp
    stats["pages"] += 1
    stats["marks"] += len(page)
    stats["new_measurements"] += long.ink.misses
    item["scan"] = legacy.describe(page, meta, view)
    for slot, text in enumerate(doc["questions"]):
        stamp = perf_counter()
        question = model.model.prepare(text).working.visual
        assert len(question) == meta["lengths"][slot] and question.fingerprint == meta["queries"][slot]
        row = dict(question=question.fingerprint, q=len(question), slot=slot, conditions={})
        item["queries"].append(row)
        if len(page) + len(question) <= 960:
            # The original optical reader has a posterior for short photos.
            # It is shared by all six arms in a one-window call.
            data = page.observe(question)
            for name in CONDITIONS:
                ans = data.answer(model.attention, erase=name == "erased")
                result = archive.save(ans)
                row["conditions"][name] = dict(short=True, answers={k: result for k in METHODS})
            stats["short"] += 1
        else:
            measured = long.score(question, erase=(False, True))
            clock["scores"] += perf_counter() - stamp
            stamp = perf_counter()
            for name in CONDITIONS:
                destination = f"{doc['id']}/{view}/{slot}/{name}.bin"
                row["conditions"][name] = archive.predictions(measured, name == "erased", destination)
            stats["long"] += 1
        stats["questions"] += 1
        stats["windows_per_condition"] += len(windows(len(page), len(question)))
        clock["assembly"] += perf_counter() - stamp
    return item


def collection(model, docs, photos, pages, archive, stats, times, t):
    for i, (d, m) in enumerate(zip(docs, photos, strict=True), 1):
        assert d["id"] == m["id"]
        for view in p.VIEWS:
            yield run_page(model, d, m, view, pages, archive, stats[view], times[view])
        if i % 8 == 0:
            print(i, "documents", round(perf_counter() - t, 2), flush=True)


def main(pin):
    cv2.setNumThreads(1)
    _, t = c.setup([OUT, FOLDER], cpu=False)
    b = binding(pin)
    docs, photos, pages = inputs(b["inputs"])
    info, weights = fit.load(pin)
    stats = {k: Counter() for k in p.VIEWS}
    times = {k: Counter() for k in p.VIEWS}
    ready = perf_counter() - t
    with job(0.77) as owner, torch.inference_mode(), TemporaryDirectory(dir=r.HOME) as name:
        assert owner.world == 1
        root = Path(name)
        first = energy(owner.gpus)
        start = perf_counter()
        model = System.load(p.BOUND, p.MODEL, device=owner.device, capture=False)
        torch.cuda.synchronize()
        restore = perf_counter() - start
        print("ready", len(docs), ready, restore, flush=True)
        with ZipFile(root / "answers.zip", "x") as a, ZipFile(
            root / "scores.zip", "x", ZIP_DEFLATED, compresslevel=1
        ) as s:
            archive = Archive(a, s, weights)
            result = save_rows(
                root / "calls.gz", collection(model, docs, photos, pages, archive, stats, times, t)
            )
            pictures = len(archive.seen)
            assertions = len(s.namelist())
            assert assertions == sum(2 * v["long"] for v in stats.values())
        torch.cuda.synchronize()
        last = energy(owner.gpus)
        assert sum(1 for _ in load_rows(root / "calls.gz", result)) == len(docs) * 3
        assert b == binding(pin)
        hashes = {k: sha(root / k) for k in FILES}
        observation = c.device_cost(t, 5400)
        root.rename(FOLDER)
        write(
            OUT,
            dict(
                bindings=b,
                files=hashes,
                views=stats,
                seconds=times,
                prepared=ready,
                restore=restore,
                model=model.inventory(),
                entries=info["total"],
                scale_bytes=info["bytes"],
                images=pictures,
                fields=assertions,
                before=first,
                after=last,
                cost=observation,
            ),
        )
        print("terminal", stats, sha(OUT), flush=True)


def frozen(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Supply a terminal prediction receipt")
    x = read(OUT)
    assert x["bindings"] == binding(x["bindings"]["fit"])
    assert x["files"] == {k: sha(FOLDER / k) for k in FILES}
    return x


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
