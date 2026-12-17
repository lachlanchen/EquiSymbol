"""Answer all unmarked page images before any positions are opened."""

from __future__ import annotations

from collections import Counter
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile, ZIP_DEFLATED

import torch
from radial.ilm.tokens import lexicon
from research.evidence_geometry import release
from research.emit_stream_glance import serialize
from research.glyph_law.inputs import bounds
from research.question_change.paths import save
from research.stream_exam_kit import save_rows
from research.stream_legend import sha, read
from research.stream_runtime import job
from research.train_stream_corpus import energy
from research.visual_support.train import measured
from . import sources as s

ARMS = ("bound", *release.STUDENTS)
ROUTES = ("asked", "erased")
SOURCE = "690705418c0bbd7433d3d863e37ed5048c70aa147e4b1623e870c39afdf56bd7"
FREEZE = s.PUBLIC / "freeze.json"
REPLIES = s.LOCAL / "capture"


def binding(model_pin):
    assert s.bindings() == read(s.OUT)["bindings"] and sha(s.OUT) == SOURCE
    assert sha(release.OUT) == model_pin
    return dict(
        models=model_pin,
        sources=SOURCE,
        emitter=sha(__file__),
        implementations={
            f: sha(f)
            for f in (
                "research/evidence_geometry/release.py",
                "equisymbol/geometry_system.py",
                "equisymbol/phrase_system.py",
                "equisymbol/uncertain_page.py",
                "research/visual_support/train.py",
                "research/emit_stream_glance.py",
                "radial/ilm/tokens.py",
            )
        },
    )


def work(rows):
    for r in rows:
        for face in s.rr.VIEWS:
            for label in s.MODES:
                yield r["i"], face, label, r["views"][face][label], r["questions"]


def record(quote, put):
    reading = quote.spelling()
    return dict(
        start=quote.left,
        stop=quote.right,
        probability=float(quote.probability),
        evidence=put(quote.evidence),
        working=put(quote.visual),
        spelling=reading.text,
        holes=list(reading.holes),
    )


def apply(reader, raw, questions, put):
    """Question pixels and unmarked PNG bytes are the only two inputs."""
    camera = None
    answers = []
    for text in questions:
        out = dict(question=s.h(text.encode()), answers={})
        answers.append(out)
        try:
            obs = reader.observe(text, raw)
        except (ValueError, ArithmeticError) as e:
            out["failure"] = "camera/" + type(e).__name__
            continue
        f = obs.field
        seen = dict(boxes=f.boxes.tolist(), choices=f.choices.tolist())
        if camera is None:
            camera = seen
        assert seen == camera
        if obs.head is None:
            out["failure"] = "width"
            continue
        for route in ROUTES:
            try:
                ans = obs.answer(reader.attention, erase=route == "erased")
            except (ValueError, ArithmeticError) as e:
                out["answers"][route] = dict(failure="read/" + type(e).__name__)
            else:
                out["answers"][route] = record(ans, put)
    return dict(camera=camera, queries=answers)


def collect(arm, model, rows, folder, pages, start):
    return capture(arm, model, work(rows), folder, pages, start, 24 * len(rows))


def capture(arm, model, requests, folder, pages, start, expected_count):
    names = lexicon()
    counts = Counter()
    seen = set()
    path = folder / arm
    path.mkdir()
    with ZipFile(path / "answers.zip", "x", compression=ZIP_DEFLATED, compresslevel=1) as archive:

        def put(stream):
            b = serialize(stream)
            k = s.h(b)
            if k not in seen:
                archive.writestr(k, b)
                seen.add(k)
            return k

        def items():
            for i, face, mode, key, questions in requests:
                raw = pages.read(key)
                assert s.h(raw) == key
                data = apply(model, raw, questions, put)
                for q in data["queries"]:
                    for route in ROUTES:
                        counts[q.get("failure") or q["answers"][route].get("failure") or "quoted"] += 1
                if sum(counts.values()) % 512 == 0:
                    print(arm, sum(counts.values()), round(perf_counter() - start, 2), flush=True)
                yield dict(i=i, face=face, mode=mode, page=key, **data)

        save_rows(path / "cases.jsonl.gz", items())
    assert sum(counts.values()) == expected_count
    save(path / "vocabulary.json", [names.known(g) for g in model.register])
    return dict(
        queries=counts,
        pictures=len(seen),
        parameters=model.inventory()["total"],
        files={key: sha(path / key) for key in ("vocabulary.json", "cases.jsonl.gz", "answers.zip")},
    )


def main(pin):
    start = perf_counter()
    root = bounds(20, True)
    if FREEZE.exists() or REPLIES.exists():
        raise FileExistsError("Retain all four original readers")
    auth = binding(pin)
    release_book = release.verify(pin)
    rows = list(s.inputs(SOURCE))
    assert len(rows) == sum(read(s.OUT)["by_language"].values())
    info = {}
    with job(0.78) as worker, TemporaryDirectory(dir=s.LOCAL) as tmp, ZipFile(s.PICS) as pages:
        folder = Path(tmp) / "capture"
        folder.mkdir()
        begin = energy(worker.gpus)
        with torch.inference_mode():
            for arm in ARMS:
                reader = release.restore(arm, release_book, worker.device, capture=False)
                info[arm] = collect(arm, reader, rows, folder, pages, start)
                del reader
                gc.collect()
                torch.cuda.empty_cache()
        detail = dict(bindings=auth, arms=info, cost=measured(root, start, worker, begin))
        folder.rename(REPLIES)
    save(FREEZE, detail)
    print(sha(FREEZE), flush=True)


def validate(pin):
    if sha(FREEZE) != pin:
        raise ValueError("Supply external joint receipt")
    doc = read(FREEZE)
    assert doc["bindings"] == binding(doc["bindings"]["models"]) and tuple(doc["arms"]) == ARMS
    for arm, meta in doc["arms"].items():
        for key in ("vocabulary.json", "cases.jsonl.gz", "answers.zip"):
            assert sha(REPLIES / arm / key) == meta["files"][key]
    return doc


if __name__ == "__main__":
    main(sys.argv[1])
