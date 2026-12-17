"""One release, two original image panels. Do not open any locations or answers."""

from __future__ import annotations
from contextlib import ExitStack
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile
import torch

from research.glyph_law.inputs import bounds
from research.inline_reading import sources as s, emit as signs
from research.evidence_geometry import emit as original
from research.question_change import paths as d
from research.stream_legend import sha, read
from research.train_stream_corpus import energy
from research.stream_runtime import job
from research.visual_support.train import measured
from . import release as r, course as c

FREEZE = c.PUBLIC / "freeze.json"
REPLIES = c.LOCAL / "responses"


def binding(package, earlier):
    old = signs.validate(earlier)
    rel = r.verify(package)
    base = rel["bindings"]
    short = base["initial"]
    assert old["bindings"]["models"] == sha(r.previous.OUT)
    assert old["arms"][short]["parameters"] == rel["models"]["initial"]["inventory"]["total"]
    original.history()
    return dict(
        release=package,
        previous=earlier,
        reuse=short,
        sources=signs.SOURCE,
        regular=original.STUDY,
        photos=sha(original.previous.PAGES),
        code={
            name: sha(name)
            for name in (
                "research/mark_transport/emit.py",
                "research/inline_reading/emit.py",
                "research/evidence_geometry/emit.py",
                "research/context_words/requests.py",
            )
        },
    )


def ordinary():
    _, docs = original.dev.inputs(original.STUDY)
    photos = read(original.dev.LEDGER)
    assert len(docs) == len(photos) == 385
    for i, (doc, photo) in enumerate(zip(docs, photos, strict=True)):
        assert doc["id"] == photo["id"] and len(doc["questions"]) == 2
        for view in s.rr.VIEWS:
            yield i, view, "plain", photo[view], doc["questions"]


def main(package, earlier):
    t = perf_counter()
    root = bounds(20, True)
    if FREEZE.exists() or REPLIES.exists():
        raise FileExistsError("Retain original releases")
    b = binding(package, earlier)
    bundle = read(r.OUT)
    marked = list(s.inputs(signs.SOURCE))
    standard = list(ordinary())
    panels = {"signs": {}, "regular": {}}
    with job(0.79) as worker, TemporaryDirectory(dir=c.LOCAL) as tmp, ExitStack() as stack:
        before = energy(worker.gpus)
        dest = Path(tmp) / "freeze"
        for name in panels:
            (dest / name).mkdir(parents=True)
        pages = stack.enter_context(ZipFile(s.PICS))
        prints = stack.enter_context(ZipFile(original.previous.PAGES))
        with torch.inference_mode():
            for arm in r.ARMS:
                model = r.load(arm, bundle, worker.device)
                if arm != "initial":
                    panels["signs"][arm] = signs.collect(arm, model, marked, dest / "signs", pages, t)
                panels["regular"][arm] = signs.capture(
                    arm, model, standard, dest / "regular", prints, t, 4 * len(standard)
                )
                del model
                gc.collect()
                torch.cuda.empty_cache()
        doc = dict(bindings=b, panels=panels, cost=measured(root, t, worker, before))
        dest.rename(REPLIES)
    d.save(FREEZE, doc)
    print(sha(FREEZE), flush=True)


def verify(pin):
    doc = d.read(FREEZE, pin)
    b = doc["bindings"]
    assert b == binding(b["release"], b["previous"])
    for panel, names in (("signs", r.ARMS[1:]), ("regular", r.ARMS)):
        info = doc["panels"][panel]
        assert tuple(info) == names
        for key, entry in info.items():
            assert sum(entry["queries"].values()) == {"regular": 3080, "signs": 3072}[panel]
            for name in ("cases.jsonl.gz", "answers.zip", "vocabulary.json"):
                d.check(REPLIES / panel / key / name, entry["files"][name])
    return doc


if __name__ == "__main__":
    main(*sys.argv[1:])
