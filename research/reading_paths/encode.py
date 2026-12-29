"""The two embedding controls use the exact previously computed page vectors."""

from time import perf_counter
import sys

import numpy as np
import torch
from equisymbol.document_eye import embedding, pages
from research.reading_library import patch
from research.reading_shelf import fetch, encode, study as v
from research.document_eye.study import s
from . import study as p, roster, questions
from .study import b, c, ed

STAGE = "vectors"
FRESH = "vectors.npz"
IDENTITY = "vectors.gz"
SHARED = (
    p.R / "roster.py",
    p.R / "questions.py",
    p.R / "encode.py",
    p.path("roster"),
    p.path("questions"),
    b.R / "patch.py",
    p.S / "pages.py",
    p.S / "embedding.py",
    v.R / "study.py",
    v.R / "encode.py",
    v.R / "fetch.py",
    v.path("vectors"),
    b.path("books"),
    b.path("editions"),
    b.path("questions"),
)


def sources(question_pin):
    task = p.read("questions", question_pin)
    fixed = p.read("roster", task["roster"])
    asks = p.rows(task, questions.ASK)
    rows = p.rows(fixed, roster.HEAD)
    assert len(asks) == task["qualified"] == 72 and len(rows) == fixed["n"] == 288
    assert tuple(r["edition"] for r in asks[::8]) == ed.ALL
    assert tuple(r["edition"] for r in rows[::96]) == ed.ENGLISH[:3]
    return [r["question"] for r in asks] + [r["head"] for r in rows], [
        r["edition"] for r in asks + rows
    ]


def main(question_pin, previous_pin):
    tick, bind = p.begin(STAGE, *SHARED, gpu=True)
    previous = v.read("vectors", previous_pin)
    assert previous["books"] == p.BOOKS
    v.file(previous, encode.BOOKS + ".npz")
    v.file(previous, encode.WEB + ".npz")
    cues, editions = sources(question_pin)
    assets = fetch.verify()
    assert previous["assets"] == assets and previous["revision"] == fetch.REVISION
    energy = s.energy()
    t = perf_counter()
    model = embedding.Encoder(fetch.ROOT)
    torch.cuda.synchronize()
    ready = perf_counter()
    assert model.parameters == previous["model_parameters"]
    records = []
    arrays = {k: [] for k in ("picture", "typed")}
    for i, (text, edition) in enumerate(zip(cues, editions, strict=True)):
        raw = b"".join(pages.bitmap(g) for g in text)
        image = patch.render(raw)
        for route, value, digest in (
            ("picture", image, pages.identity(image)),
            ("typed", text, c.digest(text)),
        ):
            z, meta = model.encode(value, query=True)
            assert (
                z.dtype == np.float32
                and z.shape == (2048,)
                and abs(np.linalg.norm(z) - 1) < 2e-5
            )
            records.append(
                dict(edition=edition, kind=route, **encode.row(z, meta, i, digest))
            )
            arrays[route].append(z)
        if (i + 1) % 60 == 0:
            print("questions", i + 1, flush=True)
    wall = perf_counter() - ready
    files = {
        FRESH: p.archive(FRESH, **{k: np.stack(r) for k, r in arrays.items()}),
        IDENTITY: c.rows(p.W / IDENTITY, records),
    }
    assert records == p.rows(dict(files=files), IDENTITY)
    p.publish(
        STAGE,
        tick,
        bind,
        files=files,
        roster=question_pin,
        previous=previous_pin,
        model_parameters=model.parameters,
        observations=len(cues),
        restoration_s=ready - t,
        seconds=wall,
        timings={k: v.timing([r for r in records if r["kind"] == k]) for k in arrays},
        energy=s.measure(energy),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
