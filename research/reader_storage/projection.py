"""Omit a zero-consumer optical average on CPU and verify every intermediate used."""

from __future__ import annotations

from copy import copy
from hashlib import sha256
from time import perf_counter
import os
import sys
import numpy as np

from equisymbol.alphabet_attention import sequential
from equisymbol.phrase_system import System
from research.reading_time import stages
from research.stream_legend import sha, write, read
from . import pack as p

OUT = p.PUBLIC / "projection.json"
FIRST = "2724078c7f2bfafddd9a2833fbd6a488fb5cc5316b72af57fa0d600f5b6eb6f6"


def project(r):
    """On a local view, retain all optical rows and reduce only the discarded dimension."""
    if type(r) is not System or r.device.type != "cpu" or r.contraction is not sequential:
        raise TypeError("Applies only to the CPU reader which consumes point and agreement")
    assert r.values.shape == (len(r.keys), 128)
    model = copy(r)
    model.values = r.values[:, :0]
    return model


def check(pair, page, question):
    rows = []
    for model in pair:
        t = perf_counter()
        x = model.observe(question, page)
        y = x.answer(model.attention)
        elapsed = perf_counter() - t
        h = sha256()
        for a in (
            x.field.boxes,
            x.field.choices,
            x.field.confidence,
            x.head.numpy(),
            x.optics.numpy(),
            x.structure,
            x.keys,
        ):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update(repr([y.left, y.right, y.probability, y.spelling().text]).encode())
        h.update(y.evidence.framed() + y.visual.framed())
        rows.append(dict(digest=h.hexdigest(), seconds=elapsed))
    print("paired", [(round(r["seconds"], 4), r["digest"][:10]) for r in rows], flush=True)
    assert rows[0]["digest"] == rows[1]["digest"]
    return rows


def main(pin):
    t = perf_counter()
    cg = p.bounds(4, False)
    assert not OUT.exists()
    entry = read(p.START / "inventory.json")
    model = System.load(p.START / entry["model"], entry["weights_sha256"], device="cpu", capture=False)
    record = []
    for k, ((v, i), data, q) in enumerate(stages.cases()):
        if k >= 4:
            break
        record.append(
            dict(
                view=v,
                index=i,
                source=sha256(data).hexdigest(),
                calls=check((model, project(model)), data, q),
            )
        )
    assert len(record) == 4
    assert sha(p.OUT) == pin
    write(
        OUT,
        dict(
            pack=pin,
            code=sha(__file__),
            before=FIRST,
            comparisons=record,
            visible_fields_identical=True,
            cost=p.receipt(cg, t),
        ),
    )
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    main(*sys.argv[1:])
