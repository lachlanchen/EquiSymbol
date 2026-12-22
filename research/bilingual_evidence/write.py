"""One visual response per photograph and printed question. Keep both visual edge laws."""

import sys
from time import perf_counter_ns as now
from zipfile import ZipFile

import numpy as np
from equisymbol.visual_dialogue import (
    answer_region as r,
    ink,
    print_location as m,
    regional_evidence as region,
)
from research.answer_region import emit as first, writer, study as old
from research.ink_prediction import study as learn
from research.printed_address import study as edge
from research.visual_dialogue import responses
from . import frame, source, edition, study as s
from .study import c

PATH = s.W / "write"
FIT = "61e663557263f01950c0d0a68a07534ed674031e74202c7b8e6b3dc26f8a9f0f"
LIMIT = 32


def restore(pin):
    if pin != FIT:
        raise ValueError("Only the terminal visual heads")
    trained = edge.read("fit", pin)
    assert trained["ink"] == edge.INK
    weights = {}
    for k in m.RULES:
        val = trained["models"][k]
        if (
            val["updates"] != 14 * ((trained["rows"] + 31) // 32)
            or len(val["epochs"]) != 14
        ):
            raise ValueError("Need final fit")
        weights[k] = m.load(c.check(edge.weight(k), val["weights"]))
    return weights


def bind(method):
    return frame.bind(
        method,
        s.R / "write.py",
        c.M / "answer_region.py",
        c.M / "regional_evidence.py",
        c.M / "ink_writer.py",
        c.M / "reading_field.py",
        c.M / "print_location.py",
        c.M / "prompt.py",
        old.R / "emit.py",
        old.R / "study.py",
        old.R / "writer.py",
        *old.NET,
        learn.path("fit-ink"),
        learn.R / "study.py",
        c.R / "responses.py",
        edge.R / "study.py",
        edge.path("fit"),
        *(edge.weight(k) for k in m.RULES),
    )


def observe(reader, heads, row, photo, z, seen):
    begin = now()
    prompt = source.ask(row["question"])
    assert ink.visual_hash(prompt.picture()) == row["print"]
    page = frame.Prints(photo)
    req = r.request(reader.proc, page.page, prompt)
    assert len(req.planes) == 2
    a = now()
    reply, obs, grid = r.scan(reader.net, req, limit=LIMIT)
    b = now()
    prepared = region.prepare(obs, grid)
    raw = {}
    arms = {}
    for key, model in heads.items():
        x = m.raw(model, prepared, grid)
        out = m.locate(x, grid, page.page.size)
        raw[key] = x.astype("<f4").tobytes().hex()
        arms[key] = page.take(out.box)
    done = now()
    answer = responses.archive(z, seen, reply)
    return dict(
        **frame.record(row),
        view=page.page.size,
        grid=grid,
        print=row["print"],
        input=first.camera(req),
        first=c.digest(obs.astype("<f2", copy=False).tobytes()),
        limit=LIMIT,
        **answer,
        logits=raw,
        arms=arms,
        ns=dict(input=a - begin, writing=b - a, both=done - b, full=done - begin),
    )


def values(row, kind="distribution"):
    grid = row["grid"]
    x = np.frombuffer(bytes.fromhex(row["logits"][kind]), "<f4").reshape(-1, 5)
    assert np.isfinite(x).all() and len(x) == grid[0] * grid[1]
    return x


def field(row):
    return m.edges(values(row), row["grid"])


def main(projection, method, fit, ink_fit):
    tick = s.begin("write", True)
    assert ink_fit == edge.INK
    rows, _, bound = source.rows(projection)
    heads = restore(fit)
    b = bound | bind(method)
    data = edition.original("test.zip")
    info = {}
    with writer.opened(info, ink_fit) as reader, ZipFile(data) as photos:

        def emit(i, z, seen):
            return observe(
                reader, heads, rows[i], source.photo(photos, rows[i]), z, seen
            )

        manifest = frame.chunks(PATH, rows, b, emit, pixels=True)
    timing = frame.timing(PATH, rows, manifest | {"bindings": b}, pixels=True)
    s.publish(
        "write",
        tick,
        b,
        projection=projection,
        method=method,
        edge=fit,
        ink=ink_fit,
        timing=timing,
        gpu=info,
        **manifest,
    )


def release(pin):
    doc, b = s.read("write", pin)
    assert (
        doc["ink"] == edge.INK and doc["edge"] == FIT and doc["method"] == frame.METHOD
    )
    rows, _, old = source.rows(doc["projection"])
    assert old.items() <= b.items()
    return rows, doc, b


def answers(rows, doc):
    return list(frame.items(PATH, rows, doc, pixels=True))


def packets(rows, doc):
    vals = []
    for data, path in frame.groups(PATH, rows, doc, pixels=True):
        with ZipFile(path) as z:
            for reply in data:
                raw = z.read(reply["packet"] + ".eqg")
                assert c.digest(raw) == reply["packet"]
                vals.append(raw)
    return vals


if __name__ == "__main__":
    main(*sys.argv[1:])
