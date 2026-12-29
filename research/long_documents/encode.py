"""Measure the 2B external reader on the identical page renders. No target join."""

from contextlib import closing
import sys
from time import perf_counter
import torch
import numpy as np

from equisymbol.document_eye import embedding, library, pages, routes
from research.reading_shelf import fetch, study as v
from research.document_eye.study import s
from . import study as d, native
from .study import c

STAGE = "vectors"
LOG = "vectors.gz"
NAMES = ("pages", "picture", "typed")


def picture(text):
    folio = pages.unwrap(text, 96)
    image, _ = pages.print_run.proof(folio, width=1024, margin=0, leading=4)
    return pages.matte(image)


def encoded(m, job, book, group, pin, bound):
    name = f"vectors/volume-{group:03d}"
    meta = d.W / (name + ".json")
    data = d.W / (name + ".npz")
    if not meta.exists():
        page_rows = []
        items = {k: [] for k in NAMES}

        def apply(k, media, target):
            if k != "typed":
                assert pages.identity(media) == target
            vec, info = m.encode(media, query=k != "pages")
            items[k].append(vec)
            page_rows.append(
                dict(what=k, target=target, vector=c.digest(vec.tobytes()), **info)
            )

        tic = perf_counter()
        with closing(library.photos(library.source(d.document(job)))) as frames:
            for image, expected in zip(frames, book["images"], strict=True):
                apply("pages", image, expected)
        second = perf_counter()
        for q in job["questions"]:
            apply("picture", picture(q["text"]), q["ink"])
            apply("typed", q["text"], c.digest(q["text"]))
        stop = perf_counter()
        packed = {k: np.stack(rows) for k, rows in items.items()}
        stamp = c.install(data, lambda out: np.savez(out, **packed))
        c.save(
            meta,
            dict(
                group=group,
                native=pin,
                sha=stamp,
                bindings=bound,
                page_s=second - tic,
                question_s=stop - second,
                measure=page_rows,
                invocation=c.cost(c.timeline())["invocation"],
            ),
        )
    prior = c.read(meta)
    assert (
        prior["bindings"] == bound
        and prior["native"] == pin
        and prior["group"] == group
    )
    c.check(data, prior["sha"])
    return prior, {name + ".npz": prior["sha"], name + ".json": c.sha(meta)}


def validate(files, entry, table):
    stem = f'vectors/volume-{entry["group"]:03d}'
    meta = c.read(d.file(files, stem + ".json"))
    assert meta["group"] == entry["group"] == table["group"]
    with np.load(d.file(files, stem + ".npz"), allow_pickle=False) as packed:
        assert set(packed.files) == set(NAMES)
        arrays = {k: packed[k] for k in NAMES}
    goals = {
        "pages": table["images"],
        "picture": [x["ink"] for x in entry["questions"]],
        "typed": [c.digest(x["text"]) for x in entry["questions"]],
    }
    for k in NAMES:
        section = [r for r in meta["measure"] if r["what"] == k]
        assert [r["target"] for r in section] == goals[k]
        assert [r["vector"] for r in section] == [
            c.digest(row.tobytes()) for row in arrays[k]
        ]
        assert all((r["patches"] > 0) == (k != "typed") for r in section)
        assert arrays[k].shape == (len(goals[k]), embedding.WIDTH)
    return routes.Frames(tuple(table["images"]), arrays.pop("pages")), arrays, meta


def main(pin):
    tick, bind = d.begin(
        STAGE,
        d.R / "native.py",
        d.R / "encode.py",
        d.path("native"),
        d.path("reservation"),
        "research/reading_shelf/fetch.py",
        d.S / "embedding.py",
        d.S / "pages.py",
        d.S / "routes.py",
        d.S / "library.py",
        "equisymbol/visual_dialogue/print_run.py",
        pages.FONT,
        gpu=True,
    )
    local = d.read("native", pin)
    plan = d.read("reservation", local["reservation"])
    sources = d.roster(plan)
    indexes = d.rows(local, native.DOCS)
    assets = fetch.verify()
    assert set(assets) == {p.name for p in fetch.ROOT.iterdir()}
    folder = d.W / "vectors"
    folder.mkdir(mode=0o700, exist_ok=True)
    assert not folder.is_symlink() and not folder.stat().st_mode & 0o077
    before = s.energy()
    started = perf_counter()
    model = embedding.Encoder(fetch.ROOT)
    torch.cuda.synchronize()
    restored = perf_counter()
    logs = []
    files = {}
    calls = {k: [] for k in NAMES}
    for g, (entry, table) in enumerate(zip(sources, indexes, strict=True)):
        assert entry["group"] == g == table["group"] and entry["sha"] == table["sha"]
        meta, pins = encoded(model, entry, table, g, pin, bind)
        frames, vectors, reread = validate(dict(files=pins), entry, table)
        assert meta == reread and len(frames.vectors) == entry["count"]
        files.update(pins)
        for r in meta["measure"]:
            calls[r["what"]].append(r)
        logs.append({k: x for k, x in meta.items() if k not in ("measure", "bindings")})
        print(
            g + 1, len(calls["pages"]), round(perf_counter() - restored, 1), flush=True
        )
    measured = s.measure(before)
    assert len(calls["pages"]) == plan["pages"]
    assert len(calls["picture"]) == len(calls["typed"]) == plan["requests"]
    files[LOG] = c.rows(d.W / LOG, logs)
    d.publish(
        STAGE,
        tick,
        bind,
        native=pin,
        files=files,
        assets=assets,
        measured=measured,
        parameters=model.parameters,
        weight_bytes=fetch.TOTAL,
        load_s=restored - started,
        invocations=len({r["invocation"] for r in logs}),
        book_s=sum(r["page_s"] for r in logs),
        queries_s=sum(r["question_s"] for r in logs),
        wall={k: v.timing(q) for k, q in calls.items()},
        index_bytes=4 * embedding.WIDTH * len(calls["pages"]),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
