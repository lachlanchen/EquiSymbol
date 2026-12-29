"""Gather original optical votes once, then rank pages with each predeclared rule."""

from base64 import b64encode
from time import perf_counter
import sys

import numpy as np
import torch

from equisymbol.document_eye import paths, postings, index as ix, runtime, observe
from research.document_eye import package
from research.document_eye.study import s
from research.ordered_postings import photos, study as fast
from research.reading_shelf import order, native, encode as previous, study as v
from . import study as p, encode
from .study import b, c, ed

STAGE = "rank"
VOTES = "queries.gz"
DATA = "scores.npz"
COST = "clocks.gz"
SCOPE = ("within", "global", "web")
ALL = p.METHODS
SMALL = p.ORDERED + ("full", "bigram")


def compile_inputs(vectors):
    earlier = v.read("vectors", vectors["previous"])
    assert earlier["books"] == p.BOOKS
    books, old = order.vectors(earlier, previous.BOOKS)
    current = p.arrays(vectors, encode.FRESH)
    tokens = p.rows(vectors, encode.IDENTITY)
    for route, tag in enumerate(("picture", "typed")):
        array = current[tag]
        assert array.shape == (360, 2048) and array.dtype == np.float32
        ids = []
        for i, (z, r) in enumerate(zip(array, tokens[route::2], strict=True)):
            assert (
                r["vector"] == c.digest(z.tobytes())
                and r["kind"] == tag
                and r["i"] == i
            )
            assert abs(np.linalg.norm(z) - 1) < 2e-5
            ids.append(r["source"])
        books[tag] = np.concatenate([books[tag], array])
        old[tag] += ids
    web, small = order.vectors(earlier, previous.WEB)
    return earlier, books, old, web, small


def tables(n, m, names=ALL):
    return np.full((n, len(names), m), -np.inf, np.float64)


def controls(array, i):
    t = perf_counter()
    a = array["pages"] @ array["picture"][i]
    u = perf_counter()
    b = array["pages"] @ array["typed"][i]
    return a, b, dict(picture=u - t, typed=perf_counter() - u)


def assemble(dest, raw, legacy, x, y, sl):
    values = {key: raw[key][sl] for key in p.ORDERED}
    a, b = x[sl], y[sl]
    values.update(
        full=legacy["full"],
        bigram=legacy["bigram"],
        picture=a,
        typed=b,
        joint_picture=paths.reciprocal(values["chain"], a),
        joint_typed=paths.reciprocal(values["chain"], b),
    )
    width = len(a)
    assert dest.shape == (len(ALL), width) and set(values) == set(ALL)
    for j, k in enumerate(ALL):
        row = values[k]
        assert row.shape == (width,) and not (np.isposinf(row) | np.isnan(row)).any()
        dest[j] = row


def old_scores(directory, marks, models):
    t = perf_counter()
    vector, work = postings.features(directory, marks)
    models = ix.alternatives(vector, models)
    return models, dict(**work, seconds=perf_counter() - t)


def query(i, book, x, key):
    assert x.shape[1] == observe.CHANNELS
    raw = np.ascontiguousarray(x, "<f4").tobytes()
    assert np.array_equal(np.frombuffer(raw, "<f4").reshape(x.shape), x)
    return dict(
        i=i, book=book, ink=key, signal=b64encode(raw).decode(), sha=c.digest(raw)
    )


def photo_batch(web_pin, web, pictures, ledger, clocks):
    index, models, base, queries, rows = photos.load(web_pin)
    engine = paths.OpticalPaths(index)
    result = tables(512, 512)
    assert len(rows) == len(queries) == 512
    for i, (marks, r) in enumerate(zip(queries, rows, strict=True)):
        assert pictures["picture"][i] == r["identity"]
        scores, cost = engine.score(marks)
        a, d, extra = controls(web, i)
        original = {k: base[k][i] for k in ("full", "bigram")}
        assemble(result[i], scores, original, a, d, slice(None))
        ledger.append(query(i, None, marks, r["identity"]))
        clocks.append(dict(i=i, group="web", optical=cost, dense=extra))
    return result, engine.nbytes


def book_batch(
    reader, lib, embeddings, checks, cues, groups, starts, expected, ledger, clocks
):
    start = perf_counter()
    engine = paths.OpticalPaths(lib.directory)
    prepare = perf_counter() - start
    per_book = max(hi - lo for lo, hi in starts.values())
    group_n = len(cues)
    assert group_n == 816
    full = tables(group_n, 5657)
    within = tables(group_n, per_book)
    assert [p for vol in lib.volumes for p in vol.identities] == checks["pages"]
    models = lib.volumes[0].models
    drift = 0.0
    for i, (cue, k) in enumerate(zip(cues, groups, strict=True)):
        tic = perf_counter()
        q = reader.question(cue)
        marks = q.view.marks
        measured = perf_counter() - tic
        assert q.key == checks["picture"][i] and c.digest(cue) == checks["typed"][i]
        ledger.append(query(i, k, marks, q.key))
        lo, hi = starts[k]
        vol = lib.volumes[ed.ALL.index(k)]
        x, y, dense = controls(embeddings, i)
        raw, cost = engine.score(marks)
        shared, scan = old_scores(lib.directory, marks, models)
        own, local = old_scores(vol.index, marks, models)
        if i < 456:
            for a, before in (
                (own["full"], expected["local"][i, lo:hi]),
                (shared["full"], expected["full"][i]),
            ):
                drift = max(drift, fast.verify(a, before))
        assemble(full[i], raw, shared, x, y, slice(None))
        assemble(within[i, :, : hi - lo], raw, own, x, y, slice(lo, hi))
        clocks.append(
            dict(
                i=i,
                group=k,
                encoder=measured,
                optical=cost,
                learned=scan,
                local=local,
                dense=dense,
            )
        )
        if (i + 1) % 24 == 0:
            print(
                "books",
                i + 1,
                "of",
                group_n,
                round(perf_counter() - start, 1),
                flush=True,
            )
    return (
        within,
        full,
        dict(
            loaded_s=prepare,
            drift=drift,
            extra_bytes=engine.nbytes,
            book_bytes=lib.directory.nbytes,
        ),
    )


def clocks(rows):
    output = {}
    for label, items in [
        ("web", rows[:512]),
        ("original", rows[512:968]),
        ("new_questions", rows[968:1040]),
        ("new_headers", rows[1040:]),
    ]:

        def time_stats(vals):
            return dict(
                n=len(vals),
                seconds=float(sum(vals)),
                median=float(np.median(vals)),
                p95=float(np.percentile(vals, 95)),
            )

        output[label] = dict(
            optical=time_stats([r["optical"]["seconds"] for r in items]),
            matches=sum(r["optical"]["matches"] for r in items),
            visits=sum(r["optical"]["visits"] for r in items),
        )
        for k in ("picture", "typed"):
            output[label][k] = time_stats([r["dense"][k] for r in items])
        if label != "web":
            output[label].update(
                encoder=time_stats([r["encoder"] for r in items]),
                learned=time_stats([r["learned"]["seconds"] for r in items]),
            )
    return output


def main(vectors_pin, fast_pin):
    t, bind = p.begin(
        STAGE,
        *encode.SHARED,
        p.R / "rank.py",
        p.path("vectors"),
        fast.path("books"),
        fast.R / "study.py",
        fast.R / "photos.py",
        v.R / "order.py",
        v.R / "native.py",
        v.path("native"),
        p.S / "paths.py",
        p.S / "paths.cpp",
        p.S / "postings.py",
        p.S / "postings.cpp",
        p.S / "observe.py",
        p.S / "index.py",
        p.S / "library.py",
        p.S / "volume_store.py",
        p.S / "shelf.py",
        b.R / "whole.py",
        b.path("fit"),
        b.path("seal"),
        b.path("search"),
        v.z.path("package"),
        *package.contract(),
        "tests/test_optical_paths.py",
        gpu=True,
    )
    assert tuple(p.ORDERED) == paths.METHODS
    checked = c.read(fast.path("books"), fast_pin)
    c.verify(checked["bindings"])
    assert checked["identical_ranks"] and checked["checks"] == 912
    vectors = p.read("vectors", vectors_pin)
    old, books, pictures, web, small = compile_inputs(vectors)
    base, starts, old_cues, groups = v.books(old["books"])
    cues, names = encode.sources(vectors["roster"])
    previous_run = v.read("native", checked["native"])
    assert previous_run["books"] == old["books"]
    expected = v.arrays(previous_run, native.SCORES)
    energy = s.energy()
    _, compile_paths = paths.compile_kernel()
    _, compile_legacy = postings.compile_kernel()
    ledger = []
    timing = []
    photo, photo_bytes = photo_batch(old["web"], web, small, ledger, timing)
    torch.set_float32_matmul_precision("highest")
    start = perf_counter()
    reader = runtime.Reader.load(pin=base["reader"], device="cuda")
    lib = native.restored(reader, base)
    restore_s = perf_counter() - start
    within, total, summary = book_batch(
        reader,
        lib,
        books,
        pictures,
        old_cues + cues,
        groups + names,
        starts,
        expected,
        ledger,
        timing,
    )
    measured = s.measure(energy)
    assert len(ledger) == len(timing) == 512 + 816
    files = {
        DATA: p.archive(DATA, **{"web": photo, "global": total, "within": within}),
        VOTES: c.rows(p.W / VOTES, ledger),
        COST: c.rows(p.W / COST, timing),
    }
    assert (
        p.rows(dict(files=files), VOTES) == ledger
        and p.rows(dict(files=files), COST) == timing
    )
    p.publish(
        STAGE,
        t,
        bind,
        vectors=vectors_pin,
        fast=fast_pin,
        web=old["web"],
        questions=vectors["roster"],
        starts=starts,
        legacy=compile_legacy,
        build=compile_paths,
        timings=clocks(timing),
        modes=list(ALL),
        observer=base["reader"],
        restore_s=restore_s,
        summary=summary,
        web_bytes=photo_bytes,
        files=files,
        measure=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
