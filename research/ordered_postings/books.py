"""Check all ranks and tie groups before enabling the compiled search."""

from time import perf_counter
import sys
import torch
import numpy as np
from equisymbol.document_eye import runtime, postings
from research.document_eye import package
from research.document_eye.study import s
from research.reading_library import whole
from research.reading_shelf import native
from . import study as x
from .study import c, b, z, v


def fixed(lookup, queries, expected):
    records = []
    times = {k: [] for k in x.METHODS}
    models = lookup.volumes[0].models
    tables = dict(portable=lookup.directory, merged=postings.Merged(lookup.directory))
    for i in sorted(queries):
        q = queries[i]
        for rep in range(2):
            order = x.METHODS[:: 1 if (rep + i) % 2 == 0 else -1]
            work = None
            for k in order:
                score, _, cost, duration = x.time(tables[k], q, models)
                assert work is None or work == cost
                work = cost
                x.verify(score, expected[i])
                times[k].append(duration)
                records.append(
                    dict(query=i, pass_id=rep, name=k, seconds=duration, work=work)
                )
    assert len(records) == 64
    return records, x.compare(*[times[k] for k in x.METHODS])


def check(lib, eye, base, starts, cues, editions, prior, original):
    known = {(r["kind"], r["index"]): r for r in b.rows(base, whole.LISTS)}
    results = []
    upper = same = ties = 0
    locked = {}
    for i, (q, key, before) in enumerate(zip(cues, editions, prior, strict=True)):
        begin, end = starts[key]
        own = lib.search(eye, q, book=key)
        found = lib.search(eye, q)
        older = known["question", i] if i < 72 else known["entry", i - 72]
        assert older["question"] == own.question == found.question == before["query"]
        assert i == before["i"] and before["work"] == found.work
        assert (own.order + 1).tolist() == older["rank"]["full"]
        assert all(
            found.entry()[k] == before["first"][k] for k in ("book", "page", "rgb")
        )
        for observed, expected in (
            (own.scores, original["local"][i, begin:end]),
            (found.scores, original["full"][i]),
        ):
            upper = max(upper, x.verify(observed, expected))
            same += int(np.array_equal(observed, expected))
            ties += int(np.count_nonzero(observed == observed.max()) > 1)
        if i < 8 or 72 <= i < 80:
            shot = eye.question(q)
            assert shot.key == found.question
            locked[i] = shot.view.marks.copy()
        results.append(
            dict(
                i=i,
                seconds=found.seconds,
                local_s=own.seconds,
                work=found.work,
                question=found.question,
            )
        )
        if (i + 1) % 48 == 0:
            print(
                i + 1, round(sum(r["seconds"] for r in results), 2), upper, flush=True
            )
    return results, locked, upper, same, ties


def main(pin, photo_pin):
    t, bindings = x.begin(
        "books",
        x.path("photos"),
        x.R / "photos.py",
        v.R / "native.py",
        v.path("native"),
        b.path("books"),
        b.R / "whole.py",
        b.path("editions"),
        b.path("questions"),
        b.path("fit"),
        z.path("package"),
        b.S / "volume_store.py",
        *package.contract(),
        gpu=True,
    )
    earlier = v.read("native", pin)
    study = c.read(x.path("photos"), photo_pin)
    c.verify(study["bindings"])
    assert study["identical_ranks"]
    base, starts, cues, editions = v.books(earlier["books"])
    original = v.arrays(earlier, native.SCORES)
    prior = list(v.rows(earlier, native.LEDGER))
    fit = b.read("fit", base["fit"])
    release = z.read("package", fit["package"])
    _, compile = postings.compile_kernel()
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    t0 = perf_counter()
    eye = runtime.Reader.load(pin=release["files"][runtime.NAME], device="cuda")
    torch.cuda.synchronize()
    assert eye.about == earlier["reader"]
    t1 = perf_counter()
    lib = native.restored(eye, base)
    fast = postings.Books(zip(lib.names, lib.volumes, strict=True))
    assert fast.directory.nbytes == earlier["directory_bytes"]
    t2 = perf_counter()
    results, locked, upper, same, ties = check(
        fast, eye, base, starts, cues, editions, prior, original
    )
    fixed_rows, panel = fixed(lib, locked, original["full"])
    measured = s.measure(energy)
    files = {
        "books.gz": c.rows(x.W / "books.gz", results),
        "fixed.gz": c.rows(x.W / "fixed.gz", fixed_rows),
    }
    assert list(c.consume(x.W / "books.gz", files["books.gz"])) == results
    assert list(c.consume(x.W / "fixed.gz", files["fixed.gz"])) == fixed_rows
    timings = {}
    for key, scope, column in (
        ("shelf", slice(None), "seconds"),
        ("volume", slice(None), "local_s"),
        ("question", slice(72), "seconds"),
        ("entry", slice(72, None), "seconds"),
    ):
        timings[key] = x.compare(
            *[[r[column] for r in rows[scope]] for rows in (prior, results)]
        )
    approved = (
        panel["ratio"] > 2 and timings["shelf"]["ratio"] > 2 and study["approved"]
    )
    assert len(results) == 456 and upper < 1e-9
    x.finish(
        "books",
        t,
        bindings,
        files=files,
        native=pin,
        photos=photo_pin,
        build=compile,
        checks=912,
        identical_ranks=True,
        exact_arrays=same,
        top_ties=ties,
        score_error=upper,
        load_s=t1 - t0,
        restore_s=t2 - t1,
        reused_bytes=lib.directory.nbytes,
        through_camera=timings,
        paired=panel,
        approved=approved,
        measured=measured,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
