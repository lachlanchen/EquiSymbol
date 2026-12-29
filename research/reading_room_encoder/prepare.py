"""Export authenticated page features, dropping the question portion completely."""

import sys
from time import perf_counter
import numpy as np
from equisymbol.document_eye import books, library, loan, pages, routes, volume_store
from . import study as a
from .study import b, c, ed, v

STAGE = "index"


def inputs(pin):
    installed = v.read("installed", pin)
    c.check(books.COLLECTION, installed["personal_manifest"])
    items = books.personal()
    assert books.checked(items) == 5657
    base = b.read("books", installed["books"])
    vectors = v.read("vectors", loan.PIN)
    assert vectors["books"] == installed["books"]
    return base, items, vectors


def samples(items, base, vectors):
    # Do not even deserialize the arrays for the questions.
    with np.load(v.file(vectors, "books.npz"), allow_pickle=False) as pack:
        matrix = pack["pages"]
    assert matrix.shape == (5657, 2048)
    records = iter(v.rows(vectors, "books.gz"))
    j = 0
    for k, item in zip(ed.ALL, items, strict=True):
        pdf = item.original
        assert pdf == base["volumes"][k]["source"] and c.sha(item.pdf) == pdf
        directory, _ = volume_store.read(item.cache, book=pdf, reader=base["reader"])
        ids = tuple(directory.identities)
        data = item.pdf.read_bytes()
        n = len(ids)
        for ix in [0, n - 1]:
            assert pages.identity(library.reopen(data, ix)) == ids[ix]
        for index, code in enumerate(ids, j):
            row = next(records)
            assert (
                row["kind"] == "pages"
                and row["i"] == index
                and row["source"] == code
                and c.digest(matrix[index].tobytes()) == row["vector"]
            )
        yield k, pdf, routes.Frames(ids, matrix[j : j + n])
        j += n
    assert j == 5657


def main(pin):
    t, bound = a.begin(STAGE, a.R / "prepare.py")
    start = perf_counter()
    base, items, vectors = inputs(pin)
    loan.checkpoint()
    files = {}
    volumes = {}
    for title, pdf, frames in samples(items, base, vectors):
        path = loan.save(loan.DIRECTORY, pdf, frames)
        assert np.array_equal(
            loan.read(path, pdf, frames.identities).vectors, frames.vectors
        )
        name = str(path.resolve().relative_to(a.W.resolve()))
        files[name] = c.sha(path)
        volumes[title] = dict(
            file=name, pages=len(frames.identities), bytes=path.stat().st_size
        )
    a.publish(
        STAGE,
        t,
        bound,
        install=pin,
        source=loan.PIN,
        seconds=perf_counter() - start,
        files=files,
        volumes=volumes,
        bytes=sum(f["bytes"] for f in volumes.values()),
        pages=sum(f["pages"] for f in volumes.values()),
        new_queries=0,
        reread=2 * len(volumes),
        reader=base["reader"],
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
