"""One page at a time. No subject roster, test questions or reference boxes."""

from collections import Counter
import gzip
import sys
from time import perf_counter
import cv2
import numpy as np
import torch

from equisymbol.document_eye import plate_index as scan
from . import study as h
from .study import ed, c

INDEX = "index.json.gz"
SCORES = "dense.npy"
ALPHABET = "alphabet.npz"


def get(pin):
    receipt = h.read("directory", pin)
    with gzip.open(h.file(receipt, INDEX), "rb") as stream:
        data = scan.loads(stream.read())
    assert data["format"] == scan.SPEC and receipt["index"] == receipt["files"][INDEX]
    book = scan.Catalog(data["pages"], data["names"])
    assert data["hashes"] == receipt["pdf"] and set(h.BOOKS) == book.books
    return receipt, book


def main(review):
    tick, bind = h.begin(
        "directory",
        h.path("review"),
        h.R / "directory.py",
        h.S / "history.py",
        h.S / "plate_index.py",
        "radial/stream_column.py",
        "radial/stream_illustrator.py",
        "radial/stream_folio.py",
        "radial/stream_caption.py",
        "equisymbol/scan_alphabet.py",
        scan.scan_alphabet.MOUNT,
        "evidence/stream-v1/preview/camera.json",
        h.V / "shape_names.py",
        h.V / "plates.py",
        h.V / "ink.py",
        ed.SOURCES,
    )
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    # Use only the two book digests and page counts.
    books = h.read("pages", h.read("review", review)["pages"])["editions"]
    pdf = {k: c.sha(ed.book(k)) for k in h.BOOKS}
    assert all(pdf[k] == books[k]["pdf"] for k in h.BOOKS)
    counts, stats = {}, {}
    totals = []
    extra = []
    t = perf_counter()
    column = scan.model()
    camera = scan.camera()
    load = perf_counter() - t
    t = perf_counter()
    letters = scan.print_alphabet(column.names)
    c.install(h.W / ALPHABET, lambda fd: scan.save_alphabet(fd, letters))
    reread = scan.names.Alphabet.load(h.W / ALPHABET)
    assert letters.names == reread.names and np.array_equal(
        letters.shapes, reread.shapes
    )
    assert np.array_equal(letters.keys, reread.keys)
    alphabet_time = perf_counter() - t
    del reread
    print("glyphs", len(letters.names), alphabet_time, flush=True)
    for k in h.BOOKS:
        counts[k] = Counter()
        t = perf_counter()
        start = len(extra)
        cells = 0
        with scan.opened(ed.book(k)) as doc:
            assert len(doc) == books[k]["pages"]
            for row, dense in scan.visit(doc, k, camera, column):
                totals.append(row)
                meta = row["record"]
                counts[k][meta["status"]] += 1
                cells += len(meta["items"])
                if dense:
                    extra.append(np.stack([dense["all"], dense["last"]]))
                if row["page"] % 100 == 0:
                    print(k, row["page"], counts[k], perf_counter() - t, flush=True)
        stats[k] = dict(
            ready=len(extra) - start,
            drawings=cells,
            seconds=perf_counter() - t,
            status=dict(counts[k]),
        )
    table = scan.compress(
        dict(format=scan.SPEC, pages=totals, hashes=pdf, names=column.names)
    )
    c.install(h.W / INDEX, lambda fd: fd.write(table))
    dense = np.stack(extra)
    assert dense.shape == (
        sum(v["ready"] for v in stats.values()),
        2,
        len(column.names),
    )
    assert dense.dtype == np.float64 and np.isfinite(dense).all()
    c.install(h.W / SCORES, lambda fd: np.save(fd, dense, allow_pickle=False))
    restored = scan.loads(gzip.decompress(table))
    directory = scan.Catalog(restored["pages"], restored["names"])
    assert len(directory.layers["all"].pages) == len(extra) and len(
        directory.by_id
    ) == len(totals)
    files = h.seal(INDEX, SCORES, ALPHABET)
    h.publish(
        "directory",
        tick,
        bind,
        review=review,
        pdf=pdf,
        stats=stats,
        load=load,
        alphabet_seconds=alphabet_time,
        labels=len(column.names),
        available=len(set(letters.names)),
        prints=len(letters.names),
        collisions=len(letters.aliases),
        detector=camera.parameters,
        block_size=scan.m.LIMIT,
        index=files[INDEX],
        files=files,
        bytes={k: (h.W / k).stat().st_size for k in files},
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
