"""Training-only visual comparisons. No title spelling, answer or dev request is read."""

from hashlib import sha256
import sys
from time import perf_counter
import numpy as np

from equisymbol import evidence_runs as run
from research.stream_legend import sha, read, write
from research.stream_exam_kit import load_rows
from . import data

OUT = data.PUB / "features.json"
DIR = data.PRIVATE / "features"
FILES = ("index.npy", "training.npy")
CODE = (
    "equisymbol/evidence_runs.py",
    "equisymbol/evidence_runs.cpp",
    "equisymbol/evidence_pair.py",
    "research/reading_across_pages/features.py",
)
PROCEDURE = data.PUB / "training.md"
EXPECTED = "a8e877de76d2855d7e71f51a7d8c50ed77005eea631b6270d6233ef6584a5846"
SEED = 603001
REPLAY = 64


def inputs(pin):
    if sha(PROCEDURE) != EXPECTED or sha(data.REPORT) != pin:
        raise ValueError("Expected both source and model registrations")
    return dict(source=pin, rule=EXPECTED, protocol=data.RULE, code={k: sha(k) for k in CODE})


def verify(pin):
    if not __debug__ or sha(OUT) != pin:
        raise ValueError("Require feature receipt")
    r = read(OUT)
    assert r["binding"] == inputs(r["binding"]["source"])
    assert r["files"] == {name: sha(DIR / name) for name in FILES}
    assert r["tested"] == REPLAY and r["shape"][0] >= 20000
    return r


def compare(q, pages, book, scores):
    def raw(x):
        return book.pixels[x.astype(np.int32) - 1]

    direct = run.images(raw(q), [(raw(a), raw(b)) for a, b in pages])
    assert np.array_equal(direct, scores)

    def sub(x):
        return np.bitwise_xor(x, np.uint16(0xFF77))

    switched = run.rows(sub(q), [(sub(a), sub(b)) for a, b in pages], [k ^ 0xFF77 for k in book.white])
    assert np.array_equal(switched, direct)


def main(pin, rule):
    t = perf_counter()
    cg = data.src.bounds(10, False)
    if not __debug__ or rule != EXPECTED or OUT.exists() or DIR.exists():
        raise ValueError("Expected initial run")
    b = inputs(pin)
    z = data.verify(pin)
    book = data.Pictures(z)
    n = z["train"]["accepted"]
    width = max(map(int, z["train_sizes"]))
    assert 3 <= width <= run.LIMIT and n >= 20000
    shape = (n, width, width + 1, run.WIDTH)
    DIR.mkdir()
    order = sha256()
    items = np.empty((n, 3), dtype=np.int32)
    run.kernel()
    y = np.lib.format.open_memmap(DIR / FILES[0], shape=shape, mode="w+", dtype=np.float32)
    start = perf_counter()
    for i, r in enumerate(load_rows(data.LESSONS, z["learning"])):
        order.update(r["id"].encode() + b"\n")
        q, pages = book.fields(r)
        k = len(pages)
        lo, hi = r["pair"]
        assert 0 <= lo < hi < k <= width
        items[i] = (k, lo, hi)
        s = run.rows(q, pages, book.white)
        assert np.isfinite(s).all() and s.min() >= 0.0 and s.max() <= 1.0001
        if i < REPLAY:
            compare(q, pages, book, s)
        if k < width:
            y[i].fill(0)
        y[i, :k, : k + 1] = s
        if (i + 1) % 10000 == 0:
            print("features", i + 1, n, round(perf_counter() - start, 1), flush=True)
    assert i + 1 == n
    y.flush()
    del y
    np.save(DIR / FILES[1], items, allow_pickle=False)
    z = dict(
        binding=b,
        order=order.hexdigest(),
        shape=list(shape),
        kernel=run.kernel()[1],
        tested=REPLAY,
        seconds=perf_counter() - start,
        files={name: sha(DIR / name) for name in FILES},
    )
    assert b == inputs(pin)
    z["cost"] = data.src.receipt(cg, t)
    assert not z["cost"]["swap_bytes"] and z["cost"]["seconds"] < 5400
    write(OUT, z)
    print("features", shape, flush=True)
    print("terminal", sha(OUT), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
