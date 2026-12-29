"""Freeze every permutation. Keep answer grading separate."""

from time import perf_counter
import sys

import numpy as np
from equisymbol.document_eye import index as ix, shelf
from research.reading_library import retrieval, search
from . import study as v, native, encode
from .study import b, c

STAGE = "order"
FILE = "order.npz"


def vectors(item, name):
    arrays = v.arrays(item, name + ".npz")
    records = list(v.rows(item, name + ".gz"))
    assert arrays.keys() == {"pages", "picture", "typed"}
    pos = 0
    identity = {}
    for k in ("pages", "picture", "typed"):
        a = arrays[k]
        assert (
            a.dtype == np.float32
            and a.shape[1] == 2048
            and np.max(np.abs(np.linalg.norm(a, axis=1) - 1)) < 2e-5
        )
        identity[k] = []
        for j, z in enumerate(a):
            r = records[pos]
            assert (
                j == r["i"] and k == r["kind"] and c.digest(z.tobytes()) == r["vector"]
            )
            assert (
                bool(r["patches"]) == (k != "typed") and r["positions"] > r["patches"]
            )
            identity[k].append(r["source"])
            pos += 1
    assert pos == len(records)
    return {k: a.astype(np.float64) for k, a in arrays.items()}, identity


def combined(native_score, photo_score, text_score):
    return {
        "native": native_score,
        "picture": photo_score,
        "typed": text_score,
        "joint_picture": shelf.fused(native_score, photo_score),
        "joint_typed": shelf.fused(native_score, text_score),
    }


def permutations(raw, arrays, *, local=None, books=None):
    n, w = raw.shape
    assert arrays["pages"].shape[0] == w
    assert arrays["picture"].shape == arrays["typed"].shape and n == len(
        arrays["picture"]
    )
    assert (local is None) == (books is None)
    kinds = ("within", "global") if books is not None else ("web",)
    keys = {k: n for k in kinds}
    by_order = {k: np.zeros((n, len(v.MODES), w), np.uint16) for k in keys}
    counted = {k: np.zeros((n, len(v.MODES)), np.uint16) for k in keys}
    positions = {k: np.zeros(n, np.uint16) for k in keys}
    timings = []
    assert w < 65536
    for i in range(n):
        t = perf_counter()
        pictured = arrays["pages"] @ arrays["picture"][i]
        t1 = perf_counter()
        typed = arrays["pages"] @ arrays["typed"][i]
        t2 = perf_counter()
        for key in reversed(kinds):
            a, h = books[i] if key == "within" else (0, w)
            src = local if key == "within" else raw
            p = combined(src[i, a:h], pictured[a:h], typed[a:h])
            positions[key][i] = h - a
            assert tuple(p) == v.MODES
            for j, x in enumerate(p.values()):
                order = ix.rank(x)
                by_order[key][i, j, : h - a] = order + a
                counted[key][i, j] = np.count_nonzero(x == x[order[0]])
        timings.append(dict(seconds=perf_counter() - t, picture=t1 - t, typed=t2 - t1))
    out = {}
    for k in keys:
        # Every page address is zero-based in the full collection.
        out.update(
            {k: by_order[k], k + "_ties": counted[k], k + "_count": positions[k]}
        )
    return out, {k: v.timing(timings, k) for k in timings[0]}


def main(encoded_pin, native_pin):
    tick, bound = v.begin(
        STAGE,
        v.R / "encode.py",
        v.R / "native.py",
        v.R / "order.py",
        v.path("vectors"),
        v.path("native"),
        b.path("seal"),
        b.path("books"),
        b.R / "seal.py",
        b.R / "retrieval.py",
        b.R / "search.py",
    )
    vectors_file = v.read(encode.STAGE, encoded_pin)
    release = v.read(native.STAGE, native_pin)
    assert vectors_file["books"] == release["books"]
    _, camera, _, units, scores, ranks = retrieval.opened(vectors_file["web"])
    web, source = vectors(vectors_file, encode.WEB)
    assert source["pages"] == [r["identity"] for r in b.rows(camera, search.IMAGES)]
    assert source["picture"] == [r["identity"] for r in b.rows(camera, search.QUERIES)]
    web_out, web_s = permutations(scores["full"], web)
    assert np.array_equal(web_out["web"][:, 0], ranks["full"]) and len(units) == b.N
    _, starts, cues, editions = v.books(release["books"])
    book_arrays, ids = vectors(vectors_file, encode.BOOKS)
    data = v.arrays(release, native.SCORES)
    led = list(v.rows(release, native.LEDGER))
    assert ids["picture"] == [r["query"] for r in led] and ids["typed"] == [
        c.digest(q) for q in cues
    ]
    full, seconds = permutations(
        data["full"],
        book_arrays,
        local=data["local"],
        books=[starts[k] for k in editions],
    )
    for i, record in enumerate(led):
        best = record["first"]
        pos = int(full["global"][i, 0, 0])
        assert (
            ids["pages"][pos] == best["rgb"]
            and pos == starts[best["book"]][0] + best["page"] - 1
        )
    files = {FILE: v.pack(FILE, **(full | web_out))}
    v.publish(
        STAGE,
        tick,
        bound,
        native=native_pin,
        vectors=encoded_pin,
        books=release["books"],
        web=vectors_file["web"],
        modes=list(v.MODES),
        sizes=dict(web=512, questions=72, entries=384, pages=5657),
        web_s=web_s,
        books_s=seconds,
        files=files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
