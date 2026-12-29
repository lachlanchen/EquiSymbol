"""Repeat the old dictionary lookup arms with their original page observations."""

from time import perf_counter
import sys
from zipfile import ZipFile
import torch
import numpy as np

from research.reading_shelf import study as v, native as old, encode, fetch, order
from research.reading_paths import study as prev
from research.document_eye import package
from research.document_eye.study import s
from equisymbol.document_eye import paths, embedding, pages, runtime
from . import native, study as f
from .study import c, ed, b


STAGE = "lookup"
ROWS = "controls.gz"
MATRICES = "control.npz"
NAMES = ("chain", "picture", "typed", "joint_picture", "joint_typed")


def nomination(a):
    order = paths.order(a)
    i = int(order[0])
    return dict(
        first=i + 1 if np.isfinite(a[i]) else None,
        ties=int((a == a[i]).sum()),
        top=[int(j + 1) for j in order[:5] if np.isfinite(a[j])],
    )


def combine(path, picture, typed):
    if not len(path) == len(picture) == len(typed):
        raise ValueError("Unmatched books")
    # In the absence of optical evidence the joint ranks reduce to the semantic rank.
    if not np.isfinite(path).any():
        return (path, picture, typed, picture, typed)
    return (
        path,
        picture,
        typed,
        paths.reciprocal(path, picture),
        paths.reciprocal(path, typed),
    )


def main(pin, vectors):
    t, bind = f.begin(
        STAGE,
        f.path("sources"),
        f.R / "control.py",
        f.R / "native.py",
        prev.path("check"),
        prev.R / "rank.py",
        v.path("vectors"),
        v.R / "native.py",
        v.R / "order.py",
        v.R / "encode.py",
        v.R / "fetch.py",
        f.S / "paths.cpp",
        f.S / "paths.py",
        f.S / "embedding.py",
        f.S / "library.py",
        b.path("books"),
        *package.contract(),
        gpu=True,
    )
    prior = prev.read("check", f.OLD_RANK)
    state = v.read("vectors", vectors)
    assert prior and state["books"] == prev.BOOKS and state["assets"] == fetch.verify()
    m = f.get("sources", pin)
    arrays, ids = order.vectors(state, encode.BOOKS)
    base, starts, _, _ = v.books(prev.BOOKS)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    before = s.energy()
    tic = perf_counter()
    reader = runtime.Reader.load(pin=base["reader"], device="cuda")
    books = old.restored(reader, base)
    engine = paths.OpticalPaths(books.directory)
    assert [p for book in books.volumes for p in book.identities] == ids["pages"]
    model = embedding.Encoder(fetch.ROOT)
    assert model.parameters == state["model_parameters"]
    torch.cuda.synchronize()
    setup = perf_counter() - tic
    results = []
    scratch = []
    inputs = {}
    typed = {}
    images = []
    width = max(m["books"][k]["book_pages"] for k in f.NAMES)
    with ZipFile(f.private(m, f.VIEWS)) as bank:
        for r in f.rows(m, f.INPUTS):
            if r["task"] != "entry":
                continue
            k = r["edition"]
            lo, hi = starts[k]
            name = r["question"]
            label = r["id"]
            data = native.read_image(bank, r)
            picture = pages.photo(data)
            tr = perf_counter()
            try:
                q = reader.question(name if r["face"] == "normal" else data)
            except ValueError as exc:
                if (
                    r["face"] == "normal"
                    or str(exc) != "No readable marks were found in the question"
                ):
                    raise
                q = None
            if q is not None:
                assert q.key == r["rgb"]
                raw, cost = engine.score(q.view.marks, part=ed.ALL.index(k))
                chain = raw["chain"]
            else:
                chain = np.full(hi - lo, -np.inf)
                cost = None
            elapsed = perf_counter() - tr
            z, notes = model.encode(picture, query=True)
            if label not in inputs:
                inputs[label] = name
                typed[label], message = model.encode(name, query=True)
            else:
                assert inputs[label] == name
                message = None
            images.append(z)
            assert all(
                u.shape == (2048,) and u.dtype == np.float32 for u in (z, typed[label])
            )
            pic = arrays["pages"] @ z.astype(np.float64)
            lit = arrays["pages"] @ typed[label].astype(np.float64)
            values = combine(chain, pic[lo:hi], lit[lo:hi])
            scores = np.full((len(values), width), -np.inf)
            decisions = {}
            for i, (tag, row) in enumerate(zip(NAMES, values, strict=True)):
                scores[i, : hi - lo] = row
                decisions[tag] = nomination(row)
            scratch.append(scores)
            results.append(
                dict(
                    id=label,
                    i=r["i"],
                    edition=k,
                    face=r["face"],
                    rgb=r["rgb"],
                    n=hi - lo,
                    reader_s=elapsed,
                    chain=cost,
                    picture=notes,
                    typed=message,
                    text=c.digest(name),
                    vectors=[c.digest(a.tobytes()) for a in (z, typed[label])],
                    sha=c.digest(scores.tobytes()),
                    responses=decisions,
                )
            )
            if len(results) % 48 == 0:
                print("entry", len(results), flush=True)
    assert len(results) == 576 and sorted(typed) == list(range(288))
    stats = s.measure(before)
    table = dict(
        picture=np.stack(images),
        typed=np.stack([typed[i] for i in range(288)]),
        scores=np.stack(scratch),
    )
    hashes = {
        ROWS: c.rows(f.W / ROWS, results),
        MATRICES: c.install(
            f.W / MATRICES, lambda out: np.savez_compressed(out, **table)
        ),
    }
    f.publish(
        STAGE,
        t,
        bind,
        sources=pin,
        vectors=vectors,
        original=f.OLD_RANK,
        files=hashes,
        reader=base["reader"],
        setup_s=setup,
        system=stats,
        questions=len(results),
        pages=len(ids["pages"]),
        methods=list(NAMES),
        no_marks=sum(r["chain"] is None for r in results),
        matrix_shape=list(table["scores"].shape),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
