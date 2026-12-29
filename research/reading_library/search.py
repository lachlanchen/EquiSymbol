"""Measure the serving index on unseen pictures with no publisher text."""

from time import perf_counter
from base64 import b64encode
from zipfile import ZipFile
import sys
import numpy as np
import torch
from equisymbol.document_eye import index as ix, pages, runtime, library
from research.document_eye import evidence as e, package
from research.document_eye.study import s
from . import study as b, fit
from .study import c, z


BANK = "photographs.zip"
INDEX = "index.npz"
SCORES = "scores.npz"
QUERIES = "queries.gz"
IMAGES = "photos.gz"


def now():
    torch.cuda.synchronize()
    return perf_counter()


def observe(reader, roster, order, f):
    records = []
    views = []
    with ZipFile(b.file(roster, b.PHOTOS)) as album, ZipFile(f, "w") as bank:
        for i, u in enumerate(order):
            assert i == u["page"]
            photo = b.pixel(album, u)
            start = now()
            view = reader.page(photo)
            stop = now()
            assert list(view.picture.size) == u["size"]
            arrays = dict(boxes=view.view.boxes, mark=view.view.marks)
            key = e.store(bank, i, arrays)
            records.append(
                dict(
                    page=i,
                    source=u["sha"],
                    digest=key,
                    identity=view.key,
                    n=len(view.view.marks),
                    before=int(view.view.before_limit),
                    seconds=stop - start,
                )
            )
            views.append(view.view.marks)
            if (i + 1) % 32 == 0:
                print(i + 1, "photographs", flush=True)
    return records, views


def run(eye, index, models, units):
    data = []
    scores = {m: [] for m in ix.METHODS}
    for i, u in enumerate(units):
        tic = now()
        query = eye.question(pages.printed(u["binary"]))
        ready = now()
        obs, stats = index.features(query.view.marks)
        raw = models["full"].scores(obs)
        ranking = ix.rank(raw)
        elapsed = now()
        answers = ix.alternatives(obs, models)
        assert np.array_equal(ranking, ix.rank(answers["full"]))
        for name, v in answers.items():
            scores[name].append(v)
        data.append(
            dict(
                index=i,
                question=u["ink"],
                identity=query.key,
                marks=c.digest(query.view.marks.tobytes()),
                signal=b64encode(
                    query.view.marks.astype("<f4", copy=False).tobytes()
                ).decode("ascii"),
                seconds=elapsed - tic,
                directions=ready - tic,
                search_s=elapsed - ready,
                **stats,
            )
        )
    return data, {k: np.asarray(values, dtype="<f8") for k, values in scores.items()}


def save_arrays(key, **arrays):
    pin = c.install(b.W / key, lambda f: np.savez(f, **arrays))
    with np.load(c.check(b.W / key, pin), allow_pickle=False) as raw:
        assert set(raw.files) == set(arrays)
        for k, values in arrays.items():
            assert np.array_equal(values, raw[k])
    return pin


def summary(rows, key="seconds"):
    x = np.array([r[key] for r in rows], np.float64)
    return dict(
        n=len(x),
        total=float(x.sum()),
        median=float(np.median(x)),
        p95=float(np.quantile(x, 0.95)),
    )


def main(pin):
    t, bound = b.start(
        "search",
        b.R / "search.py",
        b.path("fit"),
        b.path("roster"),
        b.R / "fit.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        z.path("package"),
        z.R / "evidence.py",
        *package.contract(),
        gpu=True,
    )
    fit_data = b.read("fit", pin)
    roster, units = b.collection(fit_data["roster"])
    record = z.read("package", fit_data["package"])
    torch.set_float32_matmul_precision("highest")
    energy = s.energy()
    start = perf_counter()
    model = runtime.Reader.load(pin=record["files"][runtime.NAME], device="cuda")
    weights, model_pin = library.weights(model.stamp, pin=fit_data["files"][fit.MODELS])
    load = now() - start
    order = sorted(units, key=lambda u: u["page"])
    docs = []
    views = []

    def collect(f):
        rec, seen = observe(model, roster, order, f)
        docs.extend(rec)
        views.extend(seen)

    files = {BANK: c.install(b.W / BANK, collect)}
    before = now()
    index = ix.Index.build(views)
    index_s = now() - before
    files[INDEX] = save_arrays(
        INDEX, end=index.end, offsets=index.offsets, codes=index.codes
    )
    queries, scores = run(model, index, weights, units)
    files[SCORES] = save_arrays(SCORES, **scores)
    files[QUERIES] = c.rows(b.W / QUERIES, queries)
    files[IMAGES] = c.rows(b.W / IMAGES, docs)
    assert all(v.shape == (b.N, b.N) and np.isfinite(v).all() for v in scores.values())
    assert b.N == len(queries) == len(docs)
    b.publish(
        "search",
        t,
        bound,
        files=files,
        fit=pin,
        reader=model.stamp,
        ranker=model_pin,
        roster=fit_data["roster"],
        package=fit_data["package"],
        load_s=load,
        index_s=index_s,
        info=model.about,
        measured=s.measure(energy),
        index_bytes=index.nbytes,
        photo_time=summary(docs),
        question_time=summary(queries),
        search_time=summary(queries, "search_s"),
        queries=len(queries),
        empty=sum(v["n"] == 0 for v in docs),
        clipped=sum(v["n"] < v["before"] for v in docs),
        postings=len(index.codes),
        marks=int(index.sizes.sum()),
        visited=sum(v["visits"] for v in queries),
        matched=sum(v["matches"] for v in queries),
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
