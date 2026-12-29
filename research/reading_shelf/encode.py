"""Measure an offline general vision retriever on the fixed optical sources."""

import sys
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import transformers

from equisymbol.document_eye import library, volume_store, pages, embedding
from research.document_eye.study import s
from research.reading_library import patch, search
from research.reading_on import origin
from . import study as v, fetch
from .study import b, c, ed, z

STAGE = "vectors"
WEB = "photos"
BOOKS = "books"


def web(pin):
    gate = b.read("seal", pin)
    model = b.read("search", gate["search"])
    roster, units = b.collection(model["roster"])
    assert gate["roster"] == model["roster"]
    photos = list(b.rows(model, search.IMAGES))
    cues = list(b.rows(model, search.QUERIES))
    order = sorted(units, key=lambda x: x["page"])
    release = z.read("reservation", b.PRIOR)
    known = {r["i"]: r for r in z.lines(release, "dev.gz")}

    def images():
        with ZipFile(b.file(roster, b.PHOTOS)) as album:
            for i, (row, u) in enumerate(zip(photos, order, strict=True)):
                assert u["page"] == row["page"] == i and u["sha"] == row["source"]
                yield pages.photo(b.pixel(album, u)), row["identity"]

    def queries():
        for i, (row, u) in enumerate(zip(cues, units, strict=True)):
            old = known[u["i"]]
            text = old["question"]
            assert (
                i == row["index"]
                and old["qid"] == u["qid"]
                and old["ink"] == row["question"] == u["ink"]
            )
            assert origin.paint(text) == u["binary"]
            yield text, patch.render(u["binary"]), row["identity"]

    return images(), queries()


def library_sources(pin):
    base, counts, cues, _ = v.books(pin)

    def images():
        for name in ed.ALL:
            book = base["volumes"][name]
            located, key = volume_store.read(
                b.file(base, name + ".eqbook"),
                book=book["source"],
                reader=base["reader"],
            )
            assert (
                len(located.identities)
                == book["pages"]
                == counts[name][1] - counts[name][0]
            )
            data = library.source(ed.book(name))
            assert c.digest(data) == book["source"]
            with library.pdf(data) as doc:
                assert len(doc) == len(located.identities)
                for i, identity in enumerate(located.identities):
                    yield library.render(doc, i), identity

    def queries():
        from research.reading_library import whole

        seen = {(row["kind"], row["index"]): row for row in b.rows(base, whole.LISTS)}
        for i, value in enumerate(cues):
            ref = seen["question", i] if i < 72 else seen["entry", i - 72]
            raw = b"".join(pages.bitmap(k) for k in value)
            yield value, patch.render(raw), ref["question"]

    return images(), queries()


def row(vec, stats, i, identity):
    return dict(i=i, source=identity, vector=c.digest(vec.tobytes()), **stats)


def one(name, pin, model):
    web_page = name == WEB
    sources, cues = (web if web_page else library_sources)(pin)
    n, m = (512, 512) if web_page else (5657, 456)
    output = {
        k: np.empty((count, embedding.WIDTH), np.float32)
        for k, count in (("pages", n), ("picture", m), ("typed", m))
    }
    log = {key: [] for key in output}
    start = perf_counter()
    for j, (page, digest) in enumerate(sources):
        assert page.mode == "RGB" and pages.identity(page) == digest
        vec, info = model.encode(page)
        output["pages"][j] = vec
        log["pages"].append(row(vec, info, j, digest))
        if j == 0 or (j + 1) % 128 == 0:
            print(
                name,
                j + 1,
                "of",
                n,
                "pages",
                round(perf_counter() - start, 2),
                "s",
                flush=True,
            )
    pages_s = perf_counter() - start
    assert len(log["pages"]) == n
    for j, (text, image, identity) in enumerate(cues):
        assert image.mode == "RGB" and pages.identity(image) == identity
        for kind, value, tag in (
            ("picture", image, identity),
            ("typed", text, c.digest(text)),
        ):
            vec, info = model.encode(value, query=True)
            output[kind][j] = vec
            log[kind].append(row(vec, info, j, tag))
        if (j + 1) % 128 == 0:
            print(name, j + 1, "of", m, "question pairs", flush=True)
    query_s = perf_counter() - start - pages_s
    assert len(log["picture"]) == len(log["typed"]) == m
    files = {name + ".npz": v.pack(name + ".npz", **output)}
    ledger = [dict(kind=k, **r) for k, records in log.items() for r in records]
    files[name + ".gz"] = c.rows(v.W / (name + ".gz"), ledger)
    assert list(v.rows(dict(files=files), name + ".gz")) == ledger
    info = dict(
        n=n,
        m=m,
        wall_pages_s=pages_s,
        wall_paired_queries_s=query_s,
        index_bytes=output["pages"].nbytes,
        groups={},
    )
    for k, records in log.items():
        info["groups"][k] = dict(
            encoding=v.timing(records),
            compute=v.timing(records, "compute"),
            patches=sum(r["patches"] for r in records),
            positions=sum(r["positions"] for r in records),
        )
    return files, info


def main(web_pin, books_pin):
    tick, linked = v.begin(
        STAGE,
        v.R / "encode.py",
        v.R / "fetch.py",
        b.S / "embedding.py",
        b.S / "library.py",
        b.S / "volume_store.py",
        b.R / "patch.py",
        b.R / "search.py",
        b.R / "whole.py",
        b.path("books"),
        b.path("editions"),
        b.path("questions"),
        b.path("search"),
        b.path("seal"),
        b.path("roster"),
        z.parent.R / "origin.py",
        origin.FONT,
        "equisymbol/visual_dialogue/print_run.py",
        gpu=True,
    )
    assets = fetch.verify()
    assert {p.name for p in fetch.ROOT.iterdir()} == set(assets)
    before = s.energy()
    t = perf_counter()
    model = embedding.Encoder(fetch.ROOT)
    torch.cuda.synchronize()
    load_s = perf_counter() - t
    web_files, photo = one(WEB, web_pin, model)
    books_files, library_info = one(BOOKS, books_pin, model)
    v.publish(
        STAGE,
        tick,
        linked,
        web=web_pin,
        books=books_pin,
        measure=s.measure(before),
        assets=assets,
        checkpoint_bytes=fetch.TOTAL,
        revision=fetch.REVISION,
        checkpoint=fetch.MODEL,
        model_parameters=model.parameters,
        load_s=load_s,
        web_cost=photo,
        books_cost=library_info,
        torch=torch.__version__,
        transformers=transformers.__version__,
        files=web_files | books_files,
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
